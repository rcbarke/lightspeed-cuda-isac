#!/usr/bin/env python3
"""The job of workshop step I-08.5: the interval sweep of the released SRS chain and the alerts at the target.

A half step behind I-08, selector srs_sdk_baseline, a pass of Sprints 6.15 and 6.7. The pair of
I-08 is at its ceiling at an interval of 32 occasions. This job states the pair at entries of
4, 8, 16 and 32 occasions, as windows without overlap inside a member, and says of every alert
of the released chain whether it lies at the target. It launches no receiver and traces no
set: it reads what the jobs of I-07 and I-08 kept, runs the SDK's own command in isac-sdk on
the traces that the job of I-08 wrote, and fits one linear head for each new entry.

    python scripts/run_srs_sweep.py plan                 what the job would run; launches nothing
    python scripts/run_srs_sweep.py run --cost FILE      run or resume the job
    python scripts/run_srs_sweep.py status

The job first holds the environment isac-sdk against the proof that the job of I-08 kept: the
entry of 32 occasions was decided by that environment, and the other entries are run by no
other. Then six stages for each cell, each of which ends with one record, is never run twice
and overwrites nothing:

  read      the job of I-08 at this cell, read as it was written: every file that this step
            reads of it against the hash that the job binds it by, and the decisions of the
            entry of 32 formed again and held against the kept ones (rule 21)          read.json
  point     the released chain at each further entry: the arm at_point of I-08 with the
            interval of the entry, and cfar.pfa by the search of I-08 at the target of the entry
            and at the common one, on the target-absent trace alone. One record for each entry,
            frozen and hashed; an entry at which the SDK's own command refuses its
            configuration is blocked with the SDK's message          point.json, entries/<tag>/
  detect    after the freeze: every decided entry on the target-present trace, at both of its
            values, and the windows of the entry of 32 from the results that the job of I-08
            kept, each with every observation inside the search region             detect.json
  chain     the delay-Doppler chain of this project: one head for each further entry, fitted
            after the record of the baseline at that entry and named by its hash; the head i32
            of I-08 is read and not fitted again                                     chain.json
  place     the place of the target in every target-present window of every entry, from the
            stored channel of the set with the window mean removed                   place.json
  rows      the rows of F4 at each entry and at both targets, the alerts at the target, the
            pairs with their tables, the floor of each entry as a report, and the figures of
            the entry of 32 against the rows that the job of I-08 kept                 rows.json

When both cells have their rows the job writes srs_sweep.json and registry.json.

An entry of the released chain is blocked by an answer of the SDK and by nothing else: its
command refuses its configuration, or it forms no interval of the asked length. A run that
ends in any other way, the error of the device among them, is a failed run (rule 33 of
docs/dev/TESTING.md). It freezes nothing: its directory is set aside as <name>.failed-<n>
with its log, the job stops with the end of that log, and the next start makes the run once
more. The first job of this step, on 2026-12-11, recorded such a run as a blocked cell, and
this rule is a part of the plan since: the plan of that job is another, and its directory
is kept beside the one of this plan and is cited by nothing.

The job of record starts on a committed tree (rule 27). Where the tree holds a change or an
untracked file the job names it and does not start; --uncommitted records the start as it is.

The quick check of I-08, make check-i08, runs the smallest instance of this job with --probe on
the quick job of I-08 of the same run, and writes sweep_cost.json. The job starts with that
record. It holds the host by rule G5 of the guard while it runs, and it is in no gate: make
accept-i08 reads what it left.
"""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import channel_sources as cs  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_sweep as sw  # noqa: E402
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import run_srs_baseline as base  # noqa: E402
from source_stage import Host, JobError, digest, line_fit, printable, read_json, shown, utc_now, write_once  # noqa: E402

STUDY = "experiments/infocom_ws/baseline/sweep.json"
JOB_SCHEMA = "ws-sweep-job/v1"
COST_SCHEMA = "srs-sweep-cost/v1"
STAGES = ("read", "point", "detect", "chain", "place", "rows")
RECORDS = {"read": "read.json", "point": "point.json", "detect": "detect.json", "chain": "chain.json",
           "place": "place.json", "rows": "rows.json"}
RECORD_FILE, REGISTRY_FILE, ENVIRONMENT_FILE = "srs_sweep.json", "registry.json", "environment.json"
ENTRY_FILE = "at_point.json"
CASES = base.CASES
LABEL_OF = {"negatives": 0, "positives": 1}
ERRORS = (JobError, sw.SweepError, sb.BaselineError, cs.SourceMatrixError, dm.DomainError, ws.WorkshopError)


# ---------------------------------------------------------------- the plan
def as_accepted(resolved, named):
    """The plan of I-08 as its accepted job formed it, resolved from this tree.

    The plan of I-08 holds the status of the protocol among its inputs. The protocol was a draft
    when the job of I-08 ran and is frozen since, and the freeze changed no other input of that
    plan: the plan that the tree resolves today has another hash than the job, and names a
    directory that no host holds. So the plan of the tree is formed again under each status that
    a protocol has, and the one whose hash the study of this step names is the plan of the
    accepted job. Where none has that hash, another input of the plan was edited: the plan of
    the tree is returned as it is, and the comparisons behind it name the difference.
    """
    for status in ws.PROTOCOL_STATES:
        formed = {key: value for key, value in resolved.items() if key != "sha256"}
        formed["protocol"] = dict(formed["protocol"], status=status)
        formed["sha256"] = sb.sha256_of(formed)
        if formed["sha256"][:16] == named:
            return formed
    return resolved


def source_of(study, source=None, probe=False):
    """The job of I-08 that this step reads: (its plan, its study, its directory, whether the directory holds it).

    The plan is the one that the kept job records: that of the accepted job where the study
    names it by the first 16 digits of its hash, and that of a quick job under --probe, which
    --source then names. The study file of I-08 is held against the hash that this study
    names: it is an input of that plan and is not edited. Where the directory holds no job, the
    plan is the one that this tree resolves, so that a plan can be shown on a host without it:
    for the accepted job that is its plan as the job formed it (as_accepted), whatever the
    status of the protocol has become since.
    """
    job_of = study["job_of"]
    path = ROOT / job_of["study"]
    if digest(path) != job_of["study_sha256"]:
        raise JobError(f"{job_of['study']} has another hash than {job_of['study_sha256'][:16]}, which the study of this "
                       f"step names: the accepted job of {sw.PARENT} was run on that file, and it is not edited")
    resolved, parent, _ = base.resolve(path, probe)
    if not probe:
        resolved = as_accepted(resolved, job_of["plan_sha256_16"])
    directory = Path(source) if source else base.default_job(resolved)
    if not (directory / "job.json").is_file():
        return resolved, parent, directory, False
    kept = read_json(directory / "job.json").get("plan") or {}
    if kept.get("sha256") != sb.sha256_of({key: value for key, value in kept.items() if key != "sha256"}):
        raise JobError(f"{shown(directory)} holds a plan that does not have the hash it names")
    mode = "probe" if probe else "job"
    if kept.get("mode") != mode or (kept.get("study") or {}).get("sha256") != job_of["study_sha256"]:
        raise JobError(f"{shown(directory)} holds a job in the mode {kept.get('mode')!r} of the study "
                       f"{str((kept.get('study') or {}).get('sha256'))[:16]}, and this step reads the job in the mode "
                       f"{mode} of the study {job_of['study_sha256'][:16]}")
    if not probe and kept["sha256"][:16] != job_of["plan_sha256_16"]:
        raise JobError(f"{shown(directory)} holds the job of the plan {kept['sha256'][:16]}, and the study of this step "
                       f"names the accepted job of the plan {job_of['plan_sha256_16']}")
    if not base.complete(kept, directory):
        raise JobError(f"the job of {sw.PARENT} in {shown(directory)} is not complete")
    return kept, parent, directory, True


def resolve(study_path=None, source=None, probe=False):
    """Everything the job is made of, resolved and hashed, before anything is launched.

    Returns (plan, study, the study of I-08, the directory of the job of I-08, whether it is on this host).
    """
    from ocudu_cuda_isac.episodes import srs_baseline as evaluator
    from ocudu_cuda_isac.sensing import features

    study_path = Path(study_path or ROOT / STUDY)
    study = sw.check_study(read_json(study_path))
    parent_plan, parent, directory, present = source_of(study, source, probe)
    entries = sw.entries_of(study, parent)
    protocol = ws.load_json(ROOT / study["records"] / ws.PROTOCOL_FILE)
    made = {}
    for name, item in parent_plan["cells"].items():
        resource, region = item["resource"], item["search_region"]
        period_ns = evaluator.occasion_period_ns(resource)
        listed = {}
        for entry in entries:
            tag, count = entry["tag"], entry["occasions"]
            try:
                spec = item["specs"][sb.STAGE][tag] if entry["kept"] else evaluator.spec_of(
                    item["short"], tag, count, resource, parent["chain"], region["delay_bins"], sb.STAGE)
            except (KeyError, evaluator.ExportError) as error:
                raise JobError(f"{name}: the window of the entry {tag} is not formed: {error}") from None
            listed[tag] = dict(entry, period_ms=period_ns / 1e6, duration_ms=count * period_ns / 1e6,
                               doppler_cell_hz=sw.doppler_cell_hz(count, period_ns * 1e-9),
                               snapshot_interval_s=item["interval"]["member_period_s"] if entry["kept"]
                               else count * period_ns / 1e9,
                               spec=spec, spec_sha256=features.spec_sha256(spec))
        made[name] = {"cell": name, "short": item["short"], "set": item["set"], "profile_sha256": item["profile_sha256"],
                      "resource": resource, "search_region": region, "member": dict(item["interval"]), "entries": listed}
    budget = dict(parent_plan["budget"])
    # The plan names the protocol and not its status: a draft that is frozen later is the same study, and the
    # job of this step stays where its plan put it.
    plan = {"schema": JOB_SCHEMA, "index": sw.INDEX, "mode": parent_plan["mode"],
            "study": {"path": shown(study_path), "sha256": digest(study_path)},
            "source": {"index": sw.PARENT, "mode": parent_plan["mode"], "plan_sha256": parent_plan["sha256"],
                       "study_sha256": study["job_of"]["study_sha256"], "reads": dict(parent_plan["source"])},
            "sdk": dict(parent_plan["sdk"]),
            "protocol": {"protocol": protocol["protocol"], "version": protocol["version"]},
            "group": parent_plan["group"], "take": parent_plan["take"], "sizes": parent_plan["sizes"],
            "common_target": dict(study["common_target"]), "blocked_by": list(sw.BLOCKED_BY), "budget": budget,
            "budget_sha256": sb.sha256_of({"chain": parent["chain"]["budget_of"]["chain"], "budget": budget,
                                           "entries": [[entry["tag"], entry["occasions"]] for entry in entries],
                                           "static": parent["chain"]["static"]}),
            "cells": made}
    plan["sha256"] = sb.sha256_of(plan)
    return plan, study, parent, directory, present


def default_job(plan):
    return ROOT / "results" / "runs" / f"i08-sweep-{plan['sha256'][:16]}"


def binding_of(plan):
    """What a cost binds of a plan: the two studies, the pin of the SDK and the cells. Nothing that a host measured."""
    return sb.sha256_of({"index": plan["index"], "study_sha256": plan["study"]["sha256"],
                         "source_study_sha256": plan["source"]["study_sha256"], "sdk": plan["sdk"]["commit"],
                         "cells": {name: item["profile_sha256"] for name, item in plan["cells"].items()}})


def describe(plan, study, parent, job, source, present, say=print):
    """What the job would run. Returns the things of this host that it needs and that are missing, as text."""
    sdk = base.Sdk(parent)
    say(f"run_srs_sweep: plan {plan['sha256'][:16]} ({plan['mode']}), study {plan['study']['path']} "
        f"{plan['study']['sha256'][:16]}, protocol {plan['protocol']['protocol']} {plan['protocol']['version']}")
    say(f"  job directory: {shown(job)}")
    say(f"  reads: the job of {sw.PARENT} of the plan {plan['source']['plan_sha256'][:16]} in {shown(source)}, "
        + ("present and complete" if present else "NOT on this host")
        + f", and through it the job of {sb.SOURCE_INDEX} of the plan {plan['source']['reads']['plan_sha256_16']}")
    say(f"  SDK: {sb.SDK_NAME} at {sdk.commit[:12]}; environment {shown(sdk.environment)} "
        + ("exists" if sdk.python.is_file() else "is NOT made: make baseline-env")
        + "; it is held against the proof that the job of " + sw.PARENT + " kept, and its own tests are not run again")
    common = plan["common_target"]
    for name, item in plan["cells"].items():
        region = item["search_region"]
        say(f"  {name}: set {item['set']}, a member of {item['member']['occasions']} occasions; search region "
            f"{region['delay_bins']} delay bins, {region['delay_ns'][0]:.1f} to {region['delay_ns'][1]:.1f} ns, and "
            f"{region['doppler_hz'][0]:g} to {region['doppler_hz'][1]:g} Hz, at every entry; entries "
            + ", ".join(f"{tag} ({entry['occasions']} occasions, {entry['duration_ms']:g} ms, "
                        f"{entry['windows_per_member']} in a member, a Doppler cell of {entry['doppler_cell_hz']:g} Hz"
                        + (f", read from the job of {sw.PARENT})" if entry["kept"] else ")")
                        for tag, entry in item["entries"].items()))
    say(f"  each entry at the target that its target-absent windows resolve and at the common one, {common['alerts']} "
        f"alerts of {common['of']}; an alert of the released chain is held to the place of the target on "
        f"{study['place']['stage']}, within the resolution that the SDK states; the corrections that a results "
        "document may name: " + ", ".join(f"{key} {value}" for key, value in sorted(study["corrections"].items())))
    say("  an entry of the released chain is blocked by an answer of the SDK alone, " + " or ".join(plan["blocked_by"])
        + ": a run that fails in another way stops the job, is set aside with its log, and is made again at the next "
          "start (rule 33)")
    if plan["mode"] == "probe":
        say(f"  quick job: the entries that the quick job of {sw.PARENT} read, {plan['take']}, with "
            f"{study['probe']['bisections']} bisections of a search and a run of {plan['sizes'][0]} members beside the "
            "whole trace, so that the start of a run is separated from the time of a window (rule 23)")
    missing = []
    if not present:
        missing.append(f"the job of {sw.PARENT}")
    if not sdk.python.is_file():
        missing.append("the environment isac-sdk")
    return missing


# ---------------------------------------------------------------- one cell of a job
class Cell:
    """What the stages of one cell share."""

    def __init__(self, plan, study, parent, name, job, source, say):
        from ocudu_cuda_isac.episodes import srs_sweep as reader

        self.plan, self.study, self.parent, self.name, self.say = plan, study, parent, name, say
        self.item, self.job, self.directory = plan["cells"][name], Path(job), Path(job) / name
        self.short, self.quick = self.item["short"], plan["mode"] == "probe"
        self.sdk, self.source_dir = base.Sdk(parent), Path(source)
        self.resource, self.region = self.item["resource"], self.item["search_region"]
        self.entries = self.item["entries"]
        self.member = self.item["member"]["occasions"]
        self.period_s = self.item["member"]["period_ms"] / 1e3
        self.carrier_hz = self.resource["carrier"]["carrier_hz"]
        known = read_json(self.source_dir / "job.json")
        self.kept_job, self.below = known, base.located(known["source"])
        try:
            self.kept = reader.Kept(self.source_dir, name, base.located)
        except reader.KeptError as error:
            raise JobError(str(error)) from None
        self._source = None

    def record(self, stage):
        return self.directory / RECORDS[stage]

    def entry_dir(self, tag):
        return self.directory / "entries" / tag

    def source(self):
        """The job of I-07 at this cell, through the reader of I-08."""
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator

        if self._source is None:
            try:
                self._source = evaluator.Source(self.below, self.name)
            except evaluator.ExportError as error:
                raise JobError(str(error)) from None
        return self._source

    def rows(self, group):
        return self.source().rows(group, (self.plan["take"] or {}).get(group))

    def exported(self, case):
        from ocudu_cuda_isac.episodes import srs_sweep as reader

        try:
            return self.kept.exported(case)
        except reader.KeptError as error:
            raise JobError(f"{self.name}: {error}") from None

    def members(self, case):
        return self.exported(case)[0]["members"]

    def toa(self, case):
        return self.exported(case)[1]

    def new_entries(self):
        return [entry for entry in self.entries.values() if not entry["kept"]]

    def kept_entry(self):
        return next(entry for entry in self.entries.values() if entry["kept"])

    def close(self):
        if self._source is not None:
            self._source.close()


def fresh(cell, *paths):
    base.fresh(cell, *paths)


def lines_of(path):
    return [json.loads(text) for text in Path(path).read_text(encoding="ascii").splitlines() if text.strip()]


def write_lines(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in lines), encoding="ascii")
    return path


# ---------------------------------------------------------------- read: the job of I-08 as it was written
def kept_decisions(cell):
    """The decisions of at_point at the entry of 32, formed again with the function of I-08: (kept, again) or None."""
    kept = cell.kept.decisions()
    if kept is None:
        return None
    again = []
    for case in CASES:
        try:
            again += sb.import_results(cell.kept.results(case), cell.members(case), cell.member, cell.region,
                                       cell.carrier_hz, cell.toa(case))
        except sb.BaselineError as error:
            raise JobError(f"{cell.name}: the results that the job of {sw.PARENT} kept are refused: {error}") from None
    return kept, again


def stage_read(cell):
    from ocudu_cuda_isac.episodes import srs_sweep as reader

    begun = time.monotonic()
    try:
        files = cell.kept.verify()
    except reader.KeptError as error:
        raise JobError(f"{cell.name}: {error}") from None
    point, shipped, detect = cell.kept["point"], cell.kept["shipped"], cell.kept["detect"]
    made = {"compared": 0, "differ": 0, "counts_are_those_of_the_record": None, "state": point["state"]}
    found = kept_decisions(cell)
    corrections, resolution = None, None
    if found is not None:
        kept, again = found
        made.update(compared=len(kept), differ=sum(first != second for first, second in zip(kept, again))
                    + abs(len(kept) - len(again)),
                    counts_are_those_of_the_record=sb.counts_of(again) == detect["arms"][sw.ARM]["detection"])
        if made["differ"] or not made["counts_are_those_of_the_record"]:
            raise JobError(f"{cell.name}: {made['differ']} of {made['compared']} decisions of {sw.ARM} formed again from "
                           f"the results that the job of {sw.PARENT} kept differ from the kept ones, or their counts are "
                           "not those of its record: this tree does not read that job as it was written")
        try:
            documents = [cell.kept.results(case) for case in CASES]
            corrections = [sw.check_corrections(sw.corrections_of(one), cell.study["corrections"],
                                                f"{cell.name}, the entry of {cell.member} occasions") for one in documents]
            resolution = sw.resolution_of(documents[0], cell.carrier_hz)
        except sw.SweepError as error:
            raise JobError(str(error)) from None
    head, scores = None, None
    try:
        head, scores = cell.kept.head(cell.kept_entry()["tag"])
    except reader.KeptError as error:
        raise JobError(str(error)) from None
    row = next((one for one in cell.kept["rows"]["rows"] if one["id"] == sb.row_id(cell.name, sb.CHAIN_PROJECT)), None)
    tally = base.tally_of(scores["logits"], scores["labels"], head["threshold"]["logit"], head["expected"])
    if row is None or (row["state"] == "decided" and tally != row["detection"]):
        raise JobError(f"{cell.name}: the row of this project's chain that the job of {sw.PARENT} kept does not hold the "
                       "counts of its scores at its frozen threshold")
    members = len(cell.members("negatives"))
    if len(cell.members("positives")) != members:
        raise JobError(f"{cell.name}: the two traces of the job of {sw.PARENT} hold different counts of members")
    try:
        windows = {tag: sw.doppler_window(shipped["configuration"], entry["occasions"], cell.period_s, cell.carrier_hz)
                   for tag, entry in cell.entries.items()}
    except sw.SweepError as error:
        raise JobError(f"{cell.name}: {error}") from None
    record = {
        "schema": "srs-sweep-read/v1", "index": sw.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
        "plan_sha256": cell.plan["sha256"],
        "job": {"index": sw.PARENT, "directory": shown(cell.source_dir), "plan_sha256": cell.kept_job["plan"]["sha256"],
                "commit": cell.kept_job.get("commit"), "created_utc": cell.kept_job.get("created_utc"),
                "host": cell.kept_job.get("host")},
        "files": {"held_against_their_hashes": files, "bytes": sum(item["bytes"] for item in cell.kept.checked),
                  "list": cell.kept.checked},
        "kept_entry": {"tag": cell.kept_entry()["tag"], "occasions": cell.member, "record_sha256": point["sha256"],
                       "frozen_utc": point["frozen_utc"], "decisions": made, "corrections": corrections and corrections[0],
                       "resolution": resolution, "head": {"id": head["id"], "artifact_sha256": head["artifact_sha256"],
                                                           "frozen_utc": head["frozen_utc"]},
                       "row_of_this_project_holds_the_counts_of_its_scores": True},
        "members": members, "occasions": cell.kept["export"]["occasions"],
        "windows": {tag: {"per_member": entry["windows_per_member"], "of_a_label": members * entry["windows_per_member"]}
                    for tag, entry in cell.entries.items()},
        "read_at_the_pin": {"what": "the CFAR window of the SDK along Doppler at each entry, by the rules read in its "
                                    "source, from the configuration that the SDK printed for the shipped command",
                            "entries": windows},
        "seconds": time.monotonic() - begun, "utc": utc_now()}
    write_once(cell.record("read"), record)
    cell.say(f"  {cell.name} read: {files} files of the job of {sw.PARENT} held against their hashes, "
             f"{record['files']['bytes'] / 1e6:.0f} MB; "
             + (f"{made['compared'] - made['differ']} of {made['compared']} decisions of the entry of {cell.member} "
                "occasions formed again are the kept ones" if found is not None else
                f"the arm {sw.ARM} of that job is blocked and holds no decision")
             + "; read at the pin: " + ", ".join(
                 f"{tag} needs {item['needs']} of {item['doppler_fft']} Doppler bins"
                 + ("" if item["accepted"] else " and is refused") for tag, item in windows.items()))


# ---------------------------------------------------------------- a run of the SDK at one entry
def arguments(cell, case):
    carrier = cell.resource["carrier"]
    return ["--capture", cell.kept.capture(case), "--carrier-hz", repr(carrier["carrier_hz"]), "--scs-hz",
            repr(carrier["scs_hz"]), "-c", cell.sdk.detection_file]


def entry_flags(cell, entry, pfa):
    """The flags of at_point at one entry: those of as_shipped with the three listed settings changed, and no other."""
    settings = sb.settings_of(cell.parent["arms"]["as_shipped"]["flags"])
    settings["--cpi-slots"] = str(entry["occasions"])
    settings["--snapshot-interval-s"] = repr(entry["snapshot_interval_s"])
    settings["--pfa"] = pfa
    return base.flags_of(settings)


def is_answer(text):
    """Is the last line of a run an answer of the SDK about its configuration or about its intervals?"""
    return sw.parse_refusal(text) is not None or sw.NO_INTERVAL.search(text or "") is not None


def set_failed(path):
    """Rename the directory of a run that failed. It stays beside the next attempt, with its log and its record."""
    path = Path(path)
    number = 1
    while path.with_name(f"{path.name}.failed-{number}").exists():
        number += 1
    moved = path.with_name(f"{path.name}.failed-{number}")
    path.rename(moved)
    return moved


def tail_of(log, lines=25):
    """The end of a log as printable lines."""
    try:
        said = Path(log).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as error:
        return [f"(the log was not read: {error})"]
    return [printable(line, 300) for line in said[-lines:] if line.strip()]


def run_sdk(cell, tag, name, case, flags, trace=None):
    """One run of the SDK's command in a directory of its own. A run that has its record is read and not run again.

    A run returns in two ways: it wrote its results document, or its last line is an answer of
    the SDK about its configuration or its intervals, which its caller may record. A run that
    ends in any other way failed (rule 33 of the testing page): the error of the device or of
    the host, a timeout, or a status of 0 without a document. Such a run is no record of the
    job. Its directory is set aside with its log, the job stops with the end of that log, and
    the next start makes the run once more.
    """
    directory = cell.directory / "runs" / tag / name
    if (directory / "run.json").is_file():
        return read_json(directory / "run.json")
    fresh(cell, directory)
    directory.mkdir(parents=True)
    sdk = cell.sdk
    words = arguments(cell, case)
    if trace is not None:
        words[1] = trace
    command = [sdk.command, sdk.study["detect"], *words, *flags, "--device", cell.parent["run"]["device"], "-o",
               directory / "out"]
    begun = time.monotonic()
    status, last = base.launch(command, directory / "sdk.log", sdk.study["timeout_s"], base.sdk_env(), cwd=directory)
    seconds = time.monotonic() - begun
    results = directory / "out" / base.RESULTS
    skipped = base.SKIPPED.search(base.said(directory / "sdk.log"))
    record = {"schema": base.SDK_RUN_SCHEMA, "cell": cell.name, "group": tag, "name": name, "trace": case,
              "command": [str(word) for word in command], "flags": [str(word) for word in flags], "status": status,
              "last_line": last, "seconds": seconds, "log": shown(directory / "sdk.log"),
              "skipped_by_the_sdk": int(skipped.group(1)) if skipped else 0,
              "results": {"file": shown(results), "sha256": digest(results), "bytes": results.stat().st_size}
              if status == 0 and results.is_file() else None, "utc": utc_now()}
    if record["results"] is None and not is_answer(last):
        tail = tail_of(directory / "sdk.log")
        write_once(directory / "run.json", dict(record, failed=True))
        moved = set_failed(directory)
        raise JobError(
            f"{cell.name} {tag}: the run {name} of the SDK's command failed, with status {status} and the last line "
            f"{last!r}. That is no answer of the SDK about its configuration or its intervals, so it blocks nothing and "
            f"nothing was frozen (rule 33). The attempt was set aside as {shown(moved)}, and its log ends:\n"
            + "\n".join(f"    {line}" for line in tail)
            + "\nStart the job again when the host is free: this run is then made once more. Where it fails the same "
              "way twice, the log decides what it is, and no guess")
    write_once(directory / "run.json", record)
    return record


def print_config(cell, tag, flags):
    """The effective configuration that the SDK prints for the flags of an entry."""
    directory = cell.directory / "runs" / tag
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "config.log"
    command = [cell.sdk.command, cell.sdk.study["detect"], *arguments(cell, "negatives"), *flags, "--print-config"]
    status, last = base.launch(command, log, cell.sdk.study["timeout_s"], base.sdk_env(), cwd=directory)
    text = base.said(log)
    try:
        if status != 0:
            raise ValueError(last)
        return json.loads(text[text.index("{"):]), [str(word) for word in command]
    except ValueError as error:
        raise JobError(f"{cell.name}: the SDK did not print its configuration for the entry {tag}: {error} "
                       f"({shown(log)})") from None


def windows_of_run(cell, entry, run, case, members=None):
    """The results document of a run as decisions, one for each window of each member of its trace."""
    results = read_json(base.located(run["results"]["file"]))
    listed = cell.members(case) if members is None else cell.members(case)[:members]
    try:
        return sw.import_windows(results, listed, cell.member, entry["occasions"], cell.region, cell.carrier_hz,
                                 cell.toa(case)), results
    except sw.SweepError as error:
        raise JobError(f"{cell.name}: the results of {run['group']}/{run['name']} are refused: {error}") from None


def condition_counts(cell, decisions):
    """The decisions of an arm by noise level and clutter state: [detected, target-present, alerts, target-absent]."""
    conditions = {}
    for case in CASES:
        for member in cell.members(case):
            condition = member.get("condition") or {}
            conditions[member["episode_id"]] = {"clutter": str(condition.get("clutter", "none")),
                                                "snr_db": condition.get("snr_db")}
    scores = [None if not item["eligible"] else 1.0 if item["alert"] else 0.0 for item in decisions]
    return sc.by_condition(scores, [item["label"] for item in decisions], [item["episode_id"] for item in decisions],
                           conditions, 0.5)


# ---------------------------------------------------------------- point: the released chain at each further entry
def stated_window(results):
    """The CFAR window that a results document of the SDK states for its link, along Doppler; None where it states none."""
    try:
        cells = results["links"][0]["detector_cells"]
        return {"guard_cells": int(cells["guard_cells"][0]), "training_cells": int(cells["training_cells"][0]),
                "grouping_cells": int(cells["grouping_cells"][0])}
    except (KeyError, TypeError, IndexError, ValueError):
        return None


def freeze_entry(cell, entry, read):
    """Search and freeze the released chain at one entry. Returns its sweep-entry/v1 record, hashed."""
    tag, study, parent = entry["tag"], cell.study, cell.parent
    shipped, kept_point = cell.kept["shipped"], cell.kept["point"]
    listed = list(parent["arms"]["at_point"]["changes"])
    members = len(cell.members("negatives"))
    negatives = members * entry["windows_per_member"]
    try:
        targets = sw.targets_of(negatives, study["common_target"], cell.quick)
    except sw.SweepError as error:
        raise JobError(f"{cell.name} {tag}: {error}") from None
    shipped_pfa = float(shipped["configuration"]["cfar"]["pfa"])
    declared = dict(parent["arms"]["at_point"]["search"])
    if cell.quick:
        declared["bisections"] = study["probe"]["bisections"]
    counted, documents = {}, {}

    def evaluate(text):
        run = run_sdk(cell, tag, f"search-{text}", "negatives", entry_flags(cell, entry, text))
        if run["status"] != 0 or not run["results"]:
            raise JobError(f"{cell.name} {tag}: the SDK ended with status {run['status']} at cfar.pfa {text}: "
                           f"{run['last_line']} ({run['log']})")
        decisions, results = windows_of_run(cell, entry, run, "negatives")
        documents[text] = results
        counted[text] = dict(sw.counts_of(decisions)["target_absent"], command=run["command"], seconds=run["seconds"],
                             skipped_by_the_sdk=run["skipped_by_the_sdk"])
        return counted[text]["alerts"]

    # The first run is that of the shipped value. Where the SDK's own command decides on no window of the
    # entry, or refuses its configuration, the entry is blocked with what that run printed (rule 9).
    first_text = sb.pfa_text(math.log10(shipped_pfa), declared["digits"])
    first = run_sdk(cell, tag, f"search-{first_text}", "negatives", entry_flags(cell, entry, first_text))
    flags = {name: entry_flags(cell, entry, first_text) for name in sw.TARGETS}
    configuration, command = print_config(cell, tag, flags["entry"])
    trace = {"case": "negatives", "label": 0, "file": str(cell.kept.capture("negatives")),
             "sha256": cell.kept["trace"]["traces"]["negatives"]["sha256"]}
    record = {
        "schema": sw.ENTRY_SCHEMA, "index": sw.INDEX, "arm": sw.ARM, "cell": cell.name, "set": cell.item["set"],
        "entry": {key: entry[key] for key in ("tag", "occasions", "windows_per_member")},
        "mode": cell.plan["mode"], "plan_sha256": cell.plan["sha256"], "listed": listed,
        "interval": {"occasions": entry["occasions"], "period_ms": entry["period_ms"],
                     "duration_ms": entry["duration_ms"], "snapshot_interval_s": entry["snapshot_interval_s"]},
        "search_region": cell.region, "antennas": cell.resource["antennas"], "occasions": cell.kept["export"]["occasions"],
        "trace": trace, "detection_file": {"path": parent["sdk"]["detection_file"],
                                           "sha256": digest(cell.sdk.detection_file)},
        "sdk": dict(cell.plan["sdk"]), "environment_sha256": read_json(cell.job / ENVIRONMENT_FILE)["files_sha256"],
        "kept_record_sha256": kept_point["sha256"],
        "window": {"read_at_the_pin": read["read_at_the_pin"]["entries"][tag], "stated_by_the_sdk": None,
                   "refusal": None, "no_interval": None, "as_read_at_the_pin": None},
        "blocked_by": None,
        "read_before_the_freeze": {"target_absent": True, "target_present": False,
                                   "what": "every run of both searches read the trace of the target-absent members "
                                           "alone"}}
    pin = record["window"]["read_at_the_pin"]
    if first["status"] != 0 or not first["results"]:
        # run_sdk returns such a run only where its last line is an answer of the SDK: a run that failed in
        # another way stopped the job there, and froze nothing.
        answer = sw.answer_of(first["last_line"], pin)
        if answer is None:
            raise JobError(f"{cell.name} {tag}: the run {first['name']} ended with status {first['status']} and "
                           f"{first['last_line']!r}, which is no answer of the SDK about this entry ({first['log']})")
        if answer["refusal"] is not None and not answer["as_read_at_the_pin"]:
            raise JobError(f"{cell.name} {tag}: the SDK refuses a window that needs {answer['refusal']['needs']} of "
                           f"{answer['refusal']['length']} Doppler bins, and at the pin it was read as {pin['needs']} of "
                           f"{pin['doppler_fft']}, " + ("accepted" if pin["accepted"] else "refused")
                           + f": the reading is corrected before the entry is frozen ({first['log']})")
        record["window"].update(refusal=answer["refusal"], no_interval=answer["no_interval"],
                                as_read_at_the_pin=answer["as_read_at_the_pin"])
        record["blocked_by"] = answer["blocked_by"]
        reason = (f"the SDK's own command, {sb.SDK_NAME} at {cell.plan['sdk']['commit'][:12]} with the shipped detection "
                  f"file and an interval of {entry['occasions']} occasions, decided on no window of this entry and ended "
                  f"with status {first['status']}: {first['last_line']!r} (the run {first['log']})")
        record.update(state="blocked", reason=reason, flags=flags, changed=[], configuration_changes=[],
                      configuration=configuration, configuration_command=command,
                      operating_points={name: dict(targets[name], met=False, alerts=None, pfa=None)
                                        for name in sw.TARGETS},
                      pfa={name: None for name in sw.TARGETS}, searches={name: None for name in sw.TARGETS},
                      commands=[first["command"]], negatives={}, corrections=None, resolution=None)
    else:
        searches = {}
        try:
            for name in sw.TARGETS:
                searches[name] = dict(sb.search_pfa(evaluate, shipped_pfa, declared, targets[name]["allowed"]),
                                      declared=declared)
        except (sb.BaselineError, KeyError, TypeError, ValueError) as error:
            raise JobError(f"{cell.name} {tag}: the search did not run: {error}") from None
        chosen = {name: searches[name]["pfa"] for name in sw.TARGETS}
        flags = {name: entry_flags(cell, entry, chosen[name] or first_text) for name in sw.TARGETS}
        try:
            changed = sb.check_changed(sb.changed_settings(shipped["flags"], flags["entry"]), listed)
            for name in sw.TARGETS:
                sb.check_changed(sb.changed_settings(shipped["flags"], flags[name]), listed)
            configuration, command = print_config(cell, tag, flags["entry"])
            differing = sb.config_changes(shipped["configuration"], configuration, listed)
            document = documents[first_text]
            corrections = sw.check_corrections(sw.corrections_of(document), study["corrections"], f"{cell.name} {tag}")
            for text, other in documents.items():
                sw.check_corrections(sw.corrections_of(other), study["corrections"], f"{cell.name} {tag} at {text}")
            resolution = sw.resolution_of(document, cell.carrier_hz)
        except (sb.BaselineError, sw.SweepError) as error:
            raise JobError(f"{cell.name} {tag}: {error}") from None
        stated = stated_window(document)
        record["window"].update(stated_by_the_sdk=stated, as_read_at_the_pin=None if stated is None else (
            pin["accepted"] and all(stated[key] == pin[key] for key in stated)))
        points = {}
        for name in sw.TARGETS:
            found = searches[name]
            tally = counted[found["pfa"]] if found["met"] else counted[found["steps"][-1]["pfa"]]
            points[name] = dict(targets[name], met=found["met"], alerts=tally["alerts"] if found["met"] else None,
                                eligible=tally["eligible"], skipped=tally["skipped"], pfa=found["pfa"])
        steps = []
        for name in sw.TARGETS:
            steps += [step["pfa"] for step in searches[name]["steps"] if step["pfa"] not in steps]
        record.update(state="decided", reason=None, flags=flags, changed=changed, configuration_changes=differing,
                      configuration=configuration, configuration_command=command, operating_points=points, pfa=chosen,
                      searches=searches, commands=[counted[text]["command"] for text in steps],
                      negatives={text: {key: counted[text][key] for key in ("of", "eligible", "skipped", "alerts", "quiet",
                                                                           "seconds")} for text in steps},
                      corrections=corrections, resolution=resolution)
    record.update(frozen_utc=utc_now(), frozen_monotonic_ns=time.monotonic_ns())
    record["sha256"] = sb.sha256_of(record)
    try:
        sw.check_entry(record)
    except sw.SweepError as error:
        raise JobError(f"{cell.name} {tag}: the record of the entry is refused: {error}") from None
    return record


def stage_point(cell):
    read = read_json(cell.record("read"))
    kept_point, kept = cell.kept["point"], cell.kept_entry()
    made, said = {}, []
    for entry in cell.new_entries():
        tag = entry["tag"]
        path = cell.entry_dir(tag) / ENTRY_FILE
        if not path.is_file():
            write_once(path, freeze_entry(cell, entry, read))
        record = read_json(path)
        made[tag] = {"state": record["state"], "reason": record["reason"], "blocked_by": record["blocked_by"],
                     "record": {"file": str(path.relative_to(cell.directory)), "sha256": record["sha256"]},
                     "pfa": record["pfa"], "frozen_utc": record["frozen_utc"], "window": record["window"],
                     "runs": len(record["commands"])}
        if record["state"] == "decided":
            points = record["operating_points"]
            said.append(f"{tag} frozen as {record['sha256'][:16]}: " + ", ".join(
                (f"cfar.pfa {record['pfa'][name]} lets {points[name]['alerts']} of {points[name]['negatives']} alert "
                 f"where {points[name]['allowed']} are allowed ({name})") if points[name]["met"] else
                f"the rule is not met within the declared search ({name})" for name in sw.TARGETS))
        else:
            refusal = record["window"]["refusal"]
            said.append(f"{tag} blocked: the SDK's own command decided on no window of an interval of "
                        f"{entry['occasions']} occasions" + (
                            f" and names a Doppler axis of {refusal['length']} bins where its window needs "
                            f"{refusal['needs']}" if refusal else " and says that it formed no interval of that length")
                        + f" (the record {record['sha256'][:16]})")
    # The entry of the job that is read: its record is that of I-08, by the hash it names.
    try:
        targets = sw.targets_of(len(cell.members("negatives")), cell.study["common_target"], cell.quick)
    except sw.SweepError as error:
        raise JobError(f"{cell.name} {kept['tag']}: {error}") from None
    rule = kept_point["operating_point"]
    same = targets["common"]["allowed"] == rule["allowed"]
    if not same and not cell.quick:
        raise JobError(f"{cell.name}: the common target allows {targets['common']['allowed']} alerts among the "
                       f"{rule['negatives']} target-absent members of the entry {kept['tag']}, and the job of {sw.PARENT} "
                       f"froze its arm at {rule['allowed']}: the common target of the sweep is the target of its longest "
                       "entry, which is read and not run again")
    made[kept["tag"]] = {"state": "kept" if kept_point["state"] == "decided" else "blocked", "reason": kept_point["reason"],
                         "record": {"file": shown(cell.source_dir / cell.name / "at_point.json"),
                                    "sha256": kept_point["sha256"]},
                         "pfa": {"entry": rule["pfa"], "common": rule["pfa"] if same else None},
                         "frozen_utc": kept_point["frozen_utc"], "window": None, "runs": 0,
                         "targets_stated": ["entry", "common"] if same else ["entry"]}
    for entry in cell.new_entries():
        made[entry["tag"]]["targets_stated"] = list(sw.TARGETS)
    sizing = None
    if cell.quick:
        sizing = time_of_a_window(cell, made)
    write_once(cell.record("point"), {
        "schema": "srs-sweep-point/v1", "index": sw.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
        "plan_sha256": cell.plan["sha256"], "entries": made, "process": sizing,
        "order": "each record of an entry was frozen and hashed on the target-absent trace alone, before the stage detect "
                 "reads a target-present record and before the stage chain fits a head", "utc": utc_now()})
    cell.say(f"  {cell.name} point: " + "; ".join(said) + f"; {kept['tag']} is the record {kept_point['sha256'][:16]} of "
             f"the job of {sw.PARENT}")


def time_of_a_window(cell, made):
    """The quick job: a run of the SDK on two sizes at the longest decided entry, so that its start is no rate (rule 23)."""
    chosen = [entry for entry in cell.new_entries() if made[entry["tag"]]["state"] == "decided"
              and made[entry["tag"]]["pfa"]["entry"]]
    if not chosen:
        return None
    entry = chosen[-1]
    tag, pfa = entry["tag"], made[entry["tag"]]["pfa"]["entry"]
    flags = entry_flags(cell, entry, pfa)
    whole = run_sdk(cell, tag, f"search-{pfa}", "negatives", flags)
    small = run_sdk(cell, tag, "sizing", "negatives", flags, cell.kept.directory / "trace" / base.SIZING / "srs_iq.trace")
    if small["status"] != 0:
        raise JobError(f"{cell.name} {tag}: the run of the smaller size ended with status {small['status']}: "
                       f"{small['last_line']} ({small['log']})")
    per = entry["windows_per_member"]
    points = [(len(cell.members("negatives")) * per, whole["seconds"]), (cell.plan["sizes"][0] * per, small["seconds"])]
    start, rate, how = line_fit(points)
    return {"entry": tag, "runs": [{"windows": x, "seconds": y} for x, y in points], "seconds_per_run": start,
            "seconds_per_window": rate, "fit": how,
            "what": "the wall time of a run of aerial-isac detect-measured, which holds the start of the interpreter "
                    "and the reading of the trace"}


# ---------------------------------------------------------------- detect: after the freeze
def decided_at(cell, entry, record, name):
    """The decisions of one entry at one of its two values, on both traces: negatives of the search, positives now."""
    tag, pfa = entry["tag"], record["pfa"][name]
    flags = entry_flags(cell, entry, pfa)
    runs = {"negatives": run_sdk(cell, tag, f"search-{pfa}", "negatives", flags),
            "positives": run_sdk(cell, tag, f"positives-{pfa}", "positives", flags)}
    decisions = []
    for case, run in runs.items():
        if run["status"] != 0 or not run["results"]:
            raise JobError(f"{cell.name} {tag}: the SDK ended with status {run['status']} on the {case} at cfar.pfa {pfa}: "
                           f"{run['last_line']} ({run['log']})")
        found, results = windows_of_run(cell, entry, run, case)
        try:
            sw.check_corrections(sw.corrections_of(results), cell.study["corrections"], f"{cell.name} {tag} {case}")
        except sw.SweepError as error:
            raise JobError(str(error)) from None
        decisions += found
    return decisions, flags, runs


def stage_detect(cell):
    point = read_json(cell.record("point"))
    fresh(cell, cell.directory / "decisions")
    made, said = {}, []
    for tag, entry in cell.entries.items():
        state = point["entries"][tag]
        made[tag] = {"state": state["state"], "baseline_record_sha256": state["record"]["sha256"], "targets": {}}
        if state["state"] == "blocked":
            said.append(f"{tag}: blocked")
            continue
        record = None if entry["kept"] else read_json(cell.entry_dir(tag) / ENTRY_FILE)
        for name in state["targets_stated"]:
            if entry["kept"]:
                # The entry that the job of I-08 decided: its windows from the results documents that job kept.
                decisions, flags, runs = [], cell.kept["point"]["flags"], None
                for case in CASES:
                    try:
                        decisions += sw.import_windows(cell.kept.results(case), cell.members(case), cell.member,
                                                       entry["occasions"], cell.region, cell.carrier_hz, cell.toa(case))
                    except sw.SweepError as error:
                        raise JobError(f"{cell.name} {tag}: {error}") from None
                kept = cell.kept.decisions()
                differ = sum((one["eligible"], one["alert"], one["inside"], one["outside"], one["strongest"])
                             != (two["eligible"], two["alert"], two["inside"], two["outside"], two["strongest"])
                             for one, two in zip(decisions, kept)) + abs(len(decisions) - len(kept))
                if differ:
                    raise JobError(f"{cell.name} {tag}: {differ} of {len(kept)} windows of the kept entry decide otherwise "
                                   f"than the decisions that the job of {sw.PARENT} kept")
                pfa = state["pfa"][name]
            elif not record["operating_points"][name]["met"]:
                made[tag]["targets"][name] = None
                continue
            else:
                decisions, flags, runs = decided_at(cell, entry, record, name)
                pfa = record["pfa"][name]
            path = write_lines(cell.directory / "decisions" / f"{tag}-{name}.jsonl", decisions)
            counts = sw.counts_of(decisions)
            made[tag]["targets"][name] = {
                "pfa": pfa, "flags": flags, "detection": counts, "by_condition": condition_counts(cell, decisions),
                "decisions": {"file": f"decisions/{tag}-{name}.jsonl", "sha256": digest(path), "lines": len(decisions)},
                "runs": None if runs is None else {case: {key: runs[case][key] for key in (
                    "status", "seconds", "log", "skipped_by_the_sdk", "results", "command", "utc")} for case in CASES},
                "read_from": f"the results documents that the job of {sw.PARENT} kept" if runs is None else
                             "the runs of this job"}
            present, absent = counts["target_present"], counts["target_absent"]
            said.append(f"{tag} {name} at {pfa}: {present['detected']} of {present['eligible']} detected, "
                        f"{absent['alerts']} of {absent['eligible']} alerts")
    write_once(cell.record("detect"), {"schema": "srs-sweep-detect/v1", "index": sw.INDEX, "cell": cell.name,
                                       "mode": cell.plan["mode"], "plan_sha256": cell.plan["sha256"],
                                       "after_the_freeze": True, "entries": made, "utc": utc_now()})
    cell.say(f"  {cell.name} detect: " + "; ".join(said))


# ---------------------------------------------------------------- chain: one head for each further entry
def stage_chain(cell):
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import srs_baseline as evaluator
    from ocudu_cuda_isac.sensing import features, presence

    out, plan, study = cell.directory, cell.plan, cell.study
    point = read_json(cell.record("point"))
    fresh(cell, out / "chain")
    where, begun = out / "chain", time.monotonic()
    new = cell.new_entries()
    specs = {entry["tag"]: entry["spec"] for entry in new}
    accounts, occasions = {}, 0
    try:
        for role in ws.OPEN_GROUPS:
            rows = cell.rows(role)
            made, accounts[role], _ = evaluator.windows(cell.source(), rows, specs, cell.resource, cell.item["set"], sb.STAGE)
            occasions += 2 * sum(row["opportunities"] for row in rows)
            for tag, samples in made.items():
                presence.write_samples(where / "samples" / tag / f"{role}.jsonl", samples)
    except (evaluator.ExportError, presence.PresenceError, features.FeaturesError) as error:
        raise JobError(f"{cell.name}: the windows of the chain were not formed: {error}") from None
    seconds_windows = time.monotonic() - begun
    trainer = base.load_script("i08_sweep_train_presence", ROOT / "scripts" / "train_presence.py")
    heads, begun = [], time.monotonic()
    members = len(cell.rows(plan["group"]))
    for entry in new:
        tag, state = entry["tag"], point["entries"][entry["tag"]]
        baseline = read_json(cell.entry_dir(tag) / ENTRY_FILE)
        if baseline["sha256"] != state["record"]["sha256"] \
                or baseline["sha256"] != sb.sha256_of({key: value for key, value in baseline.items() if key != "sha256"}):
            raise JobError(f"{cell.name} {tag}: the record of the baseline at this entry does not have the hash it names")
        negatives = accounts[plan["group"]][tag]["target_absent"]
        try:
            targets = sw.targets_of(negatives, study["common_target"], cell.quick)
        except sw.SweepError as error:
            raise JobError(f"{cell.name} {tag}: {error}") from None
        rule = targets["entry"]
        least = 1 if not rule["resolved"] else min(rule["negatives"], rule["needed"] if rule["ranked_at_target"]
                                                   else ws.EXPECTED_ALERTS)
        directory, config = where / "fits" / tag / "head", where / "fits" / tag / "head.settings.json"
        settings = dict(plan["budget"], schema=presence.SETTINGS_SCHEMA,
                        head_id=f"ws-{cell.short}-dd-srs-{tag}-{baseline['sha256'][:16]}",
                        threshold={"target_false_alarm": rule["target"], "min_negatives": least})
        write_once(config, settings)
        paths = {role: where / "samples" / tag / f"{role}.jsonl" for role in ws.OPEN_GROUPS}
        try:
            trainer.train(paths["training"], paths["validation"], specs[tag], settings, directory)
            freeze = read_json(directory / "freeze.json")
            head = presence.open_artifact(directory / "artifact", freeze["artifact"]["sha256"])
            samples = presence.read_samples(paths["validation"])
            logits = dmx.score_dd(head, samples)
            labels = [row["label"] for row in samples]
            common = sc.threshold_at(logits, labels, targets["common"]["allowed"],
                                     Fraction(study["common_target"]["alerts"], study["common_target"]["of"]))
        except (presence.PresenceError, features.FeaturesError, dmx.DomainMatrixError, dm.DomainError) as error:
            raise JobError(f"{cell.name}: the head of the entry {tag} was not fitted: {error}") from None
        scores = write_once(where / "scores" / f"{tag}.json", {
            "schema": dmx.SCORES_SCHEMA, "cell": cell.name, "chain": sb.CHAIN_PROJECT, "window": tag,
            "trained_on": sb.STAGE, "artifact_sha256": freeze["artifact"]["sha256"], "group": plan["group"],
            "windows": [row["window"] for row in samples], "labels": labels,
            "pairs": [row["pair"] for row in samples], "logits": logits})
        per_member = entry["windows_per_member"]
        heads.append({
            "id": settings["head_id"], "cell": cell.name, "chain": sb.CHAIN_PROJECT, "window": tag, "kept": False,
            "occasions": entry["occasions"], "windows_per_member": per_member, "trained_on": sb.STAGE,
            "directory": str(directory.relative_to(out)), "artifact_sha256": freeze["artifact"]["sha256"],
            "weights_sha256": freeze["artifact"]["weights_sha256"],
            "normalizer_sha256": freeze["artifact"]["normalizer_sha256"],
            "thresholds": {"entry": freeze["threshold"], "common": common}, "targets": targets,
            "settings_sha256": freeze["settings_sha256"], "budget_sha256": plan["budget_sha256"],
            "spec_sha256": freeze["input"]["spec_sha256"], "columns": freeze["input"]["columns"],
            "samples": {role: freeze["manifests"][role]["samples_sha256"] for role in ws.OPEN_GROUPS},
            "fit": freeze["fit"], "reload": freeze["reload"], "frozen_utc": freeze["frozen_utc"],
            "frozen_monotonic_ns": freeze["frozen_monotonic_ns"],
            "baseline_record_sha256": baseline["sha256"], "baseline_frozen_utc": baseline["frozen_utc"],
            "expected": {"present": members * per_member, "absent": members * per_member},
            "scores": {"file": str(scores.relative_to(out)), "sha256": digest(scores)},
            "account": {role: accounts[role][tag] for role in ws.OPEN_GROUPS}})
    # The head of the entry that the job of I-08 fitted: read, by the hashes of that job, and not fitted again.
    kept = cell.kept_entry()
    head, scores = cell.kept.head(kept["tag"])
    kept_point = cell.kept["point"]
    targets = sw.targets_of(head["threshold"]["negatives"], study["common_target"], True)
    heads.append({
        "id": head["id"], "cell": cell.name, "chain": sb.CHAIN_PROJECT, "window": kept["tag"], "kept": True,
        "occasions": kept["occasions"], "windows_per_member": 1, "trained_on": head["trained_on"],
        "directory": shown(cell.source_dir / cell.name / head["directory"]), "artifact_sha256": head["artifact_sha256"],
        "weights_sha256": head["weights_sha256"], "normalizer_sha256": head["normalizer_sha256"],
        "thresholds": {"entry": head["threshold"],
                       "common": head["threshold"] if targets["common"]["allowed"] == head["threshold"]["allowed"] else None},
        "targets": targets, "settings_sha256": head["settings_sha256"], "budget_sha256": head["budget_sha256"],
        "spec_sha256": head["spec_sha256"], "columns": head["columns"], "samples": head["samples"],
        "frozen_utc": head["frozen_utc"], "frozen_monotonic_ns": head["frozen_monotonic_ns"],
        "baseline_record_sha256": kept_point["sha256"], "baseline_frozen_utc": kept_point["frozen_utc"],
        "expected": head["expected"],
        "scores": {"file": shown(cell.source_dir / cell.name / head["scores"]["file"]), "sha256": head["scores"]["sha256"]},
        "account": head["account"], "read_from": f"the job of {sw.PARENT}: its head is kept as it is"})
    record = {"schema": "srs-sweep-chain/v1", "index": sw.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"],
              "fitted_after_the_freeze": all(item["frozen_utc"] >= item["baseline_frozen_utc"] for item in heads),
              "budget": plan["budget"], "budget_sha256": plan["budget_sha256"], "heads": heads,
              "reads": "the least squares on the comb of the SRS occasions, the bytes that the job of "
                       f"{sb.SOURCE_INDEX} kept, which the export of the job of {sw.PARENT} formed again from the stored "
                       "grid and held against them bit for bit",
              "tool": "the function train of scripts/train_presence.py, the tool that Sprint 3.4 accepted, called in "
                      "this process",
              "seconds": {"windows": seconds_windows, "fits": time.monotonic() - begun, "occasions": occasions},
              "utc": utc_now(), "graded": False}
    write_once(cell.record("chain"), record)
    cell.say(f"  {cell.name} chain: " + ", ".join(
        f"{item['window']} {item['account']['training']['windows']} training and "
        f"{item['account'][plan['group']]['windows']} validation windows, named after the record "
        f"{item['baseline_record_sha256'][:16]}" for item in heads if not item["kept"])
        + f"; {kept['tag']} is the head {head['id']} of the job of {sw.PARENT}")


# ---------------------------------------------------------------- place: where the target is
def stage_place(cell):
    from ocudu_cuda_isac.episodes import srs_sweep as reader

    fresh(cell, cell.directory / "places")
    begun = time.monotonic()
    rows = cell.rows(cell.plan["group"])
    try:
        found = reader.places(cell.source(), rows, list(cell.entries.values()), cell.resource, cell.region, cell.period_s,
                              cell.study["place"])
    except reader.KeptError as error:
        raise JobError(f"{cell.name}: {error}") from None
    made = {}
    for tag, lines in found.items():
        path = write_lines(cell.directory / "places" / f"{tag}.jsonl", lines)
        placed = [line["place"] for line in lines if line["place"] is not None]
        made[tag] = {"file": f"places/{tag}.jsonl", "sha256": digest(path), "windows": len(lines), "placed": len(placed),
                     "no_place": len(lines) - len(placed),
                     "peak_over_median_db": sw._spread([item["peak_over_median_db"] for item in placed
                                                        if item["peak_over_median_db"] is not None]),
                     "moving_db": sw._spread([item["moving_db"] for item in placed])}
    write_once(cell.record("place"), {
        "schema": "srs-sweep-place/v1", "index": sw.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
        "plan_sha256": cell.plan["sha256"], "rule": dict(cell.study["place"]), "entries": made,
        "what": "the peak, inside the search region, of the delay-Doppler map of the stored channel g H on the comb of "
                "each target-present window, with the window mean removed, without a taper and without a correction; a "
                "window that holds no moving power has no place",
        "members": len(rows), "seconds": time.monotonic() - begun, "utc": utc_now()})
    cell.say(f"  {cell.name} place: " + ", ".join(f"{tag} {item['placed']} of {item['windows']} target-present windows "
                                                  "hold a place" for tag, item in made.items()))


# ---------------------------------------------------------------- rows
def project_keys(scores):
    """The windows of a scores record as the keys of the decisions: (entry of the set, member, first occasion)."""
    made = []
    for name in scores["windows"]:
        parts = name.split("/")
        made.append((parts[1], parts[2], int(parts[3])))
    return made


def stage_rows(cell):
    out, plan, study = cell.directory, cell.plan, cell.study
    read, point, detect, chain, place = (read_json(cell.record(stage)) for stage in ("read", "point", "detect", "chain",
                                                                                     "place"))
    conditions = sc.conditions_of({"episodes": cell.rows(plan["group"])})
    members = read["members"]
    heads = {head["window"]: head for head in chain["heads"]}
    kept_rows = {row["id"]: row for row in cell.kept["rows"]["rows"]}
    sdk_reads = ("the stored grid of the SRS symbol in the E3 trace that the job of " + sw.PARENT + " wrote, in half "
                 "precision at the one scale of the cell; the SDK despreads it with its own pilot")
    project_reads = ("the least squares on the comb, formed from the stored grid of the SRS symbol: the bytes of the "
                     "kept least squares of " + sb.SOURCE_INDEX)
    rows, pairs, refusals, entries = [], [], [], []

    def base_row(identifier, tag, target, chain_name, reads, state, reason, rule, detection, by, acquisition, placed,
                 apart, floor, record_sha256, made_of):
        entry = cell.entries[tag]
        return sw.check_row({
            "schema": sw.ROW_SCHEMA, "id": identifier, "family": sw.FAMILY,
            "cells": [sw.cell_id(cell.name, tag, chain_name, entry["kept"])], "cell": cell.name, "set": cell.item["set"],
            "group": plan["group"], "chain": chain_name, "arm": sw.ARM if chain_name == sw.CHAIN_SDK else None,
            "stage": sb.STAGE, "reads": reads, "state": state, "reason": reason,
            "entry": {key: entry[key] for key in ("tag", "occasions", "windows_per_member")}, "target": target,
            "interval": {"occasions": entry["occasions"], "period_ms": entry["period_ms"],
                         "duration_ms": entry["duration_ms"]},
            "search_region": cell.region, "antennas": cell.resource["antennas"], "occasions": read["occasions"],
            "operating_point": rule, "detection": detection, "by_condition": by, "acquisition": acquisition,
            "at_target": placed, "separation": apart, "floor": floor, "baseline_record_sha256": record_sha256,
            "made_of": made_of, "label": sw.LABEL, "graded": False})

    for tag, entry in cell.entries.items():
        state, found, head = point["entries"][tag], detect["entries"][tag], heads[tag]
        record_sha256 = state["record"]["sha256"]
        baseline = cell.kept["point"] if entry["kept"] else read_json(cell.entry_dir(tag) / ENTRY_FILE)
        scores = read_json(base.located(head["scores"]["file"]) if entry["kept"] else out / head["scores"]["file"])
        if digest(base.located(head["scores"]["file"]) if entry["kept"] else out / head["scores"]["file"]) \
                != head["scores"]["sha256"]:
            raise JobError(f"{cell.name} {tag}: the scores of the head are not the file that its record binds")
        logits, labels, keys = scores["logits"], scores["labels"], project_keys(scores)
        firsts = [key[2] for key in keys]
        area = dm.area_under_curve(logits, labels)
        floor = dict(sb.floor_of(area, cell.parent["floor"]), kind="reported",
                     of="the floor of the entry of " + str(cell.member) + " occasions, the control of the sweep: an entry "
                        "under it is reported as that and is no blocked row (rule 14)")
        taken = head["account"][plan["group"]].get("acquisition_us")
        acquisition = {"window_ms": None if taken is None else taken / 1000.0, "occasions": entry["occasions"],
                       "windows_per_member": entry["windows_per_member"],
                       "what": "from the first sample of the window to the end of its last, by the times of its occasions"}
        places = {(line["episode_id"], line["case"], line["first_occasion"]): line["place"]
                  for line in lines_of(out / place["entries"][tag]["file"])}
        resolution = read["kept_entry"]["resolution"] if entry["kept"] else baseline.get("resolution")
        stated, by_target = [], {}
        for target in state["targets_stated"]:
            targets = head["targets"]
            # The released chain at this entry and this target.
            sdk_id = sw.row_id(cell.name, tag, target, sw.CHAIN_SDK)
            made_of = {"record": state["record"]["file"], "sha256": record_sha256,
                       "flags": baseline["flags"][target] if not entry["kept"] else baseline["flags"],
                       "changed": baseline.get("changed") or [], "listed": baseline.get("listed") or [],
                       "sdk": plan["sdk"]["commit"], "detection_file_sha256": baseline["detection_file"]["sha256"],
                       "corrections": read["kept_entry"]["corrections"] if entry["kept"] else baseline.get("corrections"),
                       "window": state["window"]}
            decided = found["targets"].get(target)
            decisions = None
            if state["state"] == "blocked":
                sdk_row = base_row(sdk_id, tag, target, sw.CHAIN_SDK, sdk_reads, "blocked", state["reason"], None, None,
                                   None, None, None, None, None, record_sha256, made_of)
            elif decided is None:
                sdk_row = base_row(sdk_id, tag, target, sw.CHAIN_SDK, sdk_reads, "blocked",
                                   f"the rule of the operating point is not met at the target {target} within the declared "
                                   "search of cfar.pfa", None, None, None, None, None, None, None, record_sha256, made_of)
            else:
                decisions = lines_of(out / decided["decisions"]["file"])
                absent = decided["detection"]["target_absent"]
                allowed = (baseline["operating_point"] if entry["kept"] else baseline["operating_points"][target])["allowed"]
                rule = {"group": plan["group"], "negatives": absent["of"], "allowed": allowed,
                        "target": targets[target]["target"], "met": absent["alerts"] <= allowed, "alerts": absent["alerts"],
                        "pfa": decided["pfa"]}
                try:
                    placed = sw.alerts_at_target(decisions, places, resolution, cell.region)
                except sw.SweepError as error:
                    raise JobError(f"{cell.name} {tag}: {error}") from None
                sdk_row = base_row(sdk_id, tag, target, sw.CHAIN_SDK, sdk_reads, "decided", None, rule,
                                   decided["detection"], decided["by_condition"], acquisition, placed, None, None,
                                   record_sha256, made_of)
            # The chain of this project at this entry and this target.
            threshold = head["thresholds"][target]
            if threshold is None:
                raise JobError(f"{cell.name} {tag}: the head holds no threshold at the target {target} that its entry "
                               "states")
            level = threshold["logit"]
            tally = base.tally_of(logits, labels, level, head["expected"])
            rule = {"group": plan["group"], "negatives": threshold["negatives"], "allowed": threshold["allowed"],
                    "target": targets[target]["target"], "met": threshold["exceeding"] <= threshold["allowed"],
                    "alerts": tally["target_absent"]["alerts"], "threshold_logit": level}
            project_id = sw.row_id(cell.name, tag, target, sw.CHAIN_PROJECT)
            fitted = {"artifact_sha256": head["artifact_sha256"], "head_id": head["id"], "spec_sha256": head["spec_sha256"],
                      "settings_sha256": head["settings_sha256"], "budget_sha256": head["budget_sha256"],
                      "columns": head["columns"], "trained_on": sb.STAGE, "window": tag, "area_under_curve": area,
                      "frozen_utc": head["frozen_utc"], "kept": head["kept"]}
            held = kept_rows.get(sb.row_id(cell.name, sb.CHAIN_PROJECT)) if entry["kept"] else None
            if held is not None and held["state"] == "blocked":
                # The control entry of the sweep is the row of I-08, and there the floor of rule 14 blocks: the
                # row is what that job kept, and it is the arm of no pair.
                project_row = base_row(project_id, tag, target, sw.CHAIN_PROJECT, project_reads, "blocked", held["reason"],
                                       None, None, None, None, None, None, floor, record_sha256, fitted)
            else:
                project_row = base_row(
                    project_id, tag, target, sw.CHAIN_PROJECT, project_reads, "decided", None, rule, tally,
                    sc.by_condition(logits, labels, scores["pairs"], conditions, level), acquisition, None,
                    sw.separation(logits, labels, scores["pairs"], firsts, level), floor, record_sha256, fitted)
            rows += [sdk_row, project_row]
            stated.append(target)
            by_target[target] = {"sdk": sdk_id, "project": project_id}
            try:
                pair = sw.check_pair(sdk_row, project_row)
            except sw.SweepError as error:
                refusals.append({"first": sdk_id, "second": project_id, "entry": tag, "target": target,
                                 "reason": str(error)})
                continue
            mine = {sw.key_of(item): (item["eligible"], bool(item["alert"])) for item in decisions}
            theirs = {key: (True, value > level) for key, value in zip(keys, logits)}
            table = {label: sw.pair_table({key: value for key, value in mine.items() if key[1] == case},
                                          {key: value for key, value in theirs.items() if key[1] == case})
                     for label, case in (("target_absent", sw.ABSENT), ("target_present", sw.PRESENT))}
            pairs.append(dict(pair, table=table, windows=2 * members * entry["windows_per_member"],
                              at_the_ceiling={"first": sw.ceiling(sdk_row), "second": sw.ceiling(project_row)}))
        entries.append({
            "tag": tag, "occasions": entry["occasions"], "windows_per_member": entry["windows_per_member"],
            "duration_ms": entry["duration_ms"], "doppler_cell_hz": entry["doppler_cell_hz"], "kept": entry["kept"],
            "targets_stated": stated, "rows": by_target,
            "baseline": {"state": state["state"], "reason": state["reason"], "blocked_by": state.get("blocked_by"),
                         "record_sha256": record_sha256,
                         "record": state["record"]["file"], "frozen_utc": state["frozen_utc"], "pfa": state["pfa"],
                         "window": state["window"],
                         "corrections": read["kept_entry"]["corrections"] if entry["kept"] else baseline.get("corrections"),
                         "resolution": resolution},
            "chain": {"head": head["id"], "artifact_sha256": head["artifact_sha256"], "frozen_utc": head["frozen_utc"],
                      "kept": head["kept"], "area_under_curve": area, "floor": floor},
            "place": place["entries"][tag], "acquisition": acquisition})
    by_id = {row["id"]: row for row in rows}
    # The figures of the entry that is read, against the rows and the pair that the job of I-08 kept.
    kept_tag = cell.kept_entry()["tag"]
    against = {"entry": kept_tag, "rows": {}, "pair": None}
    for chain_name, kept_id in ((sw.CHAIN_SDK, sb.row_id(cell.name, sb.CHAIN_SDK, sw.ARM)),
                                (sw.CHAIN_PROJECT, sb.row_id(cell.name, sb.CHAIN_PROJECT))):
        mine, theirs = by_id[sw.row_id(cell.name, kept_tag, "entry", chain_name)], kept_rows[kept_id]
        same = mine["state"] == theirs["state"] and mine["detection"] == theirs["detection"] \
            and mine["by_condition"] == theirs["by_condition"]
        against["rows"][kept_id] = {"row": mine["id"], "equal": same}
        if not same:
            raise JobError(f"{cell.name}: the row {mine['id']} of the entry {kept_tag} does not hold the counts of the row "
                           f"{kept_id} that the job of {sw.PARENT} kept")
    kept_pairs = [pair for pair in cell.kept["rows"]["pairs"] if pair["first"] == sb.row_id(cell.name, sb.CHAIN_SDK, sw.ARM)]
    mine = next((pair for pair in pairs if pair["entry"] == kept_tag and pair["target"] == "entry"), None)
    if kept_pairs or mine:
        equal = bool(kept_pairs) and mine is not None and kept_pairs[0]["table"] == mine["table"]
        against["pair"] = {"equal": equal, "table": mine["table"] if mine else None}
        if not equal:
            raise JobError(f"{cell.name}: the pair of the entry {kept_tag} does not hold the table of the pair that the "
                           f"job of {sw.PARENT} kept")
    summary = {"detects_at": study["summary"]["detects_at"], "chains": {}, "differences": []}
    for chain_name in (sw.CHAIN_SDK, sw.CHAIN_PROJECT):
        summary["chains"][chain_name] = {target: sw.shortest(
            [row for row in rows if row["chain"] == chain_name and row["target"] == target],
            study["summary"]["detects_at"]) for target in sw.TARGETS}
    for pair in pairs:
        table = pair["table"]["target_present"]
        summary["differences"].append({"entry": pair["entry"], "target": pair["target"],
                                       "the_released_chain_alone": table["first_only"],
                                       "this_project_alone": table["second_only"], "both": table["both"],
                                       "neither": table["neither"], "at_the_ceiling": pair["at_the_ceiling"]})
    record = {"schema": "srs-sweep-rows/v1", "index": sw.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "entries": entries, "rows": rows, "pairs": pairs, "not_paired": refusals,
              "against_the_job_of_i08": against, "summary": summary, "label": sw.LABEL, "graded": False,
              "utc": utc_now()}
    write_once(cell.record("rows"), record)
    cell.say(f"  {cell.name} rows: {len(rows)} rows of {len(entries)} entries, "
             f"{sum(row['state'] == 'blocked' for row in rows)} blocked, {len(pairs)} pair(s) of {sw.FAMILY}, "
             f"{len(refusals)} pairing(s) refused; the entry {kept_tag} holds the counts of the job of {sw.PARENT}")


RUNNERS = {"read": stage_read, "point": stage_point, "detect": stage_detect, "chain": stage_chain,
           "place": stage_place, "rows": stage_rows}


# ---------------------------------------------------------------- the record of the step
def write_record(plan, study, parent, job, source):
    """srs_sweep.json and registry.json, from the records of every cell. Checked before they are written."""
    job = Path(job)
    environment = read_json(job / ENVIRONMENT_FILE)
    cells, artifacts, baselines = {}, [], []
    for name, item in plan["cells"].items():
        out = job / name
        read, point, chain, rows = (read_json(out / RECORDS[stage]) for stage in ("read", "point", "chain", "rows"))
        cells[name] = {"set": item["set"], "search_region": item["search_region"], "member": item["member"],
                       "occasions": read["occasions"], "members": read["members"],
                       "read_as_written": {"files": read["files"]["held_against_their_hashes"],
                                           "decisions": read["kept_entry"]["decisions"]},
                       "read_at_the_pin": read["read_at_the_pin"], "entries": rows["entries"], "rows": rows["rows"],
                       "pairs": rows["pairs"], "not_paired": rows["not_paired"],
                       "against_the_job_of_i08": rows["against_the_job_of_i08"], "summary": rows["summary"],
                       "fitted_after_the_freeze": chain["fitted_after_the_freeze"]}
        for head in chain["heads"]:
            artifacts.append({"id": head["id"], "cell_profile": name, "set": item["set"], "chain": sb.CHAIN_PROJECT,
                              "window": head["window"], "family": sw.FAMILY, "trained_on": head["trained_on"],
                              "built_in": sw.PARENT if head["kept"] else sw.INDEX, "sha256": head["artifact_sha256"],
                              "budget_sha256": head["budget_sha256"],
                              "baseline_record_sha256": head["baseline_record_sha256"],
                              "thresholds": {target: None if value is None else {
                                  key: value[key] for key in ("logit", "target_false_alarm", "negatives", "allowed")}
                                  for target, value in head["thresholds"].items()}})
        for tag, state in point["entries"].items():
            baselines.append({"cell_profile": name, "set": item["set"], "chain": sb.CHAIN_SDK, "arm": sw.ARM, "entry": tag,
                              "occasions": item["entries"][tag]["occasions"], "state": state["state"],
                              "sha256": state["record"]["sha256"], "pfa": state["pfa"],
                              "built_in": sw.PARENT if item["entries"][tag]["kept"] else sw.INDEX,
                              "frozen_utc": state["frozen_utc"], "search_region": item["search_region"]})
    stated = parent["stated_cell"]
    record = {
        "schema": sw.RECORD_SCHEMA, "index": sw.INDEX, "selector": sw.SELECTOR, "family": sw.FAMILY,
        "mode": plan["mode"], "plan_sha256": plan["sha256"], "study": plan["study"], "source": plan["source"],
        "protocol": plan["protocol"], "job_of": {"index": sw.PARENT, "directory": shown(source)},
        "sdk": {"name": sb.SDK_NAME, "commit": plan["sdk"]["commit"], "url": plan["sdk"]["url"],
                "environment": environment},
        "common_target": plan["common_target"], "place": dict(study["place"]), "corrections": dict(study["corrections"]),
        "cells": cells,
        "stated_cell": {"cell": stated, "beside_it_and_never_pooled": sorted(name for name in cells if name != stated)},
        "what_a_row_can_state": "a pair varies the chain at one interval, and the intervals are stated side by side and "
                                "are not pooled; an entry at its ceiling shows no difference and no equality (rule 15)",
        "label": sw.LABEL, "graded": False, "host": platform.node(), "utc": utc_now()}
    try:
        sw.check_record(record)
    except sw.SweepError as error:
        raise JobError(f"the record of the step is refused: {error}") from None
    write_once(job / REGISTRY_FILE, {"schema": "sweep-registry/v1", "index": sw.INDEX, "plan_sha256": plan["sha256"],
                                     "artifacts": artifacts, "baselines": baselines, "utc": utc_now()})
    write_once(job / RECORD_FILE, record)
    return record


# ---------------------------------------------------------------- cost
def tree_bytes(directory):
    return sum(path.stat().st_size for path in Path(directory).rglob("*") if path.is_file())


def cost_of(probe_plan, probe_job, plan, study, parent, below):
    """What the job costs on this host, from a finished quick job: the srs-sweep-cost/v1 record.

    A run of the SDK costs its start and its windows (rule 23 of the testing page): the quick
    job holds a run on two sizes at its longest decided entry, and a line through them separates
    the two. Reading the kept job grows with its bytes, and the windows of the chain and the
    places with the occasions. The entries of the job are counted from the kept job of I-07,
    of which no array is opened. below is the directory of that job.
    """
    search = 2 + parent["arms"]["at_point"]["search"]["bisections"]
    cells, hours, total = {}, 0.0, 0
    for name, item in plan["cells"].items():
        out = Path(probe_job) / name
        read, point, chain, place = (read_json(out / RECORDS[stage]) for stage in ("read", "point", "chain", "place"))
        entries = read_json(Path(below) / name / "entries.json")["entries"]
        count = {role: sum(row["group"] == role for row in entries) for role in ws.OPEN_GROUPS}
        members, measured = count[plan["group"]], read["members"]
        process = point["process"] or {"seconds_per_run": 0.0, "seconds_per_window": 0.0, "fit": "no decided entry"}
        start, rate = process["seconds_per_run"], process["seconds_per_window"]
        runs, seconds, refused = 0, 0.0, []
        for tag, entry in item["entries"].items():
            if entry["kept"]:
                continue
            if point["entries"][tag]["state"] == "blocked":
                # The quick job ran the SDK's command at this entry and the SDK answered that it decides on no
                # window of it. The answer is of the configuration or of the clock of the trace, which the job
                # shares with the quick job, so the entry costs the job the one run that asks again.
                refused.append(tag)
                runs += 1
                seconds += start
                continue
            # At most: two searches that share their first runs, and the target-present trace at both values.
            most = 2 * search + 2
            runs += most
            seconds += most * (start + rate * members * entry["windows_per_member"])
        occasions = 2 * (count["training"] + count[plan["group"]]) * item["member"]["occasions"]
        per_occasion = chain["seconds"]["windows"] / max(chain["seconds"]["occasions"], 1)
        seconds += occasions * per_occasion + chain["seconds"]["fits"]
        seconds += (read["seconds"] + place["seconds"]) * members / max(measured, 1)
        size = tree_bytes(out) * members / max(measured, 1)
        cells[name] = {"entries": count, "runs_of_the_sdk_at_most": runs, "refused_in_the_quick_job": refused,
                       "hours": seconds / 3600.0, "bytes": int(size),
                       "measured": {"seconds_per_run": start, "seconds_per_window": rate, "fit": process["fit"],
                                    "runs": process.get("runs"), "seconds_per_occasion_of_the_chain": per_occasion,
                                    "seconds_of_the_fits": chain["seconds"]["fits"],
                                    "seconds_of_read_and_place": read["seconds"] + place["seconds"]}}
        hours += seconds / 3600.0
        total += int(size)
    bound = study["cost"]["approval_above"]
    return {"schema": COST_SCHEMA, "index": plan["index"], "host": platform.node(), "utc": utc_now(),
            "job": {"plan_sha256": plan["sha256"], "binding_sha256": binding_of(plan)},
            "measured_by": {"plan_sha256": probe_plan["sha256"], "job": shown(probe_job), "processes": 1},
            "hours": hours, "bytes": total, "cells": cells, "approval_above": dict(bound),
            "needs_approval": hours > bound["hours"] or total > bound["bytes"],
            "rule": "for each cell and each further entry: the runs of the SDK that two declared searches and the "
                    "target-present trace allow at most, each its start and its windows; the occasions of the chain; and "
                    "the reading of the kept job and the places, by its members. Each rate was measured by the quick job "
                    "of this tree as one process on this host: an estimate, and no expectation of a gate. An entry that "
                    "the SDK refused in the quick job costs the one run that asks it again: the first quick check of the "
                    "step counted both searches at such an entry and wrote 53 min for a job of about three (rule 16)"}


def check_start(plan, study, cost, approved_by, say=print):
    """May the job start? It names the cost of the quick check of this tree, and above the bound who approved it."""
    if not isinstance(cost, dict) or cost.get("schema") != COST_SCHEMA:
        raise JobError(f"the cost is no {COST_SCHEMA} record: it is sweep_cost.json of make check-i08")
    if (cost.get("job") or {}).get("binding_sha256") != binding_of(plan):
        raise JobError(f"the cost was written for the study {str((cost.get('job') or {}).get('binding_sha256'))[:16]}, and "
                       f"the tree holds {binding_of(plan)[:16]}: write the cost of this tree first, with make check-i08")
    bound = study["cost"]["approval_above"]
    say(f"run_srs_sweep: the quick check wrote about {60 * cost['hours']:.0f} min and {cost['bytes'] / 1e9:.2f} GB for "
        f"this job on {cost.get('host')}")
    if cost["hours"] > bound["hours"] or cost["bytes"] > bound["bytes"]:
        if not approved_by or not str(approved_by).isascii():
            raise JobError(f"the cost of this job lies above {bound['hours']:g} h or {bound['bytes'] / 1e9:g} GB: review "
                           "it, then start the job with --approved-by NAME")
        say(f"  above the bound of the study; approved by {approved_by}")
    else:
        say(f"  below {bound['hours']:g} h and {bound['bytes'] / 1e9:g} GB: the job asks for no approval")


# ---------------------------------------------------------------- the job
def hold_environment(parent, job, source, say=print):
    """Hold isac-sdk against the proof that the job of I-08 kept, at every start of this job.

    The entry of 32 occasions was decided by the environment that that job proved, file for
    file against the pin and by the SDK's own tests. The other entries are run by the same
    files or by none: the SDK's tests are not run a second time, and a changed environment is
    proven by a job of I-08 of its own.
    """
    proof = Path(source) / base.VERIFY_FILE
    verified = read_json(proof)
    problem = sb.check(lambda: sb.check_verify(verified, base.Sdk(parent).commit))
    if problem:
        raise JobError(f"the job of {sw.PARENT} holds no proof of the environment of the SDK: {problem}")
    Path(job).mkdir(parents=True, exist_ok=True)
    facts = base.probe(base.Sdk(parent), Path(job) / "probe.log")
    found = sb.sha256_of(base.installed_files(facts))
    if found != verified["files"]["sha256"]:
        raise JobError(f"the environment of the SDK imports other files now than the job of {sw.PARENT} verified "
                       f"({shown(proof)}): the entries of a sweep are run by one environment. Make it again with make "
                       f"baseline-env, and prove a changed one with a job of {sw.PARENT}")
    path = Path(job) / ENVIRONMENT_FILE
    if not path.is_file():
        write_once(path, {"schema": "srs-sweep-environment/v1", "index": sw.INDEX, "proof": shown(proof),
                          "proof_sha256": digest(proof), "files_sha256": found, "files": verified["files"]["compared"],
                          "sdk": verified["sdk"], "tests": {key: verified["tests"][key] for key in (
                              "passed", "failed", "skipped", "summary")},
                          "runtime": {"python": verified["environment"]["python"],
                                      "torch": verified["environment"]["torch"]},
                          "what": f"the files that isac-sdk imports are those that the job of {sw.PARENT} proved against "
                                  "the pin; the SDK's own tests ran in that proof and are not run again",
                          "utc": utc_now()})
    say(f"run_srs_sweep: isac-sdk imports the {verified['files']['compared']} files that the job of {sw.PARENT} proved "
        f"against the pin {verified['sdk']['commit'][:12]}, one digest {found[:16]}")
    return found


def tree_state():
    """The commit of the checkout, whether its tree was committed, and what Git named where it was not.

    (commit, True, False or None where Git is absent, the lines of git status --porcelain). An
    untracked file is a change as well: the gate of a step reads a tree without one.
    """
    def ask(*words):
        done = subprocess.run(["git", "-C", str(ROOT), *words], capture_output=True, text=True, check=False)
        return done.returncode, done.stdout

    status, commit = ask("rev-parse", "HEAD")
    if status != 0:
        return None, None, []
    status, changed = ask("status", "--porcelain")
    lines = [printable(line, 200) for line in changed.splitlines() if line.strip()]
    return commit.strip() or None, (not lines) if status == 0 else None, lines[:20]


def state(plan, job):
    return {name: {stage: (Path(job) / name / RECORDS[stage]).is_file() for stage in STAGES} for name in plan["cells"]}


def complete(plan, job):
    return all(all(found.values()) for found in state(plan, job).values()) and (Path(job) / RECORD_FILE).is_file() \
        and (Path(job) / ENVIRONMENT_FILE).is_file()


def run(plan, study, parent, job, source, host_held=False, only_cells=None, only_stages=None, cost=None,
        approved_by=None, say=print, uncommitted=False):
    """Run or resume a job. Returns 0 when every stage of every cell has its record and the record of the step is written."""
    job, source = Path(job), Path(source)
    if not (source / "job.json").is_file():
        raise JobError(f"the job of {sw.PARENT} is not in {shown(source)}: this step reads what that job kept. Name its "
                       "directory with --source")
    if not base.Sdk(parent).python.is_file():
        raise JobError(f"the environment {parent['sdk']['environment']} is not made: make baseline-env")
    stages = [stage for stage in STAGES if only_stages is None or stage in only_stages]
    names = [name for name in plan["cells"] if only_cells is None or name in only_cells]
    if plan["mode"] == "job" and any(not (job / name / RECORDS[stage]).is_file() for name in names for stage in stages):
        if cost is None:
            raise JobError("the job starts with the cost that the quick check of this tree wrote: run --cost FILE, with "
                           "sweep_cost.json of make check-i08")
        check_start(plan, study, cost, approved_by, say)
    if (job / "job.json").is_file():
        known = read_json(job / "job.json")
        if known.get("plan", {}).get("sha256") != plan["sha256"]:
            raise JobError(f"{shown(job)} holds the job of the plan {str(known.get('plan', {}).get('sha256'))[:16]}, and "
                           f"this plan is {plan['sha256'][:16]}: a changed study runs in a directory of its own")
    else:
        commit, committed, changes = tree_state()
        if committed is False and plan["mode"] == "job":
            named = "; ".join(changes[:6]) + (f" and {len(changes) - 6} more" if len(changes) > 6 else "")
            if not uncommitted:
                raise JobError(f"the tree holds changes or files that are in no commit: {named}. A job that will be "
                               "cited runs on a committed tree (rule 27), and an untracked file is a change as well. "
                               "Commit or move them and start again: nothing was written. To record a start on the "
                               "tree as it is, add --uncommitted, and the gate will say that the job did so")
            say(f"run_srs_sweep: NOTE the job starts on a tree with changes or files that are in no commit: {named}. "
                "The start is recorded with them (rule 27), and the gate will say so")
        write_once(job / "job.json", {"schema": JOB_SCHEMA, "plan": plan, "created_utc": utc_now(),
                                      "host": platform.node(), "commit": commit, "tree_committed": committed,
                                      "tree_changes": changes, "python": platform.python_version(),
                                      "source": shown(source), "cost": cost, "approved_by": approved_by})
    with Host(job.name, host_held, job / f"lock-{utc_now().replace(':', '')}.log"):
        hold_environment(parent, job, source, say)
        for name in names:
            cell = Cell(plan, study, parent, name, job, source, say)
            try:
                for stage in stages:
                    if cell.record(stage).is_file():
                        say(f"run_srs_sweep: {name} {stage}: done ({shown(cell.record(stage))})")
                        continue
                    earlier = [before for before in STAGES[:STAGES.index(stage)] if not cell.record(before).is_file()]
                    if earlier:
                        raise JobError(f"{name}: the stage {stage} needs the record of the stage {earlier[0]} first")
                    say(f"run_srs_sweep: {name} {stage}: started {utc_now()}")
                    begun = time.monotonic()
                    cell.directory.mkdir(parents=True, exist_ok=True)
                    RUNNERS[stage](cell)
                    say(f"run_srs_sweep: {name} {stage}: finished in {time.monotonic() - begun:.0f} s")
            finally:
                cell.close()
    if all(all(found.values()) for found in state(plan, job).values()) and not (job / RECORD_FILE).is_file():
        write_record(plan, study, parent, job, source)
    return 0 if complete(plan, job) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("plan", "run", "status"))
    parser.add_argument("--study", type=Path, help=f"the declared study (default: {STUDY})")
    parser.add_argument("--job", type=Path, help="the job directory (default: results/runs/i08-sweep-<plan hash>)")
    parser.add_argument("--source", type=Path,
                        help=f"the directory of the job of {sw.PARENT} to read (default: that of its plan)")
    parser.add_argument("--probe", action="store_true",
                        help=f"the smallest instance: on a quick job of {sw.PARENT}, which --source names")
    parser.add_argument("--cell", action="append", choices=tuple(sb.CELL_SHORT), help="only this cell (repeatable)")
    parser.add_argument("--stage", action="append", choices=STAGES, help="only this stage (repeatable)")
    parser.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    parser.add_argument("--cost", type=Path, help="run: sweep_cost.json of make check-i08, written on this host")
    parser.add_argument("--approved-by", help="run: who approved a cost above the bound of the study")
    parser.add_argument("--uncommitted", action="store_true",
                        help="run: start the job on a tree with changes or untracked files, and record that it did")
    args = parser.parse_args(argv)
    try:
        if args.probe and args.source is None and args.command == "run":
            raise JobError(f"--probe reads the quick job of {sw.PARENT} that a quick check left: name its directory with "
                           "--source")
        plan, study, parent, source, present = resolve(args.study, args.source, args.probe)
        job = args.job or default_job(plan)
        if args.command == "plan":
            missing = describe(plan, study, parent, job, source, present)
            print("run_srs_sweep: the plan resolves; " + ("on this host it lacks " + " and ".join(missing) if missing
                                                            else "this host holds what it reads")
                  + "; nothing was launched or written")
            return 0
        if args.command == "status":
            describe(plan, study, parent, job, source, present)
            for name, found in state(plan, job).items():
                print(f"  {name}: " + ", ".join(f"{stage} {'done' if found[stage] else 'open'}" for stage in STAGES))
            print("run_srs_sweep: the job is " + ("complete" if complete(plan, job) else "not complete"))
            return 0 if complete(plan, job) else 1
        cost = read_json(args.cost) if args.cost else None
        status = run(plan, study, parent, job, source, args.host_held, args.cell, args.stage, cost, args.approved_by,
                     uncommitted=args.uncommitted)
        print(f"run_srs_sweep: the job in {shown(job)} is " + ("complete" if status == 0 else
                                                                "not complete: stages remain"))
        return status
    except ERRORS + (ValueError, OSError) as error:
        print(f"run_srs_sweep: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
