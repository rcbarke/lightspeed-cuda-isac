#!/usr/bin/env python3
"""The two controls of the learned suppressor (implementation index I-21): the tool of the step.

    python scripts/ws_controls.py plan
    python scripts/ws_controls.py mover                  # a synthetic mover inside and outside the band, both arms
    python scripts/ws_controls.py validate               # the matched detector on the validation traces
    python scripts/ws_controls.py freeze --by "NAME"     # the record of the controls, once
    python scripts/ws_controls.py run                    # the matched detector on the held-out traces
    python scripts/ws_controls.py reduce                 # metrics, findings and notes

The probe of I-20 showed that the zero counts of the released chain with the checkpoint are
those of a detector that, with the stage on, evaluates a band of path lengths in which no return
of the room lies, while the arm without the stage evaluates every cell: the pair of F15 is no
like-for-like comparison of what the network does. This tool runs the two controls that stand
behind that finding, by baselines/aerial_isac_sdk/suppressor_controls.py in the environment of
the SDK. The rules are those of src/ocudu_cuda_isac/evaluation/controls.py.

  mover     reads no entry of a set: three synthetic members, the checkpoint and --no-neural-mti
  validate  reads the validation traces of the kept job of I-19 and forms every threshold
  freeze    writes experiments/infocom_ws/controls/controls.json once: the declared study, the
            record of the mover, which must hold, the validation record and every threshold,
            by hash, behind the seal of version 1 and the seal of the addendum
  run       reads the held-out traces of the unit neuralmti-100 of the addendum, behind the
            freeze, once
  reduce    forms the counts at the frozen thresholds, the paired differences with their
            intervals and the notes. It launches nothing

Nothing is written below a directory that the addendum of I-20 holds in an archive: the records
of a host go to results/runs/i21-controls-<hash>, and those of the tree to
experiments/infocom_ws/controls. No file that the addendum holds by hash is edited. A record of
this step carries the label control and grades nothing. mover, validate and run hold the host by
rule G5 while they launch.
"""

import argparse
import json
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import addendum as ad  # noqa: E402
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import controls as ct  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import ws_addendum as base  # noqa: E402

SDK_FILE = "suppressor_controls.py"
MOVER_FILE, VALIDATION_FILE, HELD_OUT_FILE = "mover.json", "validation.json", "held_out.json"
METRICS_FILE, FINDINGS_FILE, NOTES_FILE = "metrics.json", "findings.json", "notes.md"
UNIT = ad.UNITS[sp.INDEX]
ERRORS = (ct.ControlsError, ad.AddendumRecordError, base.AddendumError, cp.CampaignError, sp.SuppressorError,
          ws.WorkshopError)


class ControlsToolError(ValueError):
    """A command of the controls cannot go on. The message says why."""


def job_tool():
    import run_srs_suppressor

    return run_srs_suppressor


def load_study(root=ROOT):
    path = Path(root) / ct.STUDY_FILE
    try:
        return ct.check_study(json.loads(path.read_text(encoding="ascii")))
    except (OSError, ValueError) as error:
        if isinstance(error, ct.ControlsError):
            raise ControlsToolError(f"the declared study {ct.STUDY_FILE} is refused: {error}") from None
        raise ControlsToolError(f"the declared study {ct.STUDY_FILE} cannot be read: {error}") from None


def frozen(root=ROOT):
    """The frozen record of the controls under its checker, with the study as it holds it, or None before the freeze."""
    path = Path(root) / ct.RECORD_FILE
    if not path.is_file():
        return None
    record = ct.check_record(cp.load_json(path))
    if cp.file_sha256(Path(root) / ct.STUDY_FILE) != record["study"]["sha256"]:
        raise ControlsToolError(f"{ct.STUDY_FILE} does not have the hash that the frozen record of the controls holds, "
                                f"{record['study']['sha256'][:16]}: nothing enters a control behind its freeze")
    return record


class Places:
    """Where a command reads and writes. A unit case names every one of them; on a host they are those of the tree."""

    def __init__(self, root=ROOT, out=None, kept=None, job=None, results=None, study_path=None, quick=False, tool=None,
                 host_held=False):
        self.root, self.out, self.kept, self.job = Path(root), out, kept, job
        self.results = Path(results) if results else self.root / cp.RESULTS_ROOT
        self.study_path, self.quick, self._tool, self.host_held = study_path, quick, tool, host_held

    @property
    def tool(self):
        """The tool of the job of I-19, read where a command first needs it: the reduction needs none."""
        if self._tool is None:
            self._tool = job_tool()
        return self._tool

    def validation(self, say):
        """The kept job of I-19 as a job of its tool: (the job, its plan, the study of the suppressor)."""
        tool, root = self.tool, self.root
        plan_, sup_study, protocol = tool.resolve(self.study_path, probe=self.quick)
        lists, _ = base.load_lists(root / base.LISTS_FILE)
        job = Path(self.kept) if self.kept else root / lists["kept"]["i19"]["directory"]
        if not (job / "traces.json").is_file() or not (job / "points.json").is_file():
            raise ControlsToolError(f"the kept job of {sp.INDEX}, {base.shown(job, root)}, holds no traces on this host")
        known = cp.load_json(job / "job.json")["plan"]
        if known["sha256"] != plan_["sha256"]:
            raise ControlsToolError(f"{base.shown(job, root)} holds the job of the plan {known['sha256'][:16]}, and the "
                                    f"study of the tree resolves to {plan_['sha256'][:16]}")
        return tool.Job(plan_, sup_study, protocol, job, say), plan_, sup_study

    def held_out(self, say, addendum):
        """The job of the unit neuralmti-100 of the addendum on this host, as a job of the tool of I-19."""
        tool, root = self.tool, self.root
        seal = base.seal_of_version_1(root)
        held, _, sup_study, _ = base.held_out_plan(tool, self.study_path, self.quick, seal, UNIT)
        found = [Path(self.job)] if self.job else sorted(
            (self.results / base.STAGE / "hosts").glob(f"*/units/{UNIT}/job"))
        found = [job for job in found if (job / "job.json").is_file() and (job / "traces.json").is_file()]
        if len(found) != 1:
            raise ControlsToolError(f"this host holds {len(found)} jobs of the unit {UNIT} of the addendum with their "
                                    f"traces below {base.shown(self.results / base.STAGE, root)}, where one is read: "
                                    "python scripts/ws_addendum.py run, of I-20, makes it")
        job = found[0]
        known = cp.load_json(job / "job.json")
        if known["plan"]["sha256"] != held["sha256"] or known.get("addendum_seal") != addendum["seal"]["sha256"]:
            raise ControlsToolError(f"{base.shown(job, root)} is not the held-out job of the unit behind the frozen "
                                    "addendum of this tree: its plan or the seal that it names is another")
        return tool.Job(held, sup_study, ws.Records(root / base.RECORDS).protocol, job, say), sup_study

    def run_dir(self, plan_sha256):
        if self.out:
            return Path(self.out)
        named = ct.sha256_of({"study": cp.file_sha256(self.root / ct.STUDY_FILE), "plan": plan_sha256})[:16]
        return self.root / base.RUNS / f"i21-controls-{named}"


def write_once(path, value):
    try:
        return base.write_once(path, value)
    except base.AddendumError as error:
        raise ControlsToolError(str(error)) from None


def launch_sdk(places, work, request, where, mode=None):
    """One launch of the SDK-side file of the step in a directory of its own. A launch that has its record is read
    and never made twice. Returns the record that the file wrote."""
    tool, target = places.tool, where / "run.json"
    if not target.is_file():
        if where.exists():
            shutil.rmtree(where)
        where.mkdir(parents=True)
        base.write_json(where / "request.json", request)
        command = [work.sdk.python, "-I", work.sdk.adapter / SDK_FILE, "--request", where / "request.json", "--output",
                   where / "run.partial.json"] + (["--mover", where / "work"] if mode == "mover" else [])
        status, last = tool.launch(command, where / "controls.log", work.sdk.study["timeout_s"],
                                   tool.baseline_tool.sdk_env(), cwd=where)
        if status != 0 or not (where / "run.partial.json").is_file():
            raise ControlsToolError(f"the control ended with status {status} in {base.shown(where, places.root)}: {last} "
                                    f"({base.shown(where / 'controls.log', places.root)}). Send that log back; nothing "
                                    "else of this step is run before its cause is known")
        (where / "run.partial.json").rename(target)
    return cp.load_json(target)


def facts_of(places, work, study):
    checkpoint, weights = work.checkpoint()
    return {"index": ct.INDEX, "label": ct.LABEL, "graded": False, "plan_sha256": work.plan["sha256"],
            "checkpoint_sha256": checkpoint["weights"]["sha256"],
            "study_sha256": cp.file_sha256(places.root / ct.STUDY_FILE),
            "sdk_file_sha256": cp.file_sha256(work.sdk.adapter / SDK_FILE),
            "detection_file": work.study["sdk"]["detection_file"], "cadence": work.cadence, "host": platform.node(),
            "utc": base.utc_now()}, weights


# ---------------------------------------------------------------- the control of a mover
def mover(places, say=print):
    """The control of a mover, with the released checkpoint and without the stage. Returns its record."""
    root, study = places.root, load_study(places.root)
    if frozen(root) is not None:
        raise ControlsToolError("the controls are frozen: the control of a mover is run before the freeze and bound by it")
    work, plan_, sup_study = places.validation(say)
    out = places.run_dir(plan_["sha256"])
    if (out / MOVER_FILE).is_file():
        say(f"  mover: done ({base.shown(out / MOVER_FILE, root)})")
        return cp.load_json(out / MOVER_FILE)
    facts, weights = facts_of(places, work, study)
    request = ct.mover_request(study, sup_study, work.resource, work.plan["cell"]["occasion_period_ns"], work.cadence,
                               work.sdk.export, weights, sup_study["run"]["device"])
    out.mkdir(parents=True, exist_ok=True)
    with places.tool.Host(out.name, places.host_held, out / f"lock-{base.utc_now().replace(':', '')}.log"):
        made = launch_sdk(places, work, request, out / "mover", "mover")
    reading = ct.mover_reading(made, work.cadence, study)
    record = dict(facts, schema=ct.MOVER_SCHEMA, members=study["mover"]["members"], reading=reading,
                  software=made.get("software"), stand_in=made.get("stand_in"),
                  runs={arm: {"status": run["status"], "argv": run["argv"], "results": run.get("results"),
                              "intervals": run["intervals"]} for arm, run in made["runs"].items()},
                  what="a synthetic mover inside and outside the band that the detector of the pin evaluates with the "
                       "stage on: a diagnostic that reads no entry of a set, no arm and no row")
    record["sha256"] = ct.sha256_of(record)
    write_once(out / MOVER_FILE, record)
    band = reading["evaluated_path_m"]
    say(f"  mover: {reading['verdict'].upper()}; with the stage on the detector evaluates "
        + ("no cell" if band is None else f"path lengths of {band[0]:.1f} to {band[1]:.1f} m"))
    for name in ct.MEMBERS:
        entry = reading["members"][name]
        paths = entry["path_m"]
        say(f"    {name}" + ("" if not paths else f", strongest cell at {min(paths):.1f} to {max(paths):.1f} m") + ": "
            + "; ".join(f"{arm} reported {entry[arm]['reported']} of {entry[arm]['intervals']} decided intervals"
                        + ("" if not entry[arm]["readings"] else " (" + ", ".join(
                            f"{count} {key}" for key, count in sorted(entry[arm]["readings"].items())) + ")")
                        for arm in ct.ARMS))
    for text in reading["differs"]:
        say(f"    DIFFERS: {text}")
    say(f"  mover: {base.shown(out / MOVER_FILE, root)} ({record['sha256'][:16]})"
        + ("" if not reading["differs"] else ". Send this record back before anything else of the step is run"))
    return record


# ---------------------------------------------------------------- the matched detector
def matched_run(places, work, sup_study, study, out, group, say):
    """The matched detector on the traces of one job: the lines of both conditions, and what each launch read."""
    tool = places.tool
    region = base.region_of(sup_study, work.resource["carrier"]["carrier_hz"])
    flags = [str(word) for word in tool.flags_of(work, ct.ARMS[0])]
    lines, parts, window = [], {}, None
    for condition in study["matched"]["conditions"]:
        for case in study["matched"]["cases"]:
            where = out / group / condition / case
            argv = [str(word) for word in tool.common_arguments(work, tool.trace_name(condition, case))] + flags \
                + ["--device", sup_study["run"]["device"], "-o", str(where / "out")]
            made = launch_sdk(places, work, {"schema": ct.REQUEST_SCHEMA, "name": f"{group}/{condition}/{case}",
                                             "argv": argv, "region": region, "matched": study["matched"]["detector"]},
                              where)
            if made.get("status") != 0 or made.get("observer_faults") or made.get("stage_named_by_the_results") is not True:
                raise ControlsToolError(f"the launch {group}/{condition}/{case} did not end as a run of the arm with the "
                                        f"stage: status {made.get('status')}, faults {made.get('observer_faults')}")
            found = ct.score_lines(made["intervals"], work.members(case), work.cadence, condition)
            lines += found
            seen = [note["matched"]["window"] for note in made["intervals"] if "matched" in note]
            window = window or (seen[0] if seen else None)
            parts[f"{condition}/{case}"] = {"intervals": len(found), "results": made.get("results"),
                                            "software": made.get("software")}
            say(f"  {group} {condition}/{case}: {len(found)} decided intervals read by the matched detector")
    worst = ct.by_hand_worst(lines)
    say(f"  {group}: the noise estimate of the pin against the average of the declared window formed by hand, at the "
        "cell of each score: " + ("none formed" if worst is None else f"at most {worst:.1e} of it")
        + f" (a record is refused above {ct.BY_HAND_TOLERANCE:g})")
    facts, _ = facts_of(places, work, study)
    record = dict(facts, schema=ct.MATCHED_SCHEMA, group=group, detector=study["matched"]["detector"], region=region,
                  window=window, lines=lines, parts=parts,
                  what="the largest ratio of a cell to its noise estimate in each region, before the network and behind "
                       "it, by one detector on both maps: no arm and no row of F15")
    return record


def validate(places, say=print):
    """The matched detector on the validation traces of the kept job of I-19, and every threshold. Returns the record."""
    root, study = places.root, load_study(places.root)
    if frozen(root) is not None:
        raise ControlsToolError("the controls are frozen: a threshold is formed on validation entries before the freeze")
    work, plan_, sup_study = places.validation(say)
    out = places.run_dir(plan_["sha256"])
    if (out / VALIDATION_FILE).is_file():
        say(f"  validate: done ({base.shown(out / VALIDATION_FILE, root)})")
        return cp.load_json(out / VALIDATION_FILE)
    out.mkdir(parents=True, exist_ok=True)
    with places.tool.Host(out.name, places.host_held, out / f"lock-{base.utc_now().replace(':', '')}.log"):
        record = matched_run(places, work, sup_study, study, out, ct.GROUPS[0], say)
    record["thresholds"] = ct.thresholds_of(record["lines"], study["matched"]["operating_point"])
    record["sha256"] = ct.sha256_of(record)
    ct.check_run(record, ct.GROUPS[0])
    write_once(out / VALIDATION_FILE, record)
    for region in ct.REGIONS:
        for condition in study["matched"]["conditions"]:
            mine = [line for line in record["lines"] if line["condition"] == condition]
            said = []
            for name in ct.MAPS:
                point = record["thresholds"][region][condition][name]
                found = ct.counts_at(mine, region, name, point["threshold"])
                said.append(f"{name} the network {found['detected']} of {found['target_present']} detected with "
                            f"{found['alerts']} of {found['target_absent']} alerts at {point['threshold']:.2f} dB"
                            if point["threshold"] is not None else f"{name} the network: no threshold")
            say(f"  validation, {region}, {condition}: " + "; ".join(said))
    say(f"  validate: {base.shown(out / VALIDATION_FILE, root)} ({record['sha256'][:16]}); nothing of a held-out entry "
        "was read")
    return record


def freeze(places, by, say=print, utc=None, commit=None):
    """Freeze the controls: write their record once. Returns the record."""
    root, study = places.root, load_study(places.root)
    if (root / ct.RECORD_FILE).exists():
        raise ControlsToolError(f"{ct.RECORD_FILE} already exists: the controls are frozen once")
    addendum = base.frozen_record(root)
    work, plan_, sup_study = places.validation(say)
    out = places.run_dir(plan_["sha256"])
    if (out / HELD_OUT_FILE).exists() or (out / ct.GROUPS[1]).exists():
        raise ControlsToolError(f"{base.shown(out, root)} holds a read of held-out traces: a freeze behind it is none")
    held = {}
    for name in (MOVER_FILE, VALIDATION_FILE):
        if not (out / name).is_file():
            raise ControlsToolError(f"{base.shown(out / name, root)} is not on this host: python scripts/ws_controls.py "
                                    f"{name.split('.')[0].replace('validation', 'validate')}, before the freeze")
        held[name] = cp.load_json(out / name)
        if held[name]["sha256"] != ct.sha256_of({key: value for key, value in held[name].items() if key != "sha256"}) \
                or held[name]["study_sha256"] != cp.file_sha256(root / ct.STUDY_FILE):
            raise ControlsToolError(f"{base.shown(out / name, root)} does not have the hash it names, or was formed "
                                    "under another study than the tree holds: run the command again in a new directory")
    moved, validation = held[MOVER_FILE], ct.check_run(held[VALIDATION_FILE], ct.GROUPS[0],
                                                       addendum["suppressor"]["checkpoint"]["sha256"])
    if moved["reading"]["verdict"] != ct.VERDICTS[0]:
        raise ControlsToolError("the control of a mover does not hold: " + "; ".join(moved["reading"]["differs"])
                                + ". The controls are not frozen behind it: send its record back")
    if moved["checkpoint_sha256"] != addendum["suppressor"]["checkpoint"]["sha256"]:
        raise ControlsToolError("the control of a mover read another checkpoint than the addendum froze")
    tools = {}
    for name in study["tools"]:
        if not (root / name).is_file():
            raise ControlsToolError(f"the tool {name} of the declared study is not in this tree")
        tools[name] = cp.file_sha256(root / name)
    protocol = ws.Records(root / base.RECORDS).protocol
    body = {
        "protocol_seal": base.seal_of_version_1(root), "addendum_seal": addendum["seal"]["sha256"],
        "study": {"path": ct.STUDY_FILE, "sha256": cp.file_sha256(root / ct.STUDY_FILE)},
        "suppressor": {"checkpoint_sha256": validation["checkpoint_sha256"], "plan_sha256": validation["plan_sha256"],
                       "points_sha256": addendum["suppressor"]["points"]["sha256"]},
        "mover": {"record": base.shown(out / MOVER_FILE, root), "sha256": moved["sha256"],
                  "verdict": moved["reading"]["verdict"], "evaluated_path_m": moved["reading"]["evaluated_path_m"]},
        "validation": {"record": base.shown(out / VALIDATION_FILE, root), "sha256": validation["sha256"],
                       "intervals": len(validation["lines"]), "window": validation["window"]},
        "detector": study["matched"]["detector"], "regions": list(ct.REGIONS), "primary": study["matched"]["primary"],
        "operating_point": study["matched"]["operating_point"], "thresholds": validation["thresholds"],
        "grading_group": study["matched"]["grading_group"],
        "decision": {"rule": study["matched"]["decision"], "resampling_of_the_protocol": dict(protocol["resampling"])},
        "run_directory": base.shown(out, root), "tools": tools, "not_said": list(study["not_said"])}
    record = ct.record_of(body, by or "", utc or base.utc_now(), commit if commit is not None else base.tree_commit(root))
    write_once(root / ct.RECORD_FILE, record)
    say(f"  frozen: {ct.RECORD_FILE} with the seal {record['seal']['sha256'][:16]}, behind the seal "
        f"{record['addendum_seal'][:16]} of the addendum and {record['protocol_seal'][:16]} of version 1, by "
        f"{record['frozen_by']}")
    say(f"  the control of a mover holds ({moved['sha256'][:16]}); {len(validation['lines'])} validation lines; "
        f"{len(ct.REGIONS) * len(sp.CONDITIONS) * len(ct.MAPS)} thresholds, each of a map under a condition in a region")
    return record


def run(places, say=print):
    """The matched detector on the held-out traces of the unit of the addendum, behind the freeze. Returns the record."""
    root, study = places.root, load_study(places.root)
    record = frozen(root)
    if record is None:
        raise ControlsToolError(f"the controls are not frozen: {ct.RECORD_FILE} is absent. A held-out trace is read "
                                "behind python scripts/ws_controls.py freeze, and by nothing before")
    addendum = base.frozen_record(root)
    if addendum["seal"]["sha256"] != record["addendum_seal"]:
        raise ControlsToolError("the controls were frozen behind another addendum than this tree holds")
    work, sup_study = places.held_out(say, addendum)
    if work.checkpoint()[0]["weights"]["sha256"] != record["suppressor"]["checkpoint_sha256"]:
        raise ControlsToolError("the checkpoint on this host is not the one that the controls froze")
    out = root / record["run_directory"] if not places.out else Path(places.out)
    if (out / HELD_OUT_FILE).is_file():
        say(f"  run: done ({base.shown(out / HELD_OUT_FILE, root)})")
        return cp.load_json(out / HELD_OUT_FILE)
    out.mkdir(parents=True, exist_ok=True)
    with places.tool.Host(out.name, places.host_held, out / f"lock-{base.utc_now().replace(':', '')}.log"):
        made = matched_run(places, work, sup_study, study, out, ct.GROUPS[1], say)
    made.update(controls_seal=record["seal"]["sha256"], addendum_seal=record["addendum_seal"],
                job=base.shown(work.directory, root))
    made["sha256"] = ct.sha256_of(made)
    ct.check_run(made, ct.GROUPS[1], record["suppressor"]["checkpoint_sha256"])
    write_once(out / HELD_OUT_FILE, made)
    say(f"  run: {base.shown(out / HELD_OUT_FILE, root)} ({made['sha256'][:16]}): {len(made['lines'])} decided held-out "
        "intervals, read once; nothing was thresholded here")
    return made


# ---------------------------------------------------------------- the reduction
def dump(value):
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def collected(places):
    """The frozen record with the three records that it and its run directory hold, each under its checker."""
    root = places.root
    record = frozen(root)
    if record is None:
        raise ControlsToolError(f"the controls are reduced behind their frozen record: {ct.RECORD_FILE} is absent")
    out = root / record["run_directory"] if not places.out else Path(places.out)
    found = {}
    for name in (MOVER_FILE, VALIDATION_FILE, HELD_OUT_FILE):
        if not (out / name).is_file():
            raise ControlsToolError(f"{base.shown(out / name, root)} is not on this host"
                                    + (": python scripts/ws_controls.py run" if name == HELD_OUT_FILE else ""))
        found[name] = cp.load_json(out / name)
    if found[MOVER_FILE]["sha256"] != record["mover"]["sha256"] \
            or found[VALIDATION_FILE]["sha256"] != record["validation"]["sha256"]:
        raise ControlsToolError("the record of the mover or of the validation traces is not the one that the freeze holds")
    ct.check_run(found[VALIDATION_FILE], ct.GROUPS[0], record["suppressor"]["checkpoint_sha256"])
    ct.check_run(found[HELD_OUT_FILE], ct.GROUPS[1], record["suppressor"]["checkpoint_sha256"])
    if found[HELD_OUT_FILE].get("controls_seal") != record["seal"]["sha256"]:
        raise ControlsToolError("the held-out record was not read behind this freeze")
    return record, found


def reduce(places, count=None):
    """metrics and findings of the controls, as two records. Nothing of a clock or a host is in them."""
    record, found = collected(places)
    sampling = dict(record["decision"]["resampling_of_the_protocol"])
    if count:
        sampling["count"] = int(count)
    thresholds, reading = record["thresholds"], found[MOVER_FILE]["reading"]
    matched = {group: ct.matched_block(found[name]["lines"], thresholds, sampling)
               for group, name in zip(ct.GROUPS, (VALIDATION_FILE, HELD_OUT_FILE))}
    metrics = {"schema": ct.METRICS_SCHEMA, "index": ct.INDEX, "selector": ct.SELECTOR, "label": ct.LABEL, "graded": False,
               "protocol_seal": record["protocol_seal"], "addendum_seal": record["addendum_seal"],
               "controls_seal": record["seal"]["sha256"], "resampling": sampling,
               "mover": {"verdict": reading["verdict"], "differs": reading["differs"],
                         "evaluated_path_m": reading["evaluated_path_m"],
                         "members": {name: {"path_m": [min(entry["path_m"]), max(entry["path_m"])] if entry["path_m"] else None,
                                            **{arm: {key: entry[arm][key] for key in ("intervals", "reported", "readings",
                                                                                      "every_interval")} for arm in ct.ARMS}}
                                     for name, entry in reading["members"].items()},
                         "record_sha256": record["mover"]["sha256"]},
               "detector": record["detector"], "window": record["validation"]["window"], "primary": record["primary"],
               "operating_point": record["operating_point"], "thresholds": thresholds, "matched": matched,
               "read": {"validation": record["validation"]["sha256"], "held_out": found[HELD_OUT_FILE]["sha256"]}}
    findings = {"schema": ct.FINDINGS_SCHEMA, "index": ct.INDEX, "selector": ct.SELECTOR, "label": ct.LABEL, "graded": False,
                "controls_seal": record["seal"]["sha256"], "metrics_sha256": ct.sha256_of(metrics),
                "group": ct.GROUPS[1], "decision": record["decision"],
                "mover": {"verdict": reading["verdict"], "holds": reading["holds"]},
                "comparisons": ct.findings_of(matched[ct.GROUPS[1]], record["primary"]),
                "not_said": record["not_said"],
                "states": "a comparison of the map before the network with the map behind it, by one detector that is "
                          "not the detector of the release. It is no row of F15 and no statement about the released "
                          "chain, and both signs are stated as they fall"}
    return metrics, findings


def share(found, top, bottom):
    return f"{found[top]} of {found[bottom]}"


def interval_text(found, places=3):
    if not found or found.get("difference") is None:
        return "-"
    interval = found.get("interval")
    return f"{found['difference']:+.{places}f}" + ("" if not interval else
                                                 f" [{interval[0]:+.{places}f}, {interval[1]:+.{places}f}]")


def notes_text(metrics, findings):
    """The notes as one page: tables of what the reduction formed, and no sentence of the paper."""
    def table(head, rows):
        return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(cell) for cell in row)
                                                                            + " |" for row in rows]

    mover_, band = metrics["mover"], metrics["mover"]["evaluated_path_m"]
    lines = ["# Notes: the two controls of the learned suppressor", "",
             f"Formed by `scripts/ws_controls.py reduce` behind the frozen record `{ct.RECORD_FILE}` with the seal "
             f"`{metrics['controls_seal'][:16]}`, which stands behind the seal `{metrics['addendum_seal'][:16]}` of the "
             f"addendum and `{metrics['protocol_seal'][:16]}` of protocol W version 1. Every record carries the label "
             f"`{ct.LABEL}` and grades nothing. Neither control is an arm or a row of F15.", "",
             "## The control of a mover: the released checkpoint on a synthetic target", "",
             f"Verdict: **{mover_['verdict']}**. With the stage on the detector of the pin evaluates "
             + ("no cell" if band is None else f"path lengths of {band[0]:.1f} to {band[1]:.1f} m") + ".", ""]
    rows = []
    for name in ct.MEMBERS:
        entry = mover_["members"][name]
        rows.append([name, "-" if not entry["path_m"] else f"{entry['path_m'][0]:.1f} to {entry['path_m'][1]:.1f} m"]
                    + [f"{entry[arm]['reported']} of {entry[arm]['intervals']}" + ("" if not entry[arm]["readings"] else
                       " (" + ", ".join(f"{count} {key}" for key, count in sorted(entry[arm]["readings"].items())) + ")")
                       for arm in ct.ARMS])
    lines += table(["Member", "Strongest cell behind the network", f"Reported, {ct.ARMS[0]}", f"Reported, {ct.ARMS[1]}"], rows)
    lines += [""] + [f"**Differs:** {text}" for text in mover_["differs"]]
    window = metrics["window"]
    lines += ["", "## The matched detector: one detector on the map before the network and on the map behind it", "",
              f"The CFAR of the shipped detection file with no window along range: guard {window['guard_bins']} and "
              f"training {window['training_bins']} bins along Doppler and range, {window['training_cells']} training "
              f"cells, every cell of the cropped map evaluated. A threshold is the score of the validation negative that "
              f"the rule of {metrics['operating_point']['alerts']} in {metrics['operating_point']['of']} names; nothing "
              f"was thresholded on a held-out entry. The primary region is `{metrics['primary']}`.", ""]
    for group in ct.GROUPS:
        rows = []
        for region in ct.REGIONS:
            for condition, block in sorted(metrics["matched"][group][region].items()):
                counts = block["counts"]
                rows.append([region, condition] + [f"{block['thresholds'][name]:.2f}" for name in ct.MAPS]
                            + [share(counts[name], "detected", "target_present") + ", "
                               + share(counts[name], "alerts", "target_absent") + " alerts" for name in ct.MAPS]
                            + [interval_text(block["detected_share_behind_minus_before"]),
                               block["detected_share_behind_minus_before"]["decision"],
                               interval_text(block["alert_share_behind_minus_before"]),
                               block["alert_share_behind_minus_before"]["decision"]])
        lines += [f"### {group}" + (" (the thresholds were formed here: the alerts are theirs by construction)"
                                    if group == ct.GROUPS[0] else " (behind the freeze)"), ""]
        lines += table(["Region", "Condition", "Threshold before, dB", "Threshold behind, dB", "Before the network",
                        "Behind the network", "Detected share, behind minus before", "Claimed",
                        "Alert share, behind minus before", "Claimed"], rows)
        rows = []
        for region in ct.REGIONS:
            for condition, block in sorted(metrics["matched"][group][region].items()):
                area = block["area_under_curve"]
                rows.append([region, condition]
                            + ["-" if area[key]["area_under_curve"] is None else f"{area[key]['area_under_curve']:.3f}"
                               + ("" if not area[key]["interval"] else
                                  f" [{area[key]['interval'][0]:.3f}, {area[key]['interval'][1]:.3f}]")
                               for key in ("before_the_network", "behind_the_network")]
                            + [interval_text(area["behind_minus_before"]), area["decision"]])
        lines += ["", "The area under the curve of the ratio, with no threshold:", ""]
        lines += table(["Region", "Condition", "Before the network", "Behind the network", "Behind minus before",
                        "Claimed"], rows) + [""]
    lines += ["## What this does not say", ""] + [f"- {text}" for text in findings["not_said"]] + [""]
    return "\n".join(lines)


def write_reduction(places, say=print, count=None):
    metrics, findings = reduce(places, count)
    out = places.root / ct.REDUCTION_DIR
    out.mkdir(parents=True, exist_ok=True)
    texts = {METRICS_FILE: dump(metrics), FINDINGS_FILE: dump(findings), NOTES_FILE: notes_text(metrics, findings)}
    for name, text in texts.items():
        (out / name).write_bytes(text.encode("ascii"))
    say(f"ws_controls: wrote {ct.REDUCTION_DIR}/{METRICS_FILE}, {FINDINGS_FILE} and {NOTES_FILE}: the control of a "
        f"mover {metrics['mover']['verdict']}; " + "; ".join(
            f"{item['region']} {item['condition']} {item['quantity']} {interval_text(item)} ({item['decision']})"
            for item in findings["comparisons"] if item["primary"]))
    return metrics, findings


# ---------------------------------------------------------------- the plan and the command line
def plan(root=ROOT, say=print):
    """What the step would read and write, resolved. Nothing of a host is launched and nothing is written."""
    root, study = Path(root), load_study(root)
    seal = base.seal_of_version_1(root)
    missing = [name for name in study["tools"] if not (root / name).is_file()]
    if missing:
        raise ControlsToolError(f"the tool {missing[0]} of the declared study is not in this tree")
    say(f"  seal: the protocol of this tree has the seal of version 1, {seal[:16]}")
    say(f"  study: {ct.STUDY_FILE} passes its checker: {len(study['mover']['members'])} members of the control of a "
        f"mover, the matched detector in the regions {' and '.join(ct.REGIONS)} with {study['matched']['primary']} as "
        f"the primary, {len(study['tools'])} tools held by hash at the freeze")
    addendum = (root / base.RECORD_FILE).is_file()
    say(f"  the addendum of {ad.INDEX}: " + ("frozen in this tree" if addendum else
                                               f"{base.RECORD_FILE} is absent: the controls are frozen behind it"))
    record = (root / ct.RECORD_FILE).is_file()
    say(f"  the record of the controls: {ct.RECORD_FILE} is " + ("in this tree" if record else
                                                                  "absent: mover and validate come first"))
    say("ws_controls: the plan resolves; nothing was launched or written")
    return {"members": len(study["mover"]["members"]), "regions": len(ct.REGIONS), "addendum": addendum, "frozen": record}


def main(argv=None, root=ROOT, say=print, places=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    for name in ("mover", "validate", "run"):
        one = commands.add_parser(name)
        one.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5")
        one.add_argument("--out", help="the run directory, where it is not the one that the plan names")
    one = commands.add_parser("freeze")
    one.add_argument("--by", required=True, help="who freezes the controls")
    one = commands.add_parser("reduce")
    one.add_argument("--count", type=int, help="the count of resamples, where it is not that of the protocol: a rehearsal")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            plan(root, say)
            return 0
        made = places or Places(root, out=getattr(args, "out", None), host_held=bool(getattr(args, "host_held", False)))
        if args.command == "mover":
            return 0 if mover(made, say)["reading"]["verdict"] == ct.VERDICTS[0] else 1
        if args.command == "validate":
            validate(made, say)
        elif args.command == "freeze":
            freeze(made, args.by, say)
        elif args.command == "run":
            run(made, say)
        else:
            write_reduction(made, say, args.count)
        return 0
    except (ControlsToolError,) + ERRORS as error:
        print(f"ws_controls: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
