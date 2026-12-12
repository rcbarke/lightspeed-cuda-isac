"""The scheduled gNB of record at both cells (workshop step I-11, selector split_profiles).

A lean pass of Sprint 5.4: the monolithic profile at the second cell. The gNB is the one that
Sprint 5.1 built and step I-04 accepted, du_gnb behind the dummy radio unit of the pin and fed at
the upper-PHY grid. Its lower PHY does not execute. This module is what the step adds beside the
accepted readers, which it calls and does not change:

  the profile at its cell   a profile is checked against the registered cell it names and against
                            the accepted profile: the same binary, split, adapter, seam, build
                            options and timing label. The rule of Sprint 5.1 for the region of a
                            launch is applied as it is (du_grants.check_profile)
  the grant set at its cell a declared set is generated at one cell and launched at no other: a
                            profile that is offered the set of another cell is refused with the
                            names of both
  the sensor of a cell      the deployed chain of step I-06 at a cell, found in the kept job and
                            compared with the hashes that the protocol draft holds
  the windows of a phase    which windows of consecutive uplink slots are complete on the ring of
                            the DU when a window ends at another slot of a burst than the last
  the overlap on the gNB    the interval of a decode on the DU, from its dispatch to its result,
                            for the overlap measurement of step I-05
  the label                 every line of a sensor beside the gNB is load_only and is refused by a
                            detection count: the DU replays stimulus classes and no episode
  real time                 whether a launch kept real time, from its account and from what the
                            pin logged
  the census                the occasions per second that the scheduler of the pin issues for each
                            of the eight sources, from the slot decisions that it logs
  the records               split_matrix.json and scheduled_sources.json

Standard library only. ASCII only.
"""

import json
from pathlib import Path
import re

from ocudu_cuda_isac.episodes import du_grants as dg
from ocudu_cuda_isac.episodes import du_sensing as ds
from ocudu_cuda_isac.episodes import gpu_sharing as gs

INDEX, SELECTOR = "I-11", "split_profiles"
FAMILIES = ("F6", "F7", "F8")
MATRIX_SCHEMA = "split-matrix/v1"
SOURCES_SCHEMA = "scheduled-sources/v1"
MATRIX_FILE = "split_matrix.json"
SOURCES_FILE = "scheduled_sources.json"
SENSING_FILE = "du_sensing.json"
SHARING_FILE = gs.MATRIX_FILE
CELL_SCHEMA = "cell-profile/v1"
RECEIVER = "du_gnb"
SPLIT = "monolithic"
TIMING_LABEL = "wall_clock_du_pacing"
LABEL = ds.LABEL_LOAD_ONLY
STATUSES = ("executed", "blocked")
# What a profile of another cell keeps of the accepted profile.
SAME_AS_ACCEPTED = ("split", "binary", "ingress", "build_options", "timing_label")
# The sources of the axis sensing_source, in the order of the registry.
SOURCES = ("pusch_dmrs", "pucch_dmrs", "pdsch_dmrs", "pdcch_dmrs", "srs", "csi_rs", "prs", "ssb")
SENSOR_SOURCES = ("s36", "matrix_job")
MATRIX_INDEX = "I-06"
SFN_PERIOD = 1024
HOST_OF_RECORD = ("the gNB of Sprint 5.1 as it is accepted, behind the dummy radio unit of the pin and fed at the "
                  "upper-PHY grid: its lower PHY does not execute")


class SplitProfilesError(ValueError):
    """A profile, a grant set, a sensor or a record of the gNB of record is refused. The message says why."""


def _load(path, what):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise SplitProfilesError(f"cannot read {what} {path}: {error}") from None


# ---------------------------------------------------------------- the profile at its cell
def uplink_slots_of(cell, slots_per_frame):
    """The uplink slots of a frame, from the TDD pattern of a registered cell."""
    pattern, slots = cell["tdd"]["pattern"], cell["tdd"]["ul_slots"]
    period = len(pattern)
    if not period or slots_per_frame % period:
        raise SplitProfilesError(f"the TDD pattern of the cell {cell.get('cell')} holds {period} slots, which do not "
                                 f"divide a frame of {slots_per_frame}")
    return sorted(start + slot for start in range(0, slots_per_frame, period) for slot in slots)


def check_at_cell(profile, cell, accepted=None):
    """A launch profile against the registered cell it names, and against the accepted profile.

    cell is a cell-profile/v1 record. A profile that is offered another cell than the one it
    names is refused with both names. The rule that Sprint 5.1 holds for the region of a launch
    is applied first and as it is: a region under which the scheduler of the pin would issue no
    member is refused here, before a launch. Returns the facts both records agree on.
    """
    try:
        dg.check_profile(profile)
    except dg.DuGrantsError as error:
        name = profile.get("profile_id") if isinstance(profile, dict) else None
        raise SplitProfilesError(f"the profile {name!r} is refused by the rule of Sprint 5.1: {error}") from None
    name = profile["profile_id"]
    if not isinstance(cell, dict) or cell.get("schema") != CELL_SCHEMA:
        raise SplitProfilesError(f"the profile {name} is checked against a {CELL_SCHEMA} record")
    if cell["cell"] != profile["cell"]:
        raise SplitProfilesError(f"the profile {name} is of the cell {profile['cell']}, and it is offered the cell "
                                 f"{cell['cell']}: a profile is launched at the cell it names")
    carrier, registered = profile["carrier"], cell["carrier"]
    pairs = (("carrier.scs_khz", carrier["scs_khz"], registered["scs_khz"]),
             ("carrier.grid_size_rb", carrier["grid_size_rb"], registered["grid_size_rb"]),
             ("carrier.bandwidth_mhz", carrier["bandwidth_mhz"], registered["channel_bandwidth_mhz"]),
             ("carrier.rx_ports", carrier["rx_ports"], cell["antennas"]["rx_ports"]),
             ("carrier.uplink_slots", carrier["uplink_slots"], uplink_slots_of(cell, carrier["slots_per_frame"])))
    for key, mine, theirs in pairs:
        if mine != theirs:
            raise SplitProfilesError(f"the profile {name} states {key} as {mine}, and the cell {cell['cell']} as "
                                     f"{theirs}")
    told = profile["configuration"]["cell_cfg"]
    for key, wanted in (("channel_bandwidth_MHz", carrier["bandwidth_mhz"]), ("common_scs", carrier["scs_khz"]),
                        ("nof_antennas_ul", carrier["rx_ports"])):
        if told.get(key) != wanted:
            raise SplitProfilesError(f"the gNB configuration of the profile {name} names {key} as {told.get(key)!r}, "
                                     f"and its carrier asks for {wanted}")
    if profile["split"] != SPLIT or profile["timing_label"] != TIMING_LABEL:
        raise SplitProfilesError(f"the gNB of record is the split {SPLIT} with the timing label {TIMING_LABEL}, and the "
                                 f"profile {name} names {profile['split']} and {profile['timing_label']}")
    if accepted is not None:
        for key in SAME_AS_ACCEPTED:
            if profile[key] != accepted[key]:
                raise SplitProfilesError(f"the profile {name} names another {key} than the accepted profile "
                                         f"{accepted['profile_id']}: the gNB of record is that gNB at another cell, "
                                         f"and {key} is {accepted[key]!r} there")
    for allocation in profile["grant_set"]["allocations"]:
        if allocation["prb_start"] + allocation["prb_count"] > carrier["grid_size_rb"]:
            raise SplitProfilesError(f"the allocation {allocation['name']} of the profile {name} ends behind the "
                                     f"{carrier['grid_size_rb']} blocks of the cell {cell['cell']}")
    return {"profile": name, "cell": cell["cell"], "grid_size_rb": carrier["grid_size_rb"],
            "bandwidth_mhz": carrier["bandwidth_mhz"], "uplink_slots": list(carrier["uplink_slots"]),
            "allocations": {item["name"]: [item["prb_start"], item["prb_start"] + item["prb_count"] - 1]
                            for item in profile["grant_set"]["allocations"]}}


def check_base_grant(profile, cell, base):
    """The base grant of a profile is a grant of the registered cell: its carrier and its DM-RS layout."""
    name = profile["profile_id"]
    carrier, registered = base.get("carrier") or {}, cell["carrier"]
    for key in ("scs_khz", "cyclic_prefix", "grid_size_rb", "carrier_hz", "n_cell_id"):
        if carrier.get(key) != registered[key]:
            raise SplitProfilesError(f"the base grant of the profile {name} states {key} as {carrier.get(key)!r}, and "
                                     f"the cell {cell['cell']} as {registered[key]!r}: the declared set of a cell is "
                                     "generated from a grant of that cell")
    dmrs, wanted = base.get("dmrs") or {}, cell["pusch"]["dmrs"]
    differing = sorted(key for key in wanted if dmrs.get(key) != wanted[key])
    if differing:
        raise SplitProfilesError(f"the base grant of the profile {name} has another DM-RS layout than the cell "
                                 f"{cell['cell']} in {', '.join(differing)}")
    if (base.get("bwp") or {}).get("size_rb") != registered["grid_size_rb"]:
        raise SplitProfilesError(f"the base grant of the profile {name} names a bandwidth part of "
                                 f"{(base.get('bwp') or {}).get('size_rb')!r} blocks, and the cell {cell['cell']} holds "
                                 f"{registered['grid_size_rb']}")
    return base


# ---------------------------------------------------------------- the grant set at its cell
def set_record(profile, members):
    """What a generated grant set says of itself: its profile, its cell and the shape of every member."""
    return {"profile": profile["profile_id"], "cell": profile["cell"],
            "members": [{"member_id": member.member_id, "slot": member.grant.slot, "prb_start": member.grant.prb_start,
                         "prb_count": member.grant.prb_count} for member in members]}


def check_grant_set(profile, record):
    """A profile and the generated grant set that it is launched on. Returns the count of members.

    record is what a generated set says of itself: grant_set.json of the driver of Sprint 5.1,
    or set_record(). A set of another cell is refused with both names, before a launch: the
    grids of a set are of the carrier of its cell, and a gNB at another cell would be fed them
    without a word. A set of the same cell must be the declared set of the profile, member for
    member.
    """
    name = profile["profile_id"]
    if not isinstance(record, dict) or not isinstance(record.get("members"), list) or "cell" not in record:
        raise SplitProfilesError("a generated grant set names its profile, its cell and its members")
    if record["cell"] != profile["cell"]:
        raise SplitProfilesError(f"the profile {name} is of the cell {profile['cell']}, and it is offered the grant set "
                                 f"of the cell {record['cell']}, generated from the profile {record.get('profile')}: a "
                                 "declared set is generated at its cell and launched at no other")
    declared = {(f"{allocation['name']}-s{slot:02d}", slot, allocation["prb_start"], allocation["prb_count"])
                for slot in profile["grant_set"]["slots"] for allocation in profile["grant_set"]["allocations"]}
    try:
        offered = {(item["member_id"], item["slot"], item["prb_start"], item["prb_count"]) for item in record["members"]}
    except (KeyError, TypeError):
        raise SplitProfilesError("a member of a generated grant set names its slot and its blocks") from None
    if offered != declared or len(record["members"]) != len(declared):
        odd = sorted(offered ^ declared)
        raise SplitProfilesError(f"the grant set that the profile {name} is offered is not its declared set: "
                                 f"{len(record['members'])} members for {len(declared)} declared, first difference "
                                 f"{odd[0] if odd else 'a member twice'}")
    return len(declared)


# ---------------------------------------------------------------- the sensor of a cell
def matrix_sensor(job, cell, engines):
    """The deployed chain of step I-06 at a cell: its artifact and its engine, from the kept job.

    job is the directory of the kept job of I-06, and engines the list of engines that the
    protocol draft holds for this host. The record of the export stage names the artifact and the
    engine; both hashes must be the ones of the draft, and the engine must name the artifact it
    was built from. Nothing is built here.
    """
    where = Path(job) / cell
    record = _load(where / "runtime_parity.json", f"the export record of {MATRIX_INDEX} at {cell} in")
    try:
        artifact, engine = record["artifact"], record["engine"]
        artifact_dir = where / artifact["directory"] / "artifact"
        engine_dir = where / engine["directory"]
        artifact_sha256, engine_sha256 = artifact["sha256"], engine["sha256"]
    except (KeyError, TypeError) as error:
        raise SplitProfilesError(f"the export record of {MATRIX_INDEX} at {cell} lacks {error!r}") from None
    built = _load(engine_dir / "engine.json", "the engine record")
    if built.get("sha256") != engine_sha256 or built.get("artifact_sha256") != artifact_sha256:
        raise SplitProfilesError(f"the engine in {engine_dir} is {str(built.get('sha256'))[:16]} of the artifact "
                                 f"{str(built.get('artifact_sha256'))[:16]}, and the export record of {MATRIX_INDEX} names "
                                 f"{engine_sha256[:16]} of {artifact_sha256[:16]}")
    if not artifact_dir.is_dir():
        raise SplitProfilesError(f"the kept job holds no artifact at {artifact_dir}")
    listed = [item for item in engines or [] if item.get("cell_profile") == cell and item.get("built_in") == MATRIX_INDEX]
    if len(listed) != 1:
        raise SplitProfilesError(f"the protocol draft holds {len(listed)} engines of {MATRIX_INDEX} at the cell {cell} "
                                 "for this host, and the sensor of a cell is exactly one")
    if listed[0]["sha256"] != engine_sha256 or listed[0]["artifact_sha256"] != artifact_sha256:
        raise SplitProfilesError(f"the kept job at {cell} holds the engine {engine_sha256[:16]} of the artifact "
                                 f"{artifact_sha256[:16]}, and the protocol draft names {listed[0]['sha256'][:16]} of "
                                 f"{listed[0]['artifact_sha256'][:16]}: the sensor beside the gNB is the deployed chain "
                                 "that the draft holds")
    return {"of": "matrix_job", "job": Path(job), "artifact_id": listed[0]["artifact"], "engine_dir": engine_dir,
            "engine_sha256": engine_sha256, "artifact_dir": artifact_dir, "artifact_sha256": artifact_sha256}


# ---------------------------------------------------------------- the windows of a phase
def phase_windows(grants, radio, lines, period_slots, window_slots, ends_at):
    """The windows of a launch for a sensor whose windows end at slot ends_at of a burst.

    A window is as many consecutive uplink slots as a burst holds, and it ends at the slot of
    index ends_at of a burst: at the last one in the demonstration, where this is the census of
    du_sensing.windows, and at an earlier one under the factor window_phase, where it reaches
    back into the burst before. A window is complete when each of its slots has a published
    record, all in one epoch of the ring. Every other window is ineligible and counted under the
    reason of its first slot that is not published. Returns the counts and the last slot of every
    complete window.
    """
    need = len(window_slots)
    if type(period_slots) is not int or period_slots < 1 or not need \
            or any(type(slot) is not int or not 0 <= slot < period_slots for slot in window_slots) \
            or list(window_slots) != sorted(set(window_slots)):
        raise SplitProfilesError("a window names rising slots of its period")
    if type(ends_at) is not int or not 0 <= ends_at < need:
        raise SplitProfilesError(f"a window of {need} slots ends at one of the slots 0 to {need - 1} of a burst")
    observed = {line["key"]: line for line in lines}
    by_slot = {}
    for line, result in zip(grants, radio):
        by_slot.setdefault(line["absolute_slot"], []).append((line, result))
    admitted = [line["absolute_slot"] // period_slots for line in grants
                if line["admission"] == "admitted" and line["absolute_slot"] % period_slots in window_slots]
    found = {"period_slots": period_slots, "window_slots": list(window_slots), "ends_at": ends_at, "windows": 0,
             "complete": 0, "ineligible": {name: 0 for name in ds.WINDOW_REASONS}, "complete_triggers": []}
    if not admitted:
        return found
    for period in range(min(admitted), max(admitted) + 1):
        last = period * need + ends_at    # the ordinal of the uplink slot at which the window of this period ends
        slots = [(ordinal // need) * period_slots + window_slots[ordinal % need]
                 for ordinal in range(last - need + 1, last + 1)]
        if slots[0] < 0:
            continue
        found["windows"] += 1
        reason, epochs = None, set()
        for absolute in slots:
            why = None
            issued = by_slot.get(absolute, [])
            members = [line for line, _ in issued if line["admission"] == "admitted"]
            if not issued:
                why = "no_grant"
            elif not members:
                why = "late" if issued[0][0]["admission"] == "late" else "outside_set"
            else:
                record = observed.get(members[0]["key"])
                if record is None:
                    why = "not_dispatched"
                elif record["outcome"] != "published":
                    why = "not_captured"
                else:
                    epochs.add(record["ring_epoch"])
            if why is not None and reason is None:
                reason = why
        if reason is None and len(epochs) != 1:
            reason = "other_epoch"
        if reason is None:
            found["complete"] += 1
            found["complete_triggers"].append(slots[-1])
        else:
            found["ineligible"][reason] += 1
    return found


def sensor_windows(lines, complete_triggers):
    """The windows that a sensor submitted against the complete windows of its launch.

    lines are the submissions of sense_overlap. A window is named by the slot of its last record,
    as the record names it. A complete window that the sensor did not submit was overtaken or cut
    and is counted; a submitted window that is none of the complete ones is a fault.
    """
    seen = {}
    for line in lines:
        if line.get("repeat") == 0:
            slot = line["contributing"][-1]["absolute_slot"]
            seen[slot] = seen.get(slot, 0) + 1
    wanted = set(complete_triggers)
    return {"complete_windows": len(wanted), "submitted": len(seen), "of_complete": len(wanted & set(seen)),
            "not_submitted": len(wanted - set(seen)), "extra": sorted(set(seen) - wanted)[:8],
            "twice": sorted(slot for slot, count in seen.items() if count > 1)[:8]}


# ---------------------------------------------------------------- the overlap on the gNB
OVERLAP_RULE = ("a submission overlaps where its interval on the device, from its submission to the completion of its "
                "engine, intersects the interval of a decode of the gNB, from the dispatch of the grid of its slot to "
                "its result, on the host's monotonic clock. A decode that the receiver did not run on its accelerated "
                "path is no decode on the device and is left out")


def decode_intervals(radio):
    """The interval of every decode of a launch on the device: from the dispatch of its slot to its result.

    The result of a PUSCH with UCI is produced without the accelerated path of the receiver, by
    the receiver's own flag, and is left out. A grant outside the declared set that was decoded
    on the accelerated path is on the device and stays in.
    """
    return [(result["t_dispatch_ns"], result["t_complete_ns"]) for result in radio
            if result.get("completed") and result.get("resident") and result.get("t_dispatch_ns")
            and result["t_complete_ns"] >= result["t_dispatch_ns"]]


def measure_overlap(radio, submissions):
    """The overlap of the submissions of a sensor with the decodes of the gNB, by the measurement of step I-05."""
    made = gs.measure_overlap(decode_intervals(radio), gs.submission_intervals(submissions))
    made["rule"] = OVERLAP_RULE
    return made


# ---------------------------------------------------------------- one concurrent launch of a sharing cell
def beside(grants, radio, observer_lines, sensor, window, setting, min_window_share):
    """What the concurrent launch of a sharing cell shows on the gNB: its windows, its sensor, its overlap, its label.

    sensor is the verified output of sense_overlap (gpu_sharing.OverlapRun), window the period and
    the slots that the sensor reads, and setting the overlap setting of the cell. Returns the
    census of the windows of that phase, the windows that the sensor submitted against it, the
    measured overlap, the times of the sensor and the problems of the launch: an empty list where
    the launch is a run of its cell. Every line is relabeled load_only first.
    """
    problems = []
    ends_at = gs.PHASES.index(setting["window_phase"])
    found = phase_windows(grants, radio, observer_lines, window["period_slots"], window["slots"], ends_at)
    triggers = found.pop("complete_triggers")
    lines = relabel(sensor.lines)
    seen = sensor_windows(lines, triggers)
    if (sensor.phase, sensor.load) != (setting["window_phase"], setting["sensor_load"]):
        problems.append(f"the sensor ran the phase {sensor.phase} with the load {sensor.load}")
    if (sensor.window["period_slots"], list(sensor.window["slots"])) != (window["period_slots"], list(window["slots"])):
        problems.append(f"the artifact of the sensor reads the slots {sensor.window['slots']} of a period of "
                        f"{sensor.window['period_slots']}, and the step counts the slots {window['slots']} of "
                        f"{window['period_slots']}")
    runtime = sensor.report["runtime"]
    if not (runtime["timing_valid"] and runtime["engine_backend"] == "tensorrt"):
        problems.append(f"the sensor ran on {runtime['device']} with the {runtime['engine_backend']} backend, which "
                        "times nothing")
    if seen["extra"] or seen["twice"]:
        problems.append(f"the sensor submitted windows that are none of the complete ones, or one twice: slots "
                        f"{(seen['extra'] + seen['twice'])[:4]}")
    if not found["complete"] or seen["of_complete"] < min_window_share * found["complete"]:
        problems.append(f"{seen['of_complete']} of {found['complete']} complete windows were submitted")
    if (sensor.report.get("plan_counts") or {}).get("device_calls_in_an_open_window", 0) != 0:
        problems.append("the plan made a device call while a window was open")
    overlap = measure_overlap(radio, lines)
    if not (overlap["submissions"] and overlap["decodes"]):
        problems.append(f"{overlap['submissions']} submissions and {overlap['decodes']} decodes carry their marks: there "
                        "is no overlap to measure")
    try:
        detection_count(lines)
        refused = not lines
    except SplitProfilesError:
        refused = True
    if not refused:
        problems.append(f"a detection count took a line of a sensor beside the gNB, which carries the label {LABEL}")
    told = {}
    for line in lines:
        told[str(line["label_of_the_tool"])] = told.get(str(line["label_of_the_tool"]), 0) + 1
    return {"windows": found, "sensor_windows": seen, "overlap": overlap, "contention_cell": overlap["contention_cell"],
            "labels": {LABEL: len(lines), "of_the_tool": told, "refused_by_a_detection_count": refused},
            "times": gs.sensor_times(lines), "counts": dict(sensor.counts), "problems": problems}


# ---------------------------------------------------------------- the label
def relabel(lines):
    """Every line of a sensor beside the gNB with the label load_only, and the label of its tool kept beside it.

    sense_overlap calls the first submission of a window in the phase of the demonstration the
    decision of that window. Beside the scheduled gNB no line is one: the DU replays the stimulus
    classes of Sprint 5.1 and no episode.
    """
    return [dict(line, label=LABEL, label_of_the_tool=line.get("label")) for line in lines]


def detection_count(lines):
    """A detection count of the lines of a sensor beside the gNB: it refuses every one of them."""
    for line in lines:
        if line.get("label") != LABEL:
            raise SplitProfilesError(f"a line of a sensor beside the scheduled gNB carries the label "
                                     f"{line.get('label')!r}: every such line is {LABEL}, and none is in a count")
    try:
        gs.detection_count(lines)
        ds.detection_count(lines)
    except (gs.SharingError, ds.DuSensingError) as error:
        raise SplitProfilesError(f"a decision with the label {LABEL} reached a detection count and is refused: "
                                 f"{error}") from None
    if lines:
        raise SplitProfilesError(f"a detection count took lines with the label {LABEL}")
    return 0


# ---------------------------------------------------------------- a sharing cell beside the gNB
def sharing_state(records):
    """Whether the launches of one sharing cell are a run: (status, reason).

    records are the sharing-launch/v1 records of the arms of a cell, in the order of their
    launch. A setting that was refused before a process existed, or that did not read back on the
    sensor's client, makes the cell a blocked cell with what the control interface answered, and
    none of its launches a run.
    """
    for record in records:
        if record is None or record.get("status") is None:
            return "blocked", "a launch of the cell left no record"
        if record["status"] != "launched":
            reason = (record.get("readback") or {}).get("reason") or "the setting did not read back"
            return "blocked", f"{record.get('entry')} {record.get('arm')}: {record['status']}: {reason}"
    return ("executed", None) if records else ("blocked", "the cell has no launch")


# ---------------------------------------------------------------- real time
LOG_LINE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+ \[([A-Za-z0-9_-]+)\s*\] \[([DIWE])\] (.*)$")
SLOT_CONTEXT = re.compile(r"^\[\s*\d+\.\d+\] ")


def log_levels(log_text, keep=3):
    """The warnings and the errors of the log of the application, counted, with the first distinct ones."""
    counts, first = {"W": 0, "E": 0}, []
    for row in (log_text or "").splitlines():
        match = LOG_LINE.match(row)
        if not match or match.group(2) not in counts:
            continue
        counts[match.group(2)] += 1
        said = f"{match.group(1)} {match.group(2)}: " + re.sub(r"\d+", "N", SLOT_CONTEXT.sub("", match.group(3)))[:160]
        if said not in first and len(first) < keep:
            first.append(said)
    return {"warnings": counts["W"], "errors": counts["E"], "first": first}


def real_time(account, log_text):
    """Whether a launch of the gNB kept real time: no grant came too late and none is without a result.

    Beside the two counts of the account stands what the pin said in its own log, at the level of
    the profile: a warning or an error is counted and decides nothing.
    """
    late = account["admissions"].get("late", 0)
    missing = account["outcomes"].get("missing", 0)
    return {"late": late, "missing": missing, "kept": late == 0 and missing == 0, "log": log_levels(log_text),
            "rule": "a launch kept real time where no offered grant came after the grid of its slot was handed over and "
                    "no dispatched grant is without a result"}


# ---------------------------------------------------------------- the census
SLOT_WORDS = "Slot decisions pci="
SLOT_LINE = re.compile(r"^\S+ \[SCHED\s*\] \[D\] \[\s*(\d+)\.(\d+)\] (?:\S.*? )?Slot decisions pci=\d+ t=(\d+)us "
                       r"\((\d+) PDSCHs?, (\d+) PUSCHs?, (\d+) PUCCHs?")
ENTRY_LINE = re.compile(r"^- ([A-Za-z0-9?-]+(?: [A-Z]+)?):\s?(.*)$")
DROPPED_LINE = "Scheduler result log entry exceeded segment size and was dropped"
PUCCH_FORMAT = re.compile(r"\bformat=(\d)")
CSI_TYPE = re.compile(r"^type=(\w+)")
# The entries of the slot decisions of the pin (lib/scheduler/logging/scheduler_result_logger.cpp), by source.
# PUCCH format 0 is a sequence without a DM-RS, and a zero-power CSI-RS is no transmitted signal: both are
# counted apart and are no occasion of their source.
ENTRY_SOURCES = {"UE PUSCH": "pusch_dmrs", "PUCCH": "pucch_dmrs", "UE PDSCH": "pdsch_dmrs", "SIB1 PDSCH": "pdsch_dmrs",
                 "SI PDSCH": "pdsch_dmrs", "RAR PDSCH": "pdsch_dmrs", "MsgB PDSCH": "pdsch_dmrs", "PCCH": "pdsch_dmrs",
                 "DL PDCCH": "pdcch_dmrs", "UL PDCCH": "pdcch_dmrs", "SRS": "srs", "CSI-RS": "csi_rs", "SSB": "ssb"}
NOT_LOGGED = {"prs": "the scheduler of the pin places no PRS: its result holds no such allocation and its log no such "
                     "entry"}
CENSUS_OPTIONS = {"mac_level": "debug", "broadcast_enabled": True}


def census_profile(profile):
    """A profile whose gNB logs the decisions of its scheduler slot by slot, with the broadcast entries."""
    made = json.loads(json.dumps(profile))
    made["configuration"].setdefault("log", {}).update(CENSUS_OPTIONS)
    return made


def census(log_text, scs_khz, slots_per_frame):
    """Count what the scheduler of the pin issued, from the slot decisions of its log.

    At the MAC log level debug with the broadcast entries enabled, the scheduler of the pin logs
    one line per slot in which it decided something, and one line behind it for every allocation
    of that slot. The census is taken over the slots from the first to the last PUSCH of a UE,
    which leaves out the start of the cell and its end; where the log holds no PUSCH it is taken
    over the whole log. Returns, per source, the occasions, on which slots of a frame they fell
    and one entry as it was logged, with the window in slots and in seconds. A source without an
    entry is not placed. Nothing is assumed of a source that the log cannot show.
    """
    if scs_khz not in (15, 30, 60, 120) or type(slots_per_frame) is not int or slots_per_frame < 1:
        raise SplitProfilesError("the census needs the subcarrier spacing and the slots of a frame of its cell")
    entries, slots, turns, before, current, dropped, unread = [], [], 0, None, None, 0, 0
    for row in (log_text or "").splitlines():
        match = SLOT_LINE.match(row)
        if match is None and SLOT_WORDS in row:
            unread += 1    # a line of slot decisions in another form than the one this reader was written to
            current = None
            continue
        if match:
            count = int(match.group(1)) * slots_per_frame + int(match.group(2))
            if before is not None and count < before:
                turns += 1
            before = count
            current = (turns * SFN_PERIOD * slots_per_frame + count, int(match.group(2)))
            slots.append(current[0])
            continue
        if DROPPED_LINE in row:
            dropped += 1
        entry = ENTRY_LINE.match(row) if current is not None else None
        if entry is None:
            if LOG_LINE.match(row):
                current = None    # a line of another logger ends the entries of a slot
            continue
        kind = entry.group(1)
        entries.append((current[0], current[1], "SI PDSCH" if kind.startswith("SI-") else kind, entry.group(2)))
    uplink = [position for position, _, kind, _ in entries if kind == "UE PUSCH"]
    whole = (slots[0], slots[-1]) if slots else None
    window = (min(uplink), max(uplink)) if uplink else whole
    per = {source: {"occasions": 0, "by_slot": {}, "entries": {}, "example": None} for source in SOURCES}
    apart = {"pucch_format_0": 0, "csi_rs_zero_power": 0, "prach": 0, "other": {}, "outside_the_window": 0}
    for position, slot, kind, said in entries:
        if not window[0] <= position <= window[1]:
            apart["outside_the_window"] += 1
            continue
        source = ENTRY_SOURCES.get(kind)
        if kind == "PRACH":
            apart["prach"] += 1
            continue
        if source is None:
            apart["other"][kind] = apart["other"].get(kind, 0) + 1
            continue
        if kind == "PUCCH":
            number = PUCCH_FORMAT.search(said)
            kind = f"PUCCH format {number.group(1)}" if number else kind
            if number and number.group(1) == "0":
                apart["pucch_format_0"] += 1
                continue
        if kind == "CSI-RS":
            flavor = CSI_TYPE.match(said)
            if flavor and flavor.group(1) != "nzp":
                apart["csi_rs_zero_power"] += 1
                continue
        mine = per[source]
        mine["occasions"] += 1
        mine["by_slot"][str(slot)] = mine["by_slot"].get(str(slot), 0) + 1
        mine["entries"][kind] = mine["entries"].get(kind, 0) + 1
        if mine["example"] is None:
            mine["example"] = f"{kind}: {said}"[:200]
    span = 0 if window is None else window[1] - window[0] + 1
    return {"slot_lines": len(slots), "slot_lines_not_read": unread, "entries": len(entries),
            "log_slots": 0 if whole is None else whole[1] - whole[0] + 1,
            "window": {"of": "the first to the last PUSCH of a UE" if uplink else "the whole log", "slots": span},
            "span_slots": span, "seconds": round(span * 15.0 / (scs_khz * 1000.0), 6),
            "entries_dropped_by_the_logger": dropped, "sources": per, "apart": apart}


def source_rows(counted, cell):
    """One row per source: what the scheduled gNB issued per second, beside the default entry that is staged.

    counted is the result of census() and cell the registered cell. A source without an occasion
    is recorded as not placed, with what the log can say of why.
    """
    seconds = counted["seconds"]
    slots_per_second = 1000.0 * cell["carrier"]["scs_khz"] / 15.0
    rows = []
    for source in SOURCES:
        mine = counted["sources"][source]
        staged = (cell.get("sources") or {}).get(source)
        row = {"source": source, "state": "placed" if mine["occasions"] else "not_placed",
               "occasions": mine["occasions"],
               "occasions_per_second": round(mine["occasions"] / seconds, 3) if mine["occasions"] and seconds else None,
               "slots_of_a_frame": dict(sorted(mine["by_slot"].items(), key=lambda item: int(item[0]))),
               "entries": mine["entries"], "example": mine["example"],
               "staged": None if staged is None else {
                   "slot": staged["slot"], "period_slots": staged["period_slots"], "band": staged["band"],
                   "occasions_per_second": round(slots_per_second / staged["period_slots"], 3)},
               "reason": None}
        if not mine["occasions"]:
            row["reason"] = NOT_LOGGED.get(source) or \
                "the log of the launch holds no entry of this source: the scheduler did not place it under this profile"
        rows.append(row)
    return rows


# ---------------------------------------------------------------- the records
def matrix_row(profile, facts, status, reason, run_id, measured=None):
    """The monolithic row of one cell in split_matrix.json."""
    if status not in STATUSES or (status == "blocked") != bool(reason):
        raise SplitProfilesError("a row is executed, or blocked with what a run showed")
    return dict({"split": profile["split"], "cell": profile["cell"], "profile": profile["profile_id"],
                 "binary": profile["binary"]["name"], "ingress": dict(profile["ingress"]),
                 "timing_label": profile["timing_label"], "carrier": dict(profile["carrier"]),
                 "allocations": facts["allocations"], "status": status, "reason": reason, "run": run_id,
                 "label": LABEL}, **(measured or {}))


def check_matrix(record, cells):
    """split_matrix.json holds the monolithic row at each of the cells, executed or blocked with its reason."""
    if not isinstance(record, dict) or record.get("schema") != MATRIX_SCHEMA or not isinstance(record.get("rows"), list):
        raise SplitProfilesError(f"a split matrix is a {MATRIX_SCHEMA} object with its rows")
    if record.get("label") != LABEL or record.get("timing_label") != TIMING_LABEL or record.get("graded") is not False:
        raise SplitProfilesError(f"a split matrix carries the label {LABEL} and the timing label {TIMING_LABEL}, and "
                                 "grades nothing")
    seen = [row.get("cell") for row in record["rows"]]
    if seen != list(cells):
        raise SplitProfilesError(f"the split matrix holds rows at {seen}, and the step runs at {list(cells)}, in that "
                                 "order and once each")
    counts = {name: 0 for name in STATUSES}
    for row in record["rows"]:
        where = f"the row at {row['cell']}"
        if row.get("split") != SPLIT or row.get("timing_label") != TIMING_LABEL or row.get("label") != LABEL:
            raise SplitProfilesError(f"{where} is the split {SPLIT} with the timing label {TIMING_LABEL} and the label "
                                     f"{LABEL}")
        if row.get("status") not in STATUSES:
            raise SplitProfilesError(f"{where} has the status {row.get('status')!r}: " + " or ".join(STATUSES))
        if (row["status"] == "blocked") != (isinstance(row.get("reason"), str) and bool(row["reason"].strip())):
            raise SplitProfilesError(f"{where}: a blocked row carries what a run showed, and an executed row no reason")
        if not row.get("run"):
            raise SplitProfilesError(f"{where} names no run")
        counts[row["status"]] += 1
    return counts


def check_sources(record, cells):
    """scheduled_sources.json holds one row for each of the eight sources at each cell that was counted."""
    if not isinstance(record, dict) or record.get("schema") != SOURCES_SCHEMA or not isinstance(record.get("cells"), list):
        raise SplitProfilesError(f"a census is a {SOURCES_SCHEMA} object with its cells")
    if [item.get("cell") for item in record["cells"]] != list(cells):
        raise SplitProfilesError(f"the census holds the cells {[item.get('cell') for item in record['cells']]}, and the "
                                 f"step runs at {list(cells)}")
    counts = {"placed": 0, "not_placed": 0, "not_counted": 0}
    for item in record["cells"]:
        if item.get("status") != "counted":
            if not item.get("reason"):
                raise SplitProfilesError(f"the census at {item['cell']} was not counted and says no reason")
            counts["not_counted"] += 1
            continue
        if [row.get("source") for row in item.get("rows", [])] != list(SOURCES):
            raise SplitProfilesError(f"the census at {item['cell']} holds one row for each of " + ", ".join(SOURCES))
        for row in item["rows"]:
            placed = row.get("state") == "placed"
            if row.get("state") not in ("placed", "not_placed") or placed != bool(row.get("occasions")) \
                    or placed == bool(row.get("reason")):
                raise SplitProfilesError(f"the source {row['source']} at {item['cell']} is placed with its occasions, or "
                                         "not placed with its reason")
            counts["placed" if placed else "not_placed"] += 1
    return counts
