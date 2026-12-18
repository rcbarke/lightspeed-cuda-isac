"""The rules of the two controls of the learned suppressor (implementation index I-21).

The probe of I-20 showed that the zero counts of the released chain with the checkpoint are the
counts of a detector that, under the detection file that the pin ships and with the stage on,
evaluates a band of path lengths in which no return of the room lies, while the arm without the
stage evaluates every cell. The pair of F15 is therefore no like-for-like comparison of what
the network does. Two controls stand behind that finding, and this module holds their rules,
with no file, process or clock:

  the control of a mover   a synthetic mover from the closed form of the pin, inside the band
                           and outside it, read with the released checkpoint and without the
                           stage: whether the chain reports a target at all, and whether the
                           band is what decides it. It reads no entry of a set.
  the matched detector     one detector, the CFAR of the shipped file with no window along
                           range, applied by the same code to the map before the network and
                           to the map behind it. A decision is the largest ratio of a cell to
                           its noise estimate in the search region against a threshold that is
                           frozen on validation negatives, by the count that the study of I-19
                           allows. It is frozen before a held-out entry is read.

A record of this step carries the label control and grades nothing. It is no arm and no row of
F15: the matched detector departs from the detection file of the release, and what it states is
a comparison of two maps and no statement about the released chain.
"""

import hashlib
import json

from . import addendum as ad
from . import reduction as rd
from . import srs_suppressor as sp

INDEX = "I-21"
SELECTOR = "srs_sdk_baseline"
LABEL = "control"
TICKETS = ("S6.15",)
RECORDS = "experiments/infocom_ws"
CONTROLS = f"{RECORDS}/controls"
STUDY_FILE = f"{CONTROLS}/study.json"
RECORD_FILE = f"{CONTROLS}/controls.json"
REDUCTION_DIR = f"{CONTROLS}/reduction"
STUDY_SCHEMA = "ws-controls-study/v1"
RECORD_SCHEMA = "ws-controls/v1"
MOVER_SCHEMA = "ws-controls-mover/v1"
MATCHED_SCHEMA = "ws-controls-matched/v1"
METRICS_SCHEMA = "ws-controls-metrics/v1"
FINDINGS_SCHEMA = "ws-controls-findings/v1"
REQUEST_SCHEMA = "suppressor-controls-request/v1"
SEAL_OF_VERSION_1 = ad.SEAL_OF_VERSION_1
# The arm with the checkpoint first: the arms of the study of I-19, in the order in which a control names them.
ARMS = (sp.ARMS[1], sp.BASE_ARM)
MAPS = ("before", "behind")
REGIONS = ("whole", "outside_the_notch")
MEMBERS = ("inside_the_band", "outside_the_band", "no_mover")
GROUPS = ("validation", "held_out")
DETECTOR_FIELDS = ("guard_width_range_cells", "guard_extent_range_m", "training_extent_range_m")
STUDY_FIELDS = ("schema", "index", "selector", "label", "tickets", "decided", "records", "stands_behind", "suppressor",
                "arms", "mover", "matched", "not_said", "tools", "readings", "note")
VERDICTS = ("holds", "does not hold")
# The noise estimate of the pin against the average of the declared window formed by hand, at the cell that holds
# the score: a record is refused above this share. On an array of NumPy the pin forms its estimate with the box
# filter of SciPy, a running sum in double precision, whose rounding grows with the dynamic range of a Doppler line,
# and a window that differs from the declared one by a cell moves the estimate by percents. A development host
# showed under 1e-9 on synthetic maps; the tool prints the largest share that a host met.
BY_HAND_TOLERANCE = 1e-3


class ControlsError(ValueError):
    """A record of the controls cannot be used. The message says why."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _fields(value, fields, name):
    if not isinstance(value, dict) or sorted(value) != sorted(fields):
        found = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise ControlsError(f"{name} holds the fields {', '.join(sorted(fields))}; found {found}")
    return value


# ---------------------------------------------------------------- the declared study
def check_study(study):
    """Check a ws-controls-study/v1 record and return it. Every refusal is made before anything is launched."""
    _fields(study, STUDY_FIELDS, "the study of the controls")
    if study["schema"] != STUDY_SCHEMA or study["index"] != INDEX or study["selector"] != SELECTOR \
            or study["label"] != LABEL or list(study["tickets"]) != list(TICKETS):
        raise ControlsError(f"the study is no {STUDY_SCHEMA} record of {INDEX}, selector {SELECTOR}, under the label {LABEL}")
    behind = _fields(study["stands_behind"], ("protocol", "version", "seal_16", "addendum", "step"), "stands_behind")
    if behind["version"] != 1 or behind["seal_16"] != SEAL_OF_VERSION_1 or behind["step"] != ad.INDEX:
        raise ControlsError(f"the controls stand behind protocol W version 1, whose seal begins {SEAL_OF_VERSION_1}, and "
                            f"behind the frozen addendum of {ad.INDEX}: they change no field of either")
    held = _fields(study["suppressor"], ("study", "kept", "unit"), "suppressor")
    if any(not _text(held[key]) for key in held) or held["unit"] != ad.UNITS[sp.INDEX]:
        raise ControlsError(f"suppressor names the study of {sp.INDEX}, its kept job and the unit {ad.UNITS[sp.INDEX]}")
    if not isinstance(study["arms"], dict) or sorted(study["arms"]) != sorted(ARMS) \
            or any(not isinstance(arm.get("flags"), list) or not arm["flags"] for arm in study["arms"].values()):
        raise ControlsError("arms names the flags of the two arms of the released chain: " + " and ".join(ARMS))
    mover = _fields(study["mover"], ("what", "members", "noise", "pfa", "seed", "region", "trained_rate_mps", "holds"),
                    "mover")
    if [item.get("id") for item in mover["members"]] != list(MEMBERS):
        raise ControlsError("mover.members names " + ", ".join(MEMBERS) + ", in that order")
    low, high = mover["trained_rate_mps"]
    for item in mover["members"]:
        _fields(item, ("id", "direct_path_m", "target_path_m", "target_rate_mps", "target_amplitude"),
                f"mover.members.{item['id']}")
        if any(not _number(item[key]) for key in item if key != "id") or item["target_amplitude"] < 0:
            raise ControlsError(f"mover.members.{item['id']} names its paths, its range rate and its amplitude as numbers")
        moving = item["target_amplitude"] > 0
        if moving != (item["id"] != MEMBERS[2]) or (moving and not low <= abs(item["target_rate_mps"]) <= high):
            raise ControlsError(f"mover.members.{item['id']}: the path length of the two members with a mover changes "
                                f"at a rate within the speeds that the release names for its training, {low:g} to "
                                f"{high:g} m/s, and the third holds none")
    if not _number(mover["noise"]) or mover["noise"] <= 0 or (mover["pfa"] is not None and not _text(mover["pfa"])) \
            or not _text(mover["holds"]) or not _text(mover["what"]):
        raise ControlsError("mover names its noise, the false-alarm setting of its runs (null for that of the shipped "
                            "file) and what it means for the control to hold")
    matched = _fields(study["matched"], ("what", "detector", "statistic", "conditions", "cases", "regions", "primary",
                                         "operating_point", "grading_group", "decision"), "matched")
    detector = _fields(matched["detector"], DETECTOR_FIELDS, "matched.detector")
    if any(not _number(detector[key]) or detector[key] < 0 for key in detector):
        raise ControlsError("matched.detector names the window of the detector along range, in the units of the "
                            "shipped file")
    if sorted(matched["conditions"]) != sorted(sp.CONDITIONS) or list(matched["cases"]) != ["positives", "negatives"] \
            or sorted(matched["regions"]) != sorted(REGIONS) or matched["primary"] not in REGIONS:
        raise ControlsError("matched reads both conditions of the study of the suppressor, both members of the pair, "
                            "and the regions " + " and ".join(REGIONS) + ", of which one is the primary")
    point = _fields(matched["operating_point"], ("alerts", "of", "group", "rule"), "matched.operating_point")
    if point["group"] != GROUPS[0] or type(point["alerts"]) is not int or type(point["of"]) is not int \
            or not 0 <= point["alerts"] < point["of"]:
        raise ControlsError("a threshold of the matched detector is frozen on validation negatives, by a count of alerts "
                            "that is allowed among them")
    group = _fields(matched["grading_group"], ("group", "reason"), "matched.grading_group")
    if group["group"] != GROUPS[1] or not _text(group["reason"]):
        raise ControlsError(f"the matched detector is read on the group {GROUPS[1]} behind its freeze, with the reason")
    if not isinstance(study["tools"], list) or not study["tools"] or any(not _text(name) for name in study["tools"]) \
            or not isinstance(study["not_said"], list) or not study["not_said"]:
        raise ControlsError("the study names the files of this step, which its freeze holds by hash, and what it does "
                            "not say")
    return study


# ---------------------------------------------------------------- the control of a mover
def mover_request(study, suppressor, resource, period_ns, cadence, sdk_root, checkpoint, device, stand_in=False,
                  pfa=None):
    """The request of the control of a mover, as baselines/aerial_isac_sdk/suppressor_controls.py reads it.

    checkpoint is the file of the released weights, or None with stand_in, where the SDK-side
    file makes a network of the SDK's own class in its place: the unit vector of the step.
    """
    declared = study["mover"]
    links = {"resource": resource, "occasion_period_ns": period_ns, "interval_occasions": cadence["interval_occasions"],
             "step_occasions": cadence["step_occasions"],
             "member_period_ns": sp.member_period_ns(suppressor, cadence["occasions"], period_ns),
             "noise": declared["noise"], "pfa": declared["pfa"] if pfa is None else pfa,
             "ue": {"imsi_base": suppressor["trace"]["imsi_base"], "rnti_base": suppressor["trace"]["rnti_base"]},
             "intervals": cadence["intervals"],
             "movers": [{key: item[key] for key in ("direct_path_m", "target_path_m", "target_rate_mps",
                                                    "target_amplitude")} for item in declared["members"]]}
    arms = [{"name": name, "flags": [str(checkpoint) if word == "{checkpoint}" and checkpoint else word
                                     for word in study["arms"][name]["flags"]]} for name in ARMS]
    return {"schema": REQUEST_SCHEMA, "sdk_root": str(sdk_root), "detection_file": suppressor["sdk"]["detection_file"],
            "region": declared["region"], "links": links, "arms": arms, "device": device, "stand_in": bool(stand_in),
            "seed": declared["seed"], "matched": study["matched"]["detector"]}


def mover_reading(made, cadence, study, blank_below_db=1.0):
    """The control of a mover as the step reads it: for each member and each arm, on the decided intervals, how often
    the application reported an observation and what the probe of I-20 reads of the interval.

    It holds where, with the checkpoint, the mover inside the band is reported in every decided
    interval and the mover outside it in none, each with the reading that says why; where,
    without the stage, both are reported in every decided interval; and where the member with
    no mover is reported by neither arm. Anything else does not hold, and the first interval
    that differs is named: the record goes back to the owner before anything else is run.
    """
    decided = set(cadence["decided_intervals"])
    by_imsi = {str(link["imsi"]): MEMBERS[index] for index, link in enumerate(made["links"])}
    if len(by_imsi) != len(MEMBERS):
        raise ControlsError("the control of a mover holds one link for each of " + ", ".join(MEMBERS))
    members = {name: {"path_m": []} for name in MEMBERS}
    band, differs = None, []
    for arm in ARMS:
        run = made["runs"].get(arm)
        if run is None or run.get("status") != 0 or run.get("observer_faults"):
            raise ControlsError(f"the run of the arm {arm} did not end, or an observer met a fault: "
                                f"{(run or {}).get('message') or (run or {}).get('observer_faults')}")
        if run.get("stage_named_by_the_results") is not (arm == ARMS[0]):
            raise ControlsError(f"the results of the arm {arm} do not say that the stage "
                                + ("ran" if arm == ARMS[0] else "was off"))
        for name in MEMBERS:
            members[name][arm] = {"intervals": 0, "reported": 0, "readings": {}, "every_interval": {"intervals": 0,
                                                                                                    "reported": 0}}
        for note in run["intervals"]:
            name = by_imsi.get(str(note["imsi"]))
            if name is None or "observations" not in note:
                raise ControlsError(f"the arm {arm} noted an interval of no member, or one that the application did "
                                    "not decide on")
            entry, reported = members[name][arm], note["observations"]["whole_map"] > 0
            entry["every_interval"]["intervals"] += 1
            entry["every_interval"]["reported"] += int(reported)
            if note["order"] not in decided:
                continue
            entry["intervals"] += 1
            entry["reported"] += int(reported)
            if arm == ARMS[0]:
                reading = ad.probe_reading(note, blank_below_db)
                entry["readings"][reading] = entry["readings"].get(reading, 0) + 1
                band = band or note["detector"]["evaluated_path_m"]
                cell = note.get("strongest_cell") or {}
                if cell.get("path_m") is not None:
                    members[name]["path_m"].append(cell["path_m"])
    wanted = {(MEMBERS[0], ARMS[0]): ("every", "above_the_threshold"), (MEMBERS[0], ARMS[1]): ("every", None),
              (MEMBERS[1], ARMS[0]): ("none", "outside_the_evaluated_band"), (MEMBERS[1], ARMS[1]): ("every", None),
              (MEMBERS[2], ARMS[0]): ("none", None), (MEMBERS[2], ARMS[1]): ("none", None)}
    for (name, arm), (count, reading) in wanted.items():
        entry = members[name][arm]
        if not entry["intervals"]:
            differs.append(f"{name}, {arm}: no decided interval was noted")
        elif entry["reported"] != (entry["intervals"] if count == "every" else 0):
            differs.append(f"{name}, {arm}: reported in {entry['reported']} of {entry['intervals']} decided intervals, "
                           f"where {count} was declared"
                           + ("" if arm != ARMS[0] else "; readings " + ", ".join(
                               f"{value} {key}" for key, value in sorted(entry["readings"].items()))))
        elif reading is not None and entry["readings"] != {reading: entry["intervals"]}:
            differs.append(f"{name}, {arm}: the readings are " + ", ".join(
                f"{value} {key}" for key, value in sorted(entry["readings"].items())) + f", where {reading} was declared")
    return {"verdict": VERDICTS[0] if not differs else VERDICTS[1], "differs": differs, "members": members,
            "evaluated_path_m": band, "decided_intervals": sorted(decided), "holds": study["mover"]["holds"]}


# ---------------------------------------------------------------- the matched detector
def score_lines(notes, members, cadence, condition):
    """The decided intervals of one trace as the matched detector read them: one line each, with the largest ratio of
    a cell to its noise estimate in each region, before the network and behind it, in dB."""
    by = {str(item["imsi"]): item for item in members}
    decided, lines = set(cadence["decided_intervals"]), []
    for note in notes:
        member = by.get(str(note["imsi"]))
        if member is None:
            raise ControlsError(f"the control noted the UE {note['imsi']}, which is no member of the trace")
        if note["order"] not in decided:
            continue
        found = note.get("matched")
        if found is None:
            raise ControlsError(f"a decided interval of the UE {note['imsi']} holds no reading of the matched detector: "
                                "the application did not decide on it, or the stage was off")
        scores = {name: {key: found["regions"][name][f"{key}_db"] for key in MAPS} for name in REGIONS}
        by_hand = [found["regions"][REGIONS[0]].get(f"{key}_by_hand_relative") for key in MAPS]
        lines.append({"episode_id": member["episode_id"], "case": member["case"], "label": member["label"],
                      "condition": condition, "interval": note["order"], "scores": scores,
                      "cells": {name: {key: found["regions"][name][f"{key}_cell"] for key in MAPS} for name in REGIONS},
                      "evaluated_share": found["window"]["evaluated_cells_share"],
                      "by_hand_relative": max((value for value in by_hand if value is not None), default=None),
                      "reported_by_the_shipped_detector": note["observations"]["whole_map"]})
    return lines


def threshold_of(scores, alerts, of):
    """The threshold of one map under one condition, from its validation negatives: the allowed count is the share
    alerts of of, of the negatives that hold a score, rounded down, and the threshold is the score of the negative
    that ranks allowed + 1 from the top. A score equal to its threshold is no alert. None where too few hold one."""
    held = sorted((value for value in scores if value is not None), reverse=True)
    allowed = (alerts * len(held)) // of
    if len(held) <= allowed:
        return {"threshold": None, "allowed": allowed, "negatives": len(held), "exceeding": None,
                "without_a_score": len(scores) - len(held)}
    threshold = held[allowed]
    return {"threshold": threshold, "allowed": allowed, "negatives": len(held),
            "exceeding": sum(1 for value in held if value > threshold), "without_a_score": len(scores) - len(held)}


def counts_at(lines, region, name, threshold):
    """The decisions of one map at a threshold: detections among the intervals with a target and alerts among those
    without one, with every denominator, and the same by entry as the resampling of the protocol reads it."""
    tallies, made = {}, {"detected": 0, "target_present": 0, "alerts": 0, "target_absent": 0, "without_a_score": 0}
    for line in lines:
        score = line["scores"][region][name]
        above = score is not None and threshold is not None and score > threshold
        entry = tallies.setdefault(line["episode_id"], [0, 0, 0, 0])
        made["without_a_score"] += int(score is None)
        if line["label"]:
            made["target_present"] += 1
            made["detected"] += int(above)
            entry[0] += int(above)
            entry[1] += 1
        else:
            made["target_absent"] += 1
            made["alerts"] += int(above)
            entry[2] += int(above)
            entry[3] += 1
    made["tallies"] = tallies
    return made


def thresholds_of(lines, point):
    """Every threshold of the matched detector, from the validation lines: by region, condition and map."""
    made = {}
    for region in REGIONS:
        for condition in sorted({line["condition"] for line in lines}):
            mine = [line for line in lines if line["condition"] == condition and not line["label"]]
            for name in MAPS:
                made.setdefault(region, {}).setdefault(condition, {})[name] = threshold_of(
                    [line["scores"][region][name] for line in mine], point["alerts"], point["of"])
    return made


def matched_block(lines, thresholds, sampling):
    """What the matched detector states of the lines of one group: for each region and each condition, the counts of
    both maps at their frozen thresholds, the paired difference over entries of the detected share and of the alert
    share, behind the network minus before it, and the area under the curve of the ratio with no threshold."""
    made = {}
    for region in REGIONS:
        for condition in sorted({line["condition"] for line in lines}):
            mine = [line for line in lines if line["condition"] == condition]
            points = thresholds[region][condition]
            counts = {name: counts_at(mine, region, name, points[name]["threshold"]) for name in MAPS}
            detected = rd.paired_difference(counts["behind"]["tallies"], counts["before"]["tallies"], sampling, "detected")
            alerts = rd.paired_difference(counts["behind"]["tallies"], counts["before"]["tallies"], sampling, "alerts")
            area = ad.map_separation([{"episode_id": line["episode_id"], "label": line["label"],
                                       "region_before_db": line["scores"][region]["before"],
                                       "region_after_db": line["scores"][region]["behind"]} for line in mine], sampling)
            made.setdefault(region, {})[condition] = {
                "thresholds": {name: points[name]["threshold"] for name in MAPS},
                "counts": {name: {key: value for key, value in counts[name].items() if key != "tallies"}
                           for name in MAPS},
                "detected_share_behind_minus_before": dict(detected, decision=rd.decision_of(detected["interval"])),
                "alert_share_behind_minus_before": dict(alerts, decision=rd.decision_of(alerts["interval"])),
                "area_under_curve": area, "intervals": len(mine)}
    return made


# ---------------------------------------------------------------- records
def by_hand_worst(lines):
    """The largest share by which the noise estimate of the pin differs from the average formed by hand, over the
    lines of a record, or None where no line holds one."""
    return max((line["by_hand_relative"] for line in lines if line.get("by_hand_relative") is not None), default=None)


def check_run(record, group, checkpoint_sha256=None):
    """Check a ws-controls-matched/v1 record of one group and return it: the lines of the matched detector on the
    decided intervals of both conditions, under the label control."""
    if not isinstance(record, dict) or record.get("schema") != MATCHED_SCHEMA or record.get("label") != LABEL \
            or record.get("graded") is not False or record.get("group") != group:
        raise ControlsError(f"the record is no {MATCHED_SCHEMA} record of {group} entries under the label {LABEL} that "
                            "grades nothing")
    if record.get("sha256") != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise ControlsError("the record of the matched detector does not have the hash it names")
    try:
        if checkpoint_sha256 is not None and record["checkpoint_sha256"] != checkpoint_sha256:
            raise ControlsError("the matched detector read maps behind another checkpoint than the addendum froze")
        lines = record["lines"]
        if not lines or sorted({line["condition"] for line in lines}) != sorted(sp.CONDITIONS):
            raise ControlsError("the record holds the decided intervals of both conditions")
        if any(line["evaluated_share"] != 1.0 for line in lines):
            raise ControlsError("the matched detector left a cell of a map unevaluated: it is not the declared one")
        worst = by_hand_worst(lines)
        if worst is not None and worst > BY_HAND_TOLERANCE:
            raise ControlsError("the noise estimate of the pin differs from the average of the declared window by "
                                f"{worst:.1e} of it, where {BY_HAND_TOLERANCE:g} is allowed")
        for line in lines:
            if sorted(line["scores"]) != sorted(REGIONS) or any(sorted(line["scores"][name]) != sorted(MAPS)
                                                                for name in REGIONS):
                raise ControlsError("a line holds the ratio of both maps in each region")
    except (KeyError, TypeError) as error:
        raise ControlsError(f"the record of the matched detector is incomplete: {error!r}") from None
    return record


def record_of(body, by, utc, commit):
    """The frozen record of the controls: body with who froze it and when, under a seal over every other field."""
    if not _text(by):
        raise ControlsError("the controls are frozen by a named person: --by")
    made = dict(body, schema=RECORD_SCHEMA, index=INDEX, selector=SELECTOR, label=LABEL, graded=False, frozen_by=by.strip(),
                frozen_utc=utc, commit=commit)
    made["seal"] = {"sha256": sha256_of(made), "what": "the SHA-256 of every other field of this record"}
    return check_record(made)


def check_record(record):
    if not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA or record.get("label") != LABEL \
            or record.get("graded") is not False:
        raise ControlsError(f"the record is no {RECORD_SCHEMA} record under the label {LABEL}")
    seal = record.get("seal") or {}
    if seal.get("sha256") != sha256_of({key: value for key, value in record.items() if key != "seal"}):
        raise ControlsError("the record of the controls does not have the seal it names: it was changed behind its freeze")
    try:
        if record["protocol_seal"][:16] != SEAL_OF_VERSION_1 or not _text(record["addendum_seal"]):
            raise ControlsError("the record stands behind the seal of version 1 and behind that of the addendum")
        if record["mover"]["verdict"] != VERDICTS[0]:
            raise ControlsError("the controls are frozen behind a control of a mover that holds")
        for region in REGIONS:
            for condition in sp.CONDITIONS:
                for name in MAPS:
                    point = record["thresholds"][region][condition][name]
                    if point["threshold"] is None or point["exceeding"] > point["allowed"]:
                        raise ControlsError(f"the threshold of the map {name} under {condition} in the region {region} "
                                            "is not one that its rule forms")
    except (KeyError, TypeError) as error:
        raise ControlsError(f"the record of the controls is incomplete: {error!r}") from None
    return record


def findings_of(matched, primary):
    """What the matched detector states on held-out entries, as lines that a reader lifts: one for each region,
    condition and quantity, with the decision of the protocol on its interval."""
    made = []
    for region in REGIONS:
        for condition, block in sorted(matched[region].items()):
            for key, what in (("detected_share_behind_minus_before", "detected share"),
                              ("alert_share_behind_minus_before", "alert share")):
                found = block[key]
                made.append({"id": f"m-{region}-{condition}-{what.split()[0]}", "region": region, "condition": condition,
                             "primary": region == primary, "quantity": what, "of": "behind the network minus before it",
                             "difference": found["difference"], "interval": found["interval"],
                             "episodes": found["episodes"], "decision": found["decision"], "label": LABEL,
                             "group": GROUPS[1]})
            area = block["area_under_curve"]
            made.append({"id": f"m-{region}-{condition}-area", "region": region, "condition": condition,
                         "primary": region == primary, "quantity": "area under the curve",
                         "of": "behind the network minus before it",
                         "difference": area["behind_minus_before"]["difference"],
                         "interval": area["behind_minus_before"]["interval"],
                         "episodes": area["behind_minus_before"]["entries"], "decision": area["decision"],
                         "label": LABEL, "group": GROUPS[1]})
    return made


__all__ = ["ControlsError", "check_study", "mover_request", "mover_reading", "score_lines", "threshold_of", "counts_at",
           "thresholds_of", "matched_block", "check_run", "record_of", "check_record", "findings_of", "sha256_of"]
