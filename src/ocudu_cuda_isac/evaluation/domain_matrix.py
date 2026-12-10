"""The stage matrix of the workshop paper: its rows, their checker and the pairs (implementation index I-06, selector domain_matrix).

A lean pass of Sprint 6.7 for hypotheses H1 and H2. A sensing chain is fitted on one receiver
stage and tested on a stage, at one cell:

  stage             o0_reference, the channel as it enters the grid, read by the evaluator alone;
                    o1_grid, the least squares that a sensor computes from the grid exported at
                    ingress; o2_pilot_ls, the least squares of the observer; o3_executed, the
                    receiver's own estimate
  support           every arm of a comparison reads one pilot support: the pilot elements of the
                    grant. The receiver's estimate is also kept on every subcarrier, the layout
                    that the native core ingests: that arm is the deployed entry, and it is an
                    arm of no pair
  training domain   the stage a model was fitted on, for H2: o0_reference is ideal, o2_pilot_ls
                    observation_matched and o3_executed receiver_executed

The matrix of trained stage by tested stage is whole on the pilot support. Its diagonal is family
F1, its column of the executed stage is family F2, and every other cell is exploratory. A
threshold is frozen on the validation negatives of the arm it belongs to, after the whole chain:
the artifact that was fitted on one stage and reads another has the threshold of the stage it
reads (rule 2 of the study).

What this module refuses, each with the row and the rule: a pair whose members were not formed
from the same channel, grant and noise; windows that are joined by their slot alone; a deployed
predictor with a field derived from o0_reference; a threshold chosen on anything but validation
negatives; a row of the executed stage that does not name the backend that produced it. A
comparison states its coverage with its denominator: the windows that both arms scored, of the
windows that the set holds for the group.

Nothing here starts a process, reads a clock or imports NumPy. Standard library only. ASCII only.
"""

import hashlib
import json
import math
import re

from . import workshop as ws
from .workshop import WorkshopError

MATRIX_SCHEMA = "domain-matrix/v1"
ROW_SCHEMA = "domain-row/v1"
INPUTS_SCHEMA = "domain-inputs/v1"
REGISTRY_SCHEMA = "model-registry/v1"
STUDY_SCHEMA = "ws-stage-matrix/v1"
INDEX, SELECTOR = "I-06", "domain_matrix"
# The stages in the order of the receiver, from the truth to its own estimate.
STAGES = ("o0_reference", "o1_grid", "o2_pilot_ls", "o3_executed")
TRUTH_STAGE = ws.TRUTH_STAGE
EXECUTED_STAGE = "o3_executed"
SHORT = {"o0_reference": "o0", "o1_grid": "o1", "o2_pilot_ls": "o2", "o3_executed": "o3"}
TRAINING_DOMAINS = {"o0_reference": "ideal", "o2_pilot_ls": "observation_matched", "o3_executed": "receiver_executed"}
DOMAIN_NAMES = {"ideal": "ideal", "observation_matched": "matched", "receiver_executed": "executed"}
SUPPORTS = ("pilot_support", "every_subcarrier")
PAIRED_SUPPORT, DEPLOYED_SUPPORT = SUPPORTS
# The two chains of the demonstration, as the cell list names them.
CHAINS = {
    "cusense_like": {"short": "cnn", "model": "cusense_cnn", "clutter": "background_magnitude",
                     "heads": ["presence", "location_grid"], "seeded": True,
                     "fit": "scripts/train_cusense.py, the tool that Sprint 3.5 accepted"},
    "delay_doppler": {"short": "dd", "model": "linear", "clutter": "none", "heads": ["presence"], "seeded": False,
                      "fit": "scripts/train_presence.py, the tool that Sprint 3.4 accepted"},
}
ROLES = ("F1", "F2", "exploratory", "deployed_entry")
FAMILIES = {"F1": "stage", "F2": "training_domain"}
THRESHOLD_GROUP = "validation"
CELL_SHORT = {"demo_20mhz": "20", "ota_100mhz": "100"}
# What a stage hands to a sensor for one opportunity, by the fields of cell.derived: the stored grid at ingress,
# the comb of the observer, the estimate of the receiver. The truth is exported by no receiver.
EXPORT_FIELDS = {"o1_grid": ("grid", "bytes_stored"), "o2_pilot_ls": ("o2", "bytes"), "o3_executed": ("o3", "bytes_fp16")}
ROW_FIELDS = ("schema", "id", "role", "cell", "set", "group", "chain", "support", "trained_on", "tested_on",
              "training_domain", "inputs", "budget", "operating_point", "producer", "predictor", "seeds", "summary",
              "cells", "runs")
ROW_OPTIONAL = ("note", "labels")
HEX = re.compile(r"^[0-9a-f]{64}$")


class DomainError(ValueError):
    """A row, a pair or a comparison of the stage matrix is refused. The message says why."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value.strip())


# ---------------------------------------------------------------- arms
def arm_name(stage, support=PAIRED_SUPPORT):
    """The name of an arm in a file name and in a line: o0, o1, o2, o3, and o3-deployed on every subcarrier."""
    check_arm(stage, support)
    return SHORT[stage] + ("" if support == PAIRED_SUPPORT else "-deployed")


def check_arm(stage, support):
    if stage not in STAGES:
        raise DomainError(f"{stage!r} is no stage: " + ", ".join(STAGES))
    if support not in SUPPORTS:
        raise DomainError(f"{support!r} is no support: " + ", ".join(SUPPORTS))
    if support == DEPLOYED_SUPPORT and stage != EXECUTED_STAGE:
        raise DomainError(f"the stage {stage} exists on its pilots alone: every subcarrier of an allocation is what the "
                          f"receiver's estimate holds, the stage {EXECUTED_STAGE}")


def arms():
    """Every arm of a cell, in order: the four stages on the pilot support, then the deployed entry."""
    return [(stage, PAIRED_SUPPORT) for stage in STAGES] + [(EXECUTED_STAGE, DEPLOYED_SUPPORT)]


def role_of(trained_on, tested_on, support=PAIRED_SUPPORT, chain="cusense_like"):
    """Which family a cell of the matrix belongs to. The executed diagonal cell is the control of both.

    The training domain is a factor of the cuSense-like chain alone: the executed column of the
    linear head is exploratory.
    """
    check_arm(trained_on, support)
    if chain not in CHAINS:
        raise DomainError(f"{chain!r} is no chain of this step: " + ", ".join(CHAINS))
    if support == DEPLOYED_SUPPORT:
        return "deployed_entry"
    if tested_on not in STAGES:
        raise DomainError(f"{tested_on!r} is no stage: " + ", ".join(STAGES))
    if trained_on == tested_on:
        return "F1"
    if tested_on == EXECUTED_STAGE and trained_on in TRAINING_DOMAINS and CHAINS[chain]["seeded"]:
        return "F2"
    return "exploratory"


REALIZED = ("f1-", "f2-", "f3-", "f5-", "f10-")  # the families whose planned cells a position of the matrix realizes


def cell_ids(cell, chain, trained_on, tested_on, support=PAIRED_SUPPORT):
    """The planned cells of the cell list that one cell of the matrix realizes, by their identifiers."""
    if cell not in CELL_SHORT or chain not in CHAINS:
        raise DomainError(f"the cell {cell!r} or the chain {chain!r} is not of this step")
    found, short = [], CELL_SHORT[cell]
    if support != PAIRED_SUPPORT:
        # The deployed entry is the artifact of the runtime family: the reference and the native core score it.
        return [f"f5-{short}-native", f"f5-{short}-reference"] if chain == "cusense_like" else found
    if trained_on == tested_on:
        found.append(f"f1-{short}-{CHAINS[chain]['short']}-{SHORT[trained_on]}")
    if chain == "delay_doppler" and trained_on == tested_on == "o2_pilot_ls":
        found.append(f"f3-{short}-pusch_dmrs")
    if chain == "cusense_like" and tested_on == EXECUTED_STAGE and trained_on in TRAINING_DOMAINS:
        found.append(f"f2-{short}-{DOMAIN_NAMES[TRAINING_DOMAINS[trained_on]]}")
    if chain == "cusense_like" and trained_on == tested_on == EXECUTED_STAGE:
        found.append(f"f10-{short}")
    return found


def stage_exports(derived):
    """What each stage exports for one opportunity, in bytes, from the numbers of the cell profile.

    derived is cell.derived(profile). The grid at ingress is what the receiver stores, complex
    bf16 on every element of the carrier, and its pilots hold what the comb of the observer
    holds: an ingress tap exposes that at seven times the bytes.
    """
    made = {TRUTH_STAGE: {"bytes_per_opportunity": None,
                          "what": "the stored channel on the pilot elements: read by the evaluator, exported by no "
                                  "receiver"}}
    for stage, (group, field) in EXPORT_FIELDS.items():
        made[stage] = {"bytes_per_opportunity": int(derived[group][field]),
                       "what": {"o1_grid": "the grid at ingress as the receiver stores it, complex bf16 on every "
                                           "element of the carrier",
                                "o2_pilot_ls": "the pilot least squares of the observer, complex64 on the comb",
                                "o3_executed": "the receiver's own estimate, complex FP16 on every subcarrier of the "
                                               "allocation at the DM-RS symbols"}[stage]}
    made["grid_over_comb"] = made["o1_grid"]["bytes_per_opportunity"] / made["o2_pilot_ls"]["bytes_per_opportunity"]
    return made


# ---------------------------------------------------------------- the inputs of a row: H, X and W
def inputs_record(set_id, set_sha256, splits_sha256, group, episodes):
    """What a row was formed from: a domain-inputs/v1 object with one hash.

    episodes lists every episode read, each with its identifier, the hash of its manifest (which
    binds the channel of both members and their noise), the seed and the level of its noise and
    the hash of the record of each grant it schedules. Two rows of a pair name the same object.
    """
    listed = []
    for item in sorted(episodes, key=lambda item: item["episode"]):
        if not _text(item.get("episode")) or not HEX.match(str(item.get("manifest_sha256"))) \
                or not isinstance(item.get("grants"), dict) or not item["grants"]:
            raise DomainError("an episode of a row names its identifier, the hash of its manifest and its grants")
        listed.append({"episode": item["episode"], "manifest_sha256": item["manifest_sha256"],
                       "noise_seed": item.get("noise_seed"), "snr_db": item.get("snr_db"),
                       "grants": dict(sorted(item["grants"].items()))})
    if len({item["episode"] for item in listed}) != len(listed):
        raise DomainError("an episode is among the inputs of a row twice")
    record = {"schema": INPUTS_SCHEMA, "set": set_id, "set_sha256": set_sha256, "splits_sha256": splits_sha256,
              "group": group, "episodes": listed}
    record["sha256"] = sha256_of(record)
    return record


def check_inputs(first, second):
    """Refuse two input records that do not name the same channel, grant and noise. Names the first difference."""
    for record in (first, second):
        if not isinstance(record, dict) or record.get("schema") != INPUTS_SCHEMA \
                or record.get("sha256") != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
            raise DomainError(f"a row names no {INPUTS_SCHEMA} record with the hash it carries")
    if first["sha256"] == second["sha256"]:
        return
    for name in ("set", "set_sha256", "splits_sha256", "group"):
        if first[name] != second[name]:
            raise DomainError(f"the two rows differ in the {name} of their inputs, {first[name]!r} and {second[name]!r}: "
                              "a pair is formed from one set and one split")
    mine = {item["episode"]: item for item in first["episodes"]}
    theirs = {item["episode"]: item for item in second["episodes"]}
    only = sorted(set(mine) ^ set(theirs))
    if only:
        raise DomainError(f"the episode {only[0]} is among the inputs of one row alone: a pair shares its episodes")
    for name in sorted(mine):
        a, b = mine[name], theirs[name]
        if a["noise_seed"] != b["noise_seed"] or a["snr_db"] != b["snr_db"]:
            raise DomainError(f"the episode {name} carries the noise seed {a['noise_seed']} at {a['snr_db']} dB in one row "
                              f"and {b['noise_seed']} at {b['snr_db']} dB in the other: a pair shares its noise")
        if a["grants"] != b["grants"]:
            changed = sorted(key for key in set(a["grants"]) | set(b["grants"]) if a["grants"].get(key) != b["grants"].get(key))
            raise DomainError(f"the episode {name} has another allocation in the two rows, grant {changed[0]}: a pair "
                              "shares its grant")
        if a["manifest_sha256"] != b["manifest_sha256"]:
            raise DomainError(f"the episode {name} has another channel in the two rows: a pair shares H and W")
    raise DomainError("the two rows name inputs with different hashes")


# ---------------------------------------------------------------- the operating point of an arm
def target_of(negatives):
    """The false-alarm target that a count of validation negatives resolves by rule 2, with what the rule says of it."""
    point = ws.operating_point(negatives)
    if point["resolved_target"] is None:
        raise DomainError(f"{negatives} eligible validation negatives resolve no false-alarm target: the rule needs "
                          f"{point['expected_alerts']} expected alerts")
    return point


def threshold_of(logits, labels, target):
    """The threshold of one arm on its validation negatives, by the rule that Sprint 3.4 fixed.

    allowed = floor(target * negatives), and the threshold is the logit of the negative that
    ranks allowed + 1 from the top: at most allowed negatives lie above it. A positive is never
    read. Returns the record that a row carries.
    """
    if len(logits) != len(labels):
        raise DomainError("a threshold needs one logit and one label per window")
    negatives = sorted((float(logit) for logit, label in zip(logits, labels) if label == 0), reverse=True)
    if not negatives:
        raise DomainError("a threshold is frozen on target-absent validation windows, and there is none")
    if not isinstance(target, (int, float)) or not 0 <= target < 1:
        raise DomainError("the false-alarm target lies from 0 to below 1")
    allowed = math.floor(target * len(negatives))
    logit = negatives[min(allowed, len(negatives) - 1)]
    return {"logit": logit, "target_false_alarm": float(target), "negatives": len(negatives), "allowed": allowed,
            "exceeding": sum(value > logit for value in negatives), "group": THRESHOLD_GROUP,
            "rule": "allowed = floor(target * negatives); the threshold is the logit of the validation negative that "
                    "ranks allowed + 1 from the top"}


def check_threshold(threshold, where="a row"):
    """Refuse a threshold that was not frozen on validation negatives."""
    if not isinstance(threshold, dict) or threshold.get("group") != THRESHOLD_GROUP:
        group = threshold.get("group") if isinstance(threshold, dict) else None
        raise DomainError(f"the threshold of {where} was chosen on the group {group!r}: a threshold is frozen on the "
                          f"{THRESHOLD_GROUP} negatives of its own arm, and a held-out entry never selects one")
    if not isinstance(threshold.get("negatives"), int) or threshold["negatives"] < 1 \
            or threshold.get("exceeding", 0) > threshold.get("allowed", -1):
        raise DomainError(f"the threshold of {where} names no count of negatives, or more of them above it than its rule "
                          "allows")
    return threshold


def area_under_curve(logits, labels):
    """The probability that a target-present window scores above a target-absent one. Ties count one half."""
    positives = sorted(float(value) for value, label in zip(logits, labels) if label == 1)
    negatives = sorted(float(value) for value, label in zip(logits, labels) if label == 0)
    if not positives or not negatives:
        return None
    wins, below, equal = 0.0, 0, 0
    for value in positives:
        while below < len(negatives) and negatives[below] < value:
            below += 1
        equal = below
        while equal < len(negatives) and negatives[equal] == value:
            equal += 1
        wins += below + 0.5 * (equal - below)
    return wins / (len(positives) * len(negatives))


def detection(logits, labels, threshold, expected=None):
    """The decisions of one arm at its threshold, by label, with every denominator.

    expected is the number of windows that the set holds for the group, by label, as
    {"present": n, "absent": m}: a window without a score stays in its denominator as missing
    and is never counted as correct. Without it the scored windows are the denominator.
    """
    present = [float(value) for value, label in zip(logits, labels) if label == 1]
    absent = [float(value) for value, label in zip(logits, labels) if label == 0]
    wanted = expected or {"present": len(present), "absent": len(absent)}
    if wanted["present"] < len(present) or wanted["absent"] < len(absent):
        raise DomainError("more windows were scored than the set holds for the group")
    level = threshold["logit"]
    return {"target_present": {"of": wanted["present"], "scored": len(present),
                               "detected": sum(value > level for value in present),
                               "missed": sum(value <= level for value in present),
                               "missing": wanted["present"] - len(present)},
            "target_absent": {"of": wanted["absent"], "scored": len(absent),
                              "alerts": sum(value > level for value in absent),
                              "quiet": sum(value <= level for value in absent),
                              "missing": wanted["absent"] - len(absent)},
            "area_under_curve": area_under_curve(logits, labels)}


# ---------------------------------------------------------------- one row
def predictor_record(trained_on, tested_on, fields, deployed=False):
    """What a predictor is made of and what it reads: the stage that each of its fields was derived from."""
    return {"trained_on": trained_on, "reads": tested_on, "deployed": bool(deployed),
            "fields": [{"name": name, "derived_from": stage} for name, stage in fields]}


def check_predictor(predictor, where="a row"):
    """Refuse a deployed predictor that holds a field derived from the truth, or that reads the truth."""
    if not isinstance(predictor, dict) or not isinstance(predictor.get("fields"), list) \
            or not isinstance(predictor.get("deployed"), bool):
        raise DomainError(f"the predictor of {where} names its fields and whether it is deployed")
    for field in predictor["fields"]:
        if field.get("derived_from") not in STAGES:
            raise DomainError(f"the field {field.get('name')!r} of the predictor of {where} names no stage it was derived "
                              "from")
    if predictor["deployed"]:
        tainted = [field["name"] for field in predictor["fields"] if field["derived_from"] == TRUTH_STAGE]
        if tainted or predictor.get("reads") == TRUTH_STAGE:
            raise DomainError(f"the predictor of {where} is deployed and "
                              + (f"holds the field {tainted[0]!r} derived from {TRUTH_STAGE}" if tainted
                                 else f"reads {TRUTH_STAGE}")
                              + ": the truth is read by the evaluator and by offline oracle rows, and never reaches a "
                                "deployed predictor")
    return predictor


def check_row(row):
    """One row of the matrix. Raises DomainError with the row and the rule."""
    where = f"the row {row.get('id')!r}" if isinstance(row, dict) else "a row"
    if not isinstance(row, dict) or row.get("schema") != ROW_SCHEMA:
        raise DomainError(f"{where} is no {ROW_SCHEMA} object")
    missing = [name for name in ROW_FIELDS if name not in row]
    unknown = sorted(set(row) - set(ROW_FIELDS) - set(ROW_OPTIONAL))
    if missing or unknown:
        raise DomainError(f"{where} " + (f"lacks the field {missing[0]}" if missing else
                                         f"holds the field {unknown[0]}, which its record does not define"))
    if row["chain"] not in CHAINS or row["cell"] not in CELL_SHORT:
        raise DomainError(f"{where} names the chain {row['chain']!r} at the cell {row['cell']!r}")
    check_arm(row["trained_on"], row["support"])
    if row["tested_on"] not in STAGES:
        raise DomainError(f"{where} is tested on {row['tested_on']!r}, which is no stage")
    role = role_of(row["trained_on"], row["tested_on"], row["support"], row["chain"])
    if row["role"] != role:
        raise DomainError(f"{where} carries the role {row['role']!r}, and a chain fitted on {row['trained_on']} and "
                          f"tested on {row['tested_on']} on the support {row['support']} is {role}")
    if row["training_domain"] != TRAINING_DOMAINS.get(row["trained_on"]):
        raise DomainError(f"{where} names the training domain {row['training_domain']!r}, and the stage "
                          f"{row['trained_on']} is {TRAINING_DOMAINS.get(row['trained_on'])!r}")
    if row["group"] not in ws.OPEN_GROUPS:
        raise DomainError(f"{where} reads the group {row['group']!r}: a build acceptance reads training and validation "
                          "entries, and held_out is read under the frozen protocol alone (rule 1)")
    inputs = row["inputs"]
    if not isinstance(inputs, dict) or set(inputs) != {"training", THRESHOLD_GROUP} \
            or any(not HEX.match(str(value)) for value in inputs.values()):
        raise DomainError(f"{where} does not name the inputs of its fit and of its threshold by their hashes")
    # A row of the executed stage cites the backend that produced the estimate it reads.
    producer = row["producer"]
    if EXECUTED_STAGE in (row["trained_on"], row["tested_on"]):
        if not isinstance(producer, dict) or not _text(producer.get("backend")) or not _text(producer.get("path")) \
                or not isinstance(producer.get("steps"), list) or not producer["steps"]:
            raise DomainError(f"{where} reads {EXECUTED_STAGE} and does not name the backend that produced it, with its "
                              "executed path and its chain of steps: the estimate exists only where the receiver "
                              "executed")
    check_predictor(row["predictor"], where)
    point = row["operating_point"]
    if not isinstance(point, dict) or point.get("group") != THRESHOLD_GROUP or not isinstance(point.get("target"), float):
        raise DomainError(f"{where} states no operating point on the {THRESHOLD_GROUP} negatives of its arm")
    seeds = row["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise DomainError(f"{where} holds no seed")
    seen = set()
    for item in seeds:
        if item.get("seed") in seen:
            raise DomainError(f"{where} holds the seed {item.get('seed')} twice")
        seen.add(item.get("seed"))
        if not HEX.match(str(item.get("artifact_sha256"))):
            raise DomainError(f"{where} names an artifact without its hash")
        check_threshold(item.get("threshold"), where)
        if item["threshold"]["target_false_alarm"] != point["target"]:
            raise DomainError(f"{where} holds a threshold at the target {item['threshold']['target_false_alarm']}, and "
                              f"its operating point is {point['target']}")
    if not isinstance(row["cells"], list) or not isinstance(row["runs"], list) or not row["runs"]:
        raise DomainError(f"{where} names the cells of the cell list it realizes and the runs behind it")
    return row


def check_pair(first, second, family, records=None):
    """One pair of rows of a family: the same inputs, the same budget, seeds and rule, and one factor between them.

    family is F1 or F2. A row of F1 is a diagonal cell of the matrix, and a pair of F1 differs in
    the stage alone. A pair of F2 is two rows that are tested on the executed stage and differ in
    the stage they were fitted on alone. A row names the inputs of each group by hash, and
    records maps a hash to its domain-inputs/v1 record, so that a refusal names the episode and
    what differs in it. Returns the key the pair varies.
    """
    if family not in FAMILIES:
        raise DomainError(f"{family!r} is no family of this step: " + ", ".join(FAMILIES))
    for row in (first, second):
        check_row(row)
    names = f"the rows {first['id']} and {second['id']}"
    for name in ("cell", "chain", "support", "set", "group"):
        if first[name] != second[name]:
            raise DomainError(f"{names} differ in {name}, {first[name]!r} and {second[name]!r}: a comparison changes one "
                              f"axis, and the family {family} varies {FAMILIES[family]} (rule 4)")
    if first["support"] != PAIRED_SUPPORT:
        raise DomainError(f"{names} are on the support {first['support']}: the arms of a pair read the pilot support")
    if first["inputs"] != second["inputs"]:
        for group in sorted(first["inputs"]):
            mine, theirs = first["inputs"][group], second["inputs"][group]
            if mine != theirs and mine in (records or {}) and theirs in (records or {}):
                check_inputs(records[mine], records[theirs])
        raise DomainError(f"{names} were not formed from the same inputs: a pair shares its channel, its grant and its "
                          "noise")
    if first["budget"] != second["budget"]:
        raise DomainError(f"{names} were fitted on different budgets: every stage of a comparison has one budget")
    if sorted(item["seed"] for item in first["seeds"]) != sorted(item["seed"] for item in second["seeds"]):
        raise DomainError(f"{names} were fitted on different seeds: every stage of a comparison has the same seeds")
    if first["operating_point"] != second["operating_point"]:
        raise DomainError(f"{names} are at different operating points: an arm at another target is not ranked beside "
                          "the others (rule 2)")
    if family == "F1":
        diagonal = first["trained_on"] == first["tested_on"] and second["trained_on"] == second["tested_on"]
        if not diagonal or first["trained_on"] == second["trained_on"]:
            raise DomainError(f"{names} are no pair of the family F1: each is a chain fitted and thresholded on the stage "
                              "it reads, and the two stages differ")
        return "stage"
    executed = first["tested_on"] == second["tested_on"] == EXECUTED_STAGE
    if not executed or first["trained_on"] == second["trained_on"] \
            or not {first["trained_on"], second["trained_on"]} <= set(TRAINING_DOMAINS):
        raise DomainError(f"{names} are no pair of the family F2: both are tested on {EXECUTED_STAGE}, and they differ in "
                          "the stage they were fitted on, one of " + ", ".join(TRAINING_DOMAINS))
    return "training_domain"


# ---------------------------------------------------------------- joins and coverage
def window_key(line):
    """What names a window across two arms: its set, its episode, its member and its period. Never a slot alone."""
    try:
        key = (line["set"], line["episode"], line["case"], line["period"])
    except (KeyError, TypeError):
        raise DomainError("a window is joined by its set, its episode, its member and its period: a line that names a "
                          "slot alone joins nothing, since two scene pairs hold the same slot numbers") from None
    if any(value is None for value in key):
        raise DomainError("a window is joined by its set, its episode, its member and its period, and one of them is "
                          "empty")
    return key


def join_windows(first, second):
    """The windows that two arms both hold, joined by window key. Returns [(key, line of first, line of second)].

    Two windows of one arm under one key are refused: they are of two scene pairs or of two
    runs, and they never merge.
    """
    held = []
    for lines in (first, second):
        found = {}
        for line in lines:
            key = window_key(line)
            if key in found:
                raise DomainError(f"two windows of one arm carry the key {key}: rows of two scene pairs never merge")
            found[key] = line
        held.append(found)
    return [(key, held[0][key], held[1][key]) for key in sorted(held[0]) if key in held[1]]


def coverage(first, second, expected):
    """How much of a comparison is paired: the windows that both arms scored, of those the set holds.

    first and second are the scored windows of two arms, and expected the window keys that the
    set holds for the group. A window that one arm alone scored is counted for that arm and is in
    no difference.
    """
    wanted = {tuple(key) for key in expected}
    joined = join_windows(first, second)
    foreign = [key for key, _, _ in joined if key not in wanted]
    if foreign:
        raise DomainError(f"the window {foreign[0]} was scored and is no window of the set for the group read")
    mine, theirs = {window_key(line) for line in first}, {window_key(line) for line in second}
    total = len(wanted)
    return {"paired": len(joined), "of": total, "fraction": len(joined) / total if total else None,
            "first_only": len(mine - theirs), "second_only": len(theirs - mine),
            "neither": len(wanted - mine - theirs)}


# ---------------------------------------------------------------- the matrix and its pairs
def summary_of(seeds):
    """What the seeds of a row say together: the median and the spread of each count, never one score."""
    def spread(values):
        values = sorted(value for value in values if value is not None)
        if not values:
            return None
        return {"least": values[0], "median": values[len(values) // 2], "most": values[-1], "seeds": len(values)}
    return {"detected": spread([item["detection"]["target_present"]["detected"] for item in seeds]),
            "of": seeds[0]["detection"]["target_present"]["of"],
            "alerts": spread([item["detection"]["target_absent"]["alerts"] for item in seeds]),
            "negatives": seeds[0]["detection"]["target_absent"]["of"],
            "area_under_curve": spread([item["detection"]["area_under_curve"] for item in seeds]),
            "position_error_mean_m": spread([(item.get("position") or {}).get("mean_m") for item in seeds])}


def pairs_of(rows, records=None):
    """Every pair of the two families among the rows of one matrix, checked: [(family, row, control, key)].

    The control of a family is its executed row: the chain fitted on and tested on o3_executed.
    """
    made = []
    by_place = {}
    for row in rows:
        by_place[(row["cell"], row["chain"], row["support"], row["trained_on"], row["tested_on"])] = row
    for (cell, chain, support, trained, tested), row in sorted(by_place.items()):
        if support != PAIRED_SUPPORT:
            continue
        control = by_place.get((cell, chain, support, EXECUTED_STAGE, EXECUTED_STAGE))
        if control is None or row is control:
            continue
        if trained == tested:
            made.append(("F1", row["id"], control["id"], check_pair(row, control, "F1", records)))
        elif tested == EXECUTED_STAGE and trained in TRAINING_DOMAINS and CHAINS[chain]["seeded"]:
            made.append(("F2", row["id"], control["id"], check_pair(row, control, "F2", records)))
    return made


def check_matrix(record):
    """The stage matrix of a run: every row, the wholeness of each matrix and every pair. Returns its counts."""
    if not isinstance(record, dict) or record.get("schema") != MATRIX_SCHEMA or not isinstance(record.get("rows"), list):
        raise DomainError(f"the record is no {MATRIX_SCHEMA} object with its rows")
    rows = [check_row(row) for row in record["rows"]]
    if len({row["id"] for row in rows}) != len(rows):
        raise DomainError("a row is in the matrix twice")
    whole = {}
    for row in rows:
        if row["support"] == PAIRED_SUPPORT:
            whole.setdefault((row["cell"], row["chain"]), set()).add((row["trained_on"], row["tested_on"]))
    wanted = {(trained, tested) for trained in STAGES for tested in STAGES}
    for (cell, chain), found in sorted(whole.items()):
        absent = sorted(wanted - found)
        if absent:
            raise DomainError(f"the matrix of {chain} at {cell} is not whole: it lacks the chain fitted on {absent[0][0]} "
                              f"and tested on {absent[0][1]}, and {len(absent) - 1} more")
    pairs = pairs_of(rows, record.get("inputs"))
    return {"rows": len(rows), "matrices": len(whole), "pairs": len(pairs),
            "by_role": {role: sum(row["role"] == role for row in rows) for role in ROLES},
            "by_family": {family: sum(1 for item in pairs if item[0] == family) for family in FAMILIES},
            "cells_realized": sorted({name for row in rows for name in row["cells"]})}


# ---------------------------------------------------------------- the registry of the artifacts
def check_registry(record):
    """model-registry/v1: every artifact with its seed, its threshold and, where one was built, its engine, by hash."""
    if not isinstance(record, dict) or record.get("schema") != REGISTRY_SCHEMA or not isinstance(record.get("artifacts"), list):
        raise DomainError(f"the record is no {REGISTRY_SCHEMA} object with its artifacts")
    seen, engines = set(), 0
    for item in record["artifacts"]:
        where = f"the artifact {item.get('id')!r}"
        for name in ("id", "cell", "chain", "trained_on", "support", "seed", "artifact_sha256", "threshold", "budget_sha256",
                     "samples", "settings_sha256", "directory"):
            if name not in item:
                raise DomainError(f"{where} lacks the field {name}")
        check_arm(item["trained_on"], item["support"])
        if item["id"] in seen or not HEX.match(str(item["artifact_sha256"])):
            raise DomainError(f"{where} is in the registry twice or names no hash")
        seen.add(item["id"])
        check_threshold(dict(item["threshold"], group=item["threshold"].get("group", THRESHOLD_GROUP)), where)
        engine = item.get("engine")
        if engine is not None:
            engines += 1
            if item["support"] != DEPLOYED_SUPPORT:
                raise DomainError(f"{where} carries an engine and is no deployed entry: the native core ingests the "
                                  "receiver's estimate on every subcarrier")
            for name in ("sha256", "onnx_sha256", "library", "device", "precision"):
                if name not in engine:
                    raise DomainError(f"the engine of {where} lacks the field {name}")
            if not HEX.match(str(engine["sha256"])) or engine.get("artifact_sha256") != item["artifact_sha256"]:
                raise DomainError(f"the engine of {where} names another artifact or no hash")
    return {"artifacts": len(seen), "engines": engines,
            "by_cell": {cell: sum(item["cell"] == cell for item in record["artifacts"]) for cell in CELL_SHORT}}


# ---------------------------------------------------------------- the declared study
def check_study(study):
    """The declared configuration of the step, experiments/infocom_ws/matrix/matrix.json: a ws-stage-matrix/v1 object."""
    needed = ("schema", "index", "selector", "families", "cells", "chains", "seeds", "seed_of_record", "budget",
              "operating_point", "tolerance", "export", "replay", "probe", "readings")
    if not isinstance(study, dict) or study.get("schema") != STUDY_SCHEMA or study.get("index") != INDEX:
        raise DomainError(f"the study is no {STUDY_SCHEMA} object of {INDEX}")
    missing = [name for name in needed if name not in study]
    if missing or set(study) - set(needed) - {"note"}:
        raise DomainError("the study " + (f"lacks the field {missing[0]}" if missing else "holds a field it does not define"))
    cells = study["cells"]
    if not isinstance(cells, dict) or tuple(cells) != tuple(CELL_SHORT):
        raise DomainError("the study names both cells, in order: " + ", ".join(CELL_SHORT))
    for name, entry in cells.items():
        if not isinstance(entry, dict) or set(entry) != {"set", "config"} or not _text(entry["set"]):
            raise DomainError(f"cells.{name} names its set and the configuration of that set")
    if tuple(study["chains"]) != tuple(CHAINS):
        raise DomainError("the study names the two chains of the demonstration, in order: " + ", ".join(CHAINS))
    seeds = study["seeds"]
    if not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3 \
            or any(type(seed) is not int or not 0 <= seed < 2 ** 31 for seed in seeds):
        raise DomainError("the study declares three different seeds: the same three for every stage of a comparison")
    if study["seed_of_record"] not in seeds:
        raise DomainError("the seed of record, whose deployed artifact is exported, is one of the three")
    point = study["operating_point"]
    if not isinstance(point, dict) or point.get("target") != ws.FALSE_ALARM_TARGET \
            or point.get("expected_alerts") != ws.EXPECTED_ALERTS or point.get("group") != THRESHOLD_GROUP:
        raise DomainError(f"the operating point of the study is rule 2: the target {ws.FALSE_ALARM_TARGET} with "
                          f"{ws.EXPECTED_ALERTS} expected alerts on {THRESHOLD_GROUP} negatives")
    budget = study["budget"]
    if not isinstance(budget, dict) or set(budget) != set(CHAINS):
        raise DomainError("the budget is declared per chain, once for every stage")
    tolerance = study["tolerance"]
    if not isinstance(tolerance, dict) or set(tolerance) != {"o1_o2", "diagonal_logit"} \
            or set(tolerance["o1_o2"]) != {"absolute", "relative"} \
            or any(type(value) not in (int, float) or value < 0 for value in tolerance["o1_o2"].values()):
        raise DomainError("the study declares the tolerance of the control, o1_grid against o2_pilot_ls, and of a "
                          "frozen threshold against the one computed again")
    probe = study["probe"]
    if not isinstance(probe, dict) or set(probe) != {"entries", "entries_per_run", "epochs", "min_per_class"} \
            or set(probe["entries"]) != set(ws.OPEN_GROUPS) \
            or any(type(value) is not int or value < 1 for value in probe["entries"].values()):
        raise DomainError("the quick check of the study names the entries it takes of each open group, the entries of "
                          "a run, its epochs and the least count per class")
    if not isinstance(study["readings"], list) or any(not _text(item) for item in study["readings"]):
        raise DomainError("the study lists the readings of its card that the owner confirms, as text")
    return study


def budget_sha256(study, chain):
    """The hash by which every artifact of a chain names the one budget it was fitted on."""
    return sha256_of({"chain": chain, "budget": study["budget"][chain], "seeds": study["seeds"] if CHAINS[chain]["seeded"]
                      else None})


def check(action, *errors):
    """The message of a refusal, or None where the action is not refused. For a seeded fault."""
    try:
        action()
    except (errors or (DomainError, WorkshopError)) as error:
        return str(error)
    return None
