"""The controls of the stage matrix: their study, their rows, their pairs and their floors (implementation index I-06.5, selector domain_matrix).

A half step behind I-06. It corrects the rows of the delay-Doppler chain, which I-06 built on a
window that holds no motion, and it measures what I-06 left unmeasured. Three families of rows:

  F1    the delay-Doppler chain with the window mean removed on the window of record, eight TDD
        periods with every DM-RS symbol: fitted on o1_grid, o2_pilot_ls and o3_executed, with the
        executed stage as the control. On o0_reference nothing is fitted: a target-absent window
        of the stored channel holds no moving power, and the row of that stage is an oracle row
  F13   the observation time: the same chain on windows of 1, 2, 4 and 8 periods and on the
        window of the demonstration, each row with the acquisition time of its window. The
        entries differ in their count of windows, so they are compared at one target that all of
        them resolve, 5 alerts of 144 target-absent windows, counted in exact arithmetic
  F14   the detector on one window and one background: the cuSense-like CNN beside statistics on
        its own input that fit no model, each with the CNN of its arm as the control

A row is a domain-row/v1 row of ocudu_cuda_isac.evaluation.domain_matrix with three fields more:
the acquisition time of its window, the background it was given, and its counts by noise level
and clutter state. What this module refuses, each with the row and the rule: a pair of F13 whose
arms differ in their stage; a pair of F14 whose arms differ in their window, in their
calibration windows or in their operating point; a background that names the clutter state of a
window it scores; a row under its floor that is offered as an arm of a pair; a threshold chosen
on anything but validation negatives; a row that reads a group the protocol does not open.

Two chains are ranked only where they read the same information (rule 13 of the study): no pair
of this module joins the delay-Doppler chain with the CNN or with a statistic on its input.

Nothing here starts a process, reads a clock or imports NumPy. Standard library only. ASCII only.
"""

from fractions import Fraction
import math
import random
import re

from . import domain_matrix as dm
from . import workshop as ws
from .domain_matrix import DomainError

STUDY_SCHEMA = "ws-stage-controls/v1"
CONTROLS_SCHEMA = "stage-controls/v1"
REGISTRY_SCHEMA = "controls-registry/v1"
FIDELITY_SCHEMA = "stage-fidelity/v1"
SPREAD_SCHEMA = "fit-spread/v1"
POSITION_SCHEMA = "position-controls/v1"
INDEX, SELECTOR, SOURCE_INDEX = "I-06.5", dm.SELECTOR, dm.INDEX
# The entries of the family F13, by the tag of a file name and a row, with the entry of the registry axis
# window_periods. p8 is the window of record. p8s1 is the window of the demonstration as Sprint 3.4 accepted
# it: eight periods of one DM-RS symbol of one uplink slot.
ENTRIES = {"p1": "1", "p2": "2", "p4": "4", "p8": "8", "p8s1": "8_one_symbol"}
RECORD_ENTRY = "p8"
DEMONSTRATION_ENTRY = "p8s1"
ONE_PERIOD = "p1"
FITTED = ("o1_grid", "o2_pilot_ls", "o3_executed")
ORACLE = dm.TRUTH_STAGE
PLANNED_STAGES = ("o2_pilot_ls", "o3_executed")  # the stages whose rows of F13 are planned cells
STATISTICS = ("template_energy", "template_energy_nearest", "template_delay")
DETECTORS = ("cusense_like",) + STATISTICS
DETECTOR_SHORT = {"cusense_like": "cnn", "template_energy": "template_energy",
                  "template_energy_nearest": "template_energy_nearest", "template_delay": "template_delay"}
CONTROL_CHAIN = "template_control"
CHAINS = ("delay_doppler", "cusense_like", CONTROL_CHAIN)
CONTROL_ARMS = ("o2", "o3", "o3-deployed")
ARM_STAGE = {"o0": "o0_reference", "o1": "o1_grid", "o2": "o2_pilot_ls", "o3": "o3_executed",
             "o3-deployed": "o3_executed"}
ROLES = ("F1", "F13", "F14", "exploratory", "oracle")
FAMILIES = {"F1": "stage", "F13": "window_periods", "F14": "detector"}
ROW_EXTRA = ("acquisition", "background", "by_condition")
BACKGROUNDS = ("none", "template")
TEMPLATE_SETS = {"template_energy": "pooled", "template_energy_nearest": "per_clutter_state",
                 "template_delay": "per_clutter_state", "cusense_like": "pooled"}
FLOOR_KINDS = ("arm_of_a_pair", "reported")
QUIET = "quiet"
HEX = dm.HEX
NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _count(value):
    return isinstance(value, int) and not isinstance(value, bool)


# ---------------------------------------------------------------- the declared study
def check_study(study):
    """The declared configuration of the half step, experiments/infocom_ws/matrix/controls.json."""
    needed = ("schema", "index", "selector", "families", "job_of", "windows", "window_of_record", "static", "fitted_stages",
              "oracle_stage", "targets", "control", "position", "floors", "spread", "tolerance", "probe", "readings")
    if not isinstance(study, dict) or study.get("schema") != STUDY_SCHEMA or study.get("index") != INDEX:
        raise DomainError(f"the study is no {STUDY_SCHEMA} object of {INDEX}")
    missing = [name for name in needed if name not in study]
    if missing or set(study) - set(needed) - {"note"}:
        raise DomainError("the study " + (f"lacks the field {missing[0]}" if missing else "holds a field it does not define"))
    if study["selector"] != SELECTOR or study["families"] != list(FAMILIES):
        raise DomainError(f"the study is of the selector {SELECTOR} and of the families " + ", ".join(FAMILIES))
    job = study["job_of"]
    if not isinstance(job, dict) or set(job) != {"index", "study", "study_sha256", "plan_sha256_16", "run", "host"} \
            or job["index"] != SOURCE_INDEX or not HEX.match(str(job["study_sha256"])) \
            or not re.fullmatch(r"[0-9a-f]{16}", str(job["plan_sha256_16"])) or not _text(job["study"]):
        raise DomainError(f"job_of names the accepted job of {SOURCE_INDEX}: its study with its hash, the first 16 digits "
                          "of the hash of its plan, the run that accepted it and its host")
    windows = study["windows"]
    if not isinstance(windows, dict) or tuple(windows) != tuple(ENTRIES):
        raise DomainError("the study declares the windows of F13 in order: " + ", ".join(ENTRIES))
    for tag, window in windows.items():
        if not isinstance(window, dict) or set(window) != {"entry", "periods", "slots", "reference_symbols", "doppler",
                                                           "doppler_grid"} \
                or window["entry"] != ENTRIES[tag] or not _count(window["periods"]) or window["periods"] < 1 \
                or window["slots"] not in ("every", "first") or window["reference_symbols"] not in ("every", "first") \
                or window["doppler"] not in ("ndft", "fft"):
            raise DomainError(f"windows.{tag} names its entry {ENTRIES[tag]!r}, its periods, the slots and the reference "
                              "symbols it reads, every or first, and its Doppler step")
        grid = window["doppler_grid"]
        if window["doppler"] == "fft":
            if grid is not None or (window["slots"], window["reference_symbols"]) != ("first", "first"):
                raise DomainError(f"windows.{tag}: the step fft reads one symbol of one slot and has the grid of its window")
        elif not isinstance(grid, dict) or set(grid) != {"bins", "step_hz"} or not _count(grid["bins"]) or grid["bins"] < 2 \
                or type(grid["step_hz"]) not in (int, float) or not grid["step_hz"] > 0:
            raise DomainError(f"windows.{tag}: the step ndft declares its Doppler grid, bins and step_hz")
    if study["window_of_record"] != RECORD_ENTRY or windows[RECORD_ENTRY]["periods"] != 8 \
            or windows[ONE_PERIOD]["periods"] != 1 or study["static"] != "window_mean":
        raise DomainError(f"the window of record is {RECORD_ENTRY}, eight periods, the entry {ONE_PERIOD} is one period, and "
                          "the static step is window_mean")
    if study["fitted_stages"] != list(FITTED) or study["oracle_stage"] != ORACLE:
        raise DomainError("the delay-Doppler chain is fitted on " + ", ".join(FITTED) + f", and {ORACLE} is an oracle row")
    targets = study["targets"]
    if not isinstance(targets, dict) or set(targets) != {"rule_2", "common"} \
            or targets["rule_2"] != {"target": ws.FALSE_ALARM_TARGET, "expected_alerts": ws.EXPECTED_ALERTS} \
            or set(targets["common"]) != {"alerts", "of"} or not _count(targets["common"]["alerts"]) \
            or not _count(targets["common"]["of"]) or not 0 < targets["common"]["alerts"] < targets["common"]["of"]:
        raise DomainError("the study declares two targets: that of rule 2, and a common one as alerts of a count of "
                          "target-absent windows")
    control = study["control"]
    if not isinstance(control, dict) or set(control) != {"statistics", "delay_bound_ns", "arms", "same_bytes", "template"} \
            or control["statistics"] != list(STATISTICS) or control["arms"] != list(CONTROL_ARMS) \
            or type(control["delay_bound_ns"]) not in (int, float) or not control["delay_bound_ns"] > 0 \
            or control["same_bytes"] != {"o1": "o2"}:
        raise DomainError("the control declares its statistics, " + ", ".join(STATISTICS) + ", their delay bound in ns, "
                          "the arms " + ", ".join(CONTROL_ARMS) + " and the arm that holds the bytes of another")
    position = study["position"]
    if not isinstance(position, dict) or set(position) != {"within_m", "smoothing", "predictors"} \
            or not isinstance(position["within_m"], list) or not position["within_m"] \
            or any(type(value) not in (int, float) or not value > 0 for value in position["within_m"]):
        raise DomainError("the position declares the distances of its shares in metres, its smoothing and its predictors")
    floors = study["floors"]
    if not isinstance(floors, dict) or set(floors) != {"statistic", "group", "value", "arms", "reported"} \
            or floors["statistic"] != "area_under_curve" or floors["group"] != dm.THRESHOLD_GROUP \
            or type(floors["value"]) not in (int, float) or not 0.5 < floors["value"] < 1:
        raise DomainError("the floors are an area under the curve on validation windows, above 0.5 and below 1, with the "
                          "rows it holds as arms of a pair and the rows it is reported for")
    spread = study["spread"]
    if not isinstance(spread, dict) or set(spread) != {"fits", "tested"} or spread["fits"] != ["o1", "o2"]:
        raise DomainError("the spread of a fit is read between the fits on o1 and on o2, whose tensors are equal")
    tolerance = study["tolerance"]
    if not isinstance(tolerance, dict) or set(tolerance) != {"diagonal_logit", "map_logit"} \
            or any(type(value) not in (int, float) or value < 0 for value in tolerance.values()):
        raise DomainError("the study declares the tolerance of a frozen threshold against the one computed again and of "
                          "a logit formed again with its map")
    probe = study["probe"]
    if not isinstance(probe, dict) or set(probe) != {"min_per_class"} or not _count(probe["min_per_class"]) \
            or probe["min_per_class"] < 1:
        raise DomainError("the quick check of the study names the least count per class of a fit")
    if not isinstance(study["readings"], list) or any(not _text(item) for item in study["readings"]):
        raise DomainError("the study lists the readings of its card that the owner confirms, as text")
    return study


# ---------------------------------------------------------------- operating points in exact arithmetic
def common_allowed(negatives, common):
    """The alerts that the common target allows among some target-absent windows: floor(alerts * negatives / of).

    Integers only. 5 of 144 allows 5, 10, 20 and 40 among 144, 288, 576 and 1,152.
    """
    if not _count(negatives) or negatives < 0:
        raise DomainError("a count of target-absent windows is a whole number")
    return (common["alerts"] * negatives) // common["of"]


def rule_point(negatives, quick=False):
    """What a count of validation negatives resolves by rule 2, with the alerts it allows in exact arithmetic.

    A quick check reads a few entries. Where its negatives resolve no target, the point of a
    quick check allows no alert and says so; outside a quick check that is refused.
    """
    point = ws.operating_point(negatives)
    if point["resolved_target"] is None:
        if not quick:
            raise DomainError(f"{negatives} eligible validation negatives resolve no false-alarm target: the rule needs "
                              f"{point['expected_alerts']} expected alerts")
        return {"group": dm.THRESHOLD_GROUP, "target": 0.0, "negatives": negatives, "needed": point["needed"],
                "ranked_at_target": False, "allowed": 0, "resolved": False}
    target = Fraction(str(point["target"])) if point["meets"] else Fraction(point["expected_alerts"], negatives)
    return {"group": dm.THRESHOLD_GROUP, "target": float(target), "negatives": negatives, "needed": point["needed"],
            "ranked_at_target": point["ranked_at_target"], "allowed": math.floor(target * negatives), "resolved": True}


def operating_point(negatives, common, quick=False):
    """The operating point of a row: that of rule 2, and the common target beside it."""
    point = rule_point(negatives, quick)
    point["common"] = {"alerts": common["alerts"], "of": common["of"], "allowed": common_allowed(negatives, common)}
    return point


def threshold_at(scores, labels, allowed, target):
    """The threshold of one arm that lets a given count of its validation negatives through.

    The threshold is the score of the negative that ranks allowed + 1 from the top, as Sprint
    3.4 fixed it; allowed is a count and no product of a float. A positive is never read.
    Returns the record that a row carries, in the fields of domain_matrix.threshold_of.
    """
    if len(scores) != len(labels):
        raise DomainError("a threshold needs one score and one label per window")
    if not _count(allowed) or allowed < 0:
        raise DomainError("the alerts that a target allows are a whole number")
    negatives = sorted((float(score) for score, label in zip(scores, labels) if label == 0), reverse=True)
    if not negatives:
        raise DomainError("a threshold is frozen on target-absent validation windows, and there is none")
    logit = negatives[min(allowed, len(negatives) - 1)]
    return {"logit": logit, "target_false_alarm": float(target), "negatives": len(negatives), "allowed": allowed,
            "exceeding": sum(value > logit for value in negatives), "group": dm.THRESHOLD_GROUP,
            "rule": "the threshold is the score of the validation negative that ranks allowed + 1 from the top; allowed "
                    "is counted in exact arithmetic"}


def seed_entry(seed, artifact_sha256, scores, labels, point, expected, frozen=None, errors=None):
    """What one seed of a row states: its threshold and its decisions at both targets of its operating point."""
    threshold = threshold_at(scores, labels, point["allowed"], point["target"])
    common = point["common"]
    level = threshold_at(scores, labels, common["allowed"], Fraction(common["alerts"], common["of"]))
    made = {"seed": seed, "artifact_sha256": artifact_sha256, "threshold": threshold,
            "detection": dm.detection(scores, labels, threshold, expected),
            "common": {"threshold": level, "detection": dm.detection(scores, labels, level, expected)},
            "position": errors}
    if frozen is not None:
        made["frozen_logit"] = float(frozen)
        made["frozen_minus_recomputed"] = float(frozen) - threshold["logit"]
    return made


# ---------------------------------------------------------------- counts by condition
def conditions_of(table):
    """The noise level and the clutter state of every pair of a split table: {pair: {"snr_db", "clutter"}}."""
    made = {}
    for row in table["episodes"]:
        condition = row.get("condition") or {}
        made[row["episode_id"]] = {"clutter": str(condition.get("clutter", "none")),
                                   "snr_db": condition.get("snr_db", row.get("snr_db"))}
    return made


def by_condition(scores, labels, pairs, conditions, level):
    """The decisions of one arm at one threshold, by noise level and by clutter state.

    Each tally is [detected, target-present, alerts, target-absent]. A window whose score is None
    has none and is counted in its denominator alone.
    """
    made = {"all": [0, 0, 0, 0], "snr_db": {}, "clutter": {}}
    for score, label, pair in zip(scores, labels, pairs):
        condition = conditions.get(pair) or {"snr_db": None, "clutter": "unknown"}
        for tally in (made["all"], made["snr_db"].setdefault(str(condition["snr_db"]), [0, 0, 0, 0]),
                      made["clutter"].setdefault(str(condition["clutter"]), [0, 0, 0, 0])):
            tally[1 if label else 3] += 1
            if score is not None and score > level:
                tally[0 if label else 2] += 1
    for name in ("snr_db", "clutter"):
        made[name] = dict(sorted(made[name].items()))
    return made


# ---------------------------------------------------------------- rows
def row_id(short, chain, tag, trained, tested, support=dm.PAIRED_SUPPORT, statistic=None, oracle=False):
    """The identifier of a row of this step."""
    if chain == "delay_doppler":
        if oracle:
            return f"{short}-dd-{tag}-oracle-{dm.SHORT[tested]}"
        return f"{short}-dd-{tag}-{dm.SHORT[trained]}-on-{dm.SHORT[tested]}"
    detector = "cusense_like" if chain == "cusense_like" else statistic
    return f"{short}-f14-{DETECTOR_SHORT[detector]}-{dm.arm_name(tested, support)}"


def role_of(chain, tag, trained, tested, oracle=False):
    """Which family a row of this step belongs to."""
    if chain not in CHAINS or tag not in ENTRIES:
        raise DomainError(f"the chain {chain!r} or the window {tag!r} is not of this step")
    if chain != "delay_doppler":
        return "F14"
    if oracle:
        return "oracle"
    if trained == tested:
        return "F1" if tag == RECORD_ENTRY else "F13"
    return "exploratory"


def cell_ids(cell, chain, tag, trained, tested, support=dm.PAIRED_SUPPORT, statistic=None, oracle=False):
    """The planned cells of the cell list that a row of this step realizes, by their identifiers."""
    if cell not in dm.CELL_SHORT:
        raise DomainError(f"the cell {cell!r} is not of this step")
    short, found = dm.CELL_SHORT[cell], []
    if chain == "delay_doppler":
        if oracle:
            return [f"f1-{short}-dd-{dm.SHORT[tested]}"] if tag == RECORD_ENTRY else []
        if trained != tested:
            return []
        if tag == RECORD_ENTRY:
            found.append(f"f1-{short}-dd-{dm.SHORT[trained]}")
            if trained == "o2_pilot_ls":
                found.append(f"f3-{short}-pusch_dmrs")
        if trained in PLANNED_STAGES:
            found.append(f"f13-{short}-{tag}-{dm.SHORT[trained]}")
        return found
    detector = "cusense_like" if chain == "cusense_like" else statistic
    return [f"f14-{short}-{DETECTOR_SHORT[detector]}-{dm.arm_name(tested, support)}"]


def realized_cells():
    """Every planned cell that a row of this step realizes at both cells: {id: what realizes it}."""
    found = {}
    for cell in dm.CELL_SHORT:
        for tag in ENTRIES:
            for stage in FITTED:
                for name in cell_ids(cell, "delay_doppler", tag, stage, stage):
                    found[name] = (cell, "delay_doppler", tag, stage)
            for name in cell_ids(cell, "delay_doppler", tag, ORACLE, ORACLE, oracle=True):
                found[name] = (cell, "delay_doppler", tag, ORACLE)
        for arm in CONTROL_ARMS:
            support = dm.DEPLOYED_SUPPORT if arm.endswith("-deployed") else dm.PAIRED_SUPPORT
            for detector in DETECTORS:
                chain = "cusense_like" if detector == "cusense_like" else CONTROL_CHAIN
                for name in cell_ids(cell, chain, ONE_PERIOD, ARM_STAGE[arm], ARM_STAGE[arm], support, detector):
                    found[name] = (cell, chain, detector, arm)
    return found


def replaced_cells():
    """The planned cells that the matrix of I-06 realized and whose rows this step replaces: those of its delay-Doppler chain."""
    found = set()
    for cell in dm.CELL_SHORT:
        for stage in dm.STAGES:
            found.update(dm.cell_ids(cell, "delay_doppler", stage, stage))
    return found


def acquisition_record(tag, entry, periods, samples, acquisition_us, windows_per_member):
    """The acquisition of a window: from its first sample to the end of its last."""
    return {"tag": tag, "entry": entry, "periods": periods, "samples": samples, "window_ms": acquisition_us / 1000.0,
            "windows_per_member": windows_per_member,
            "what": "from the first sample of the window to the end of its last, by the sample times of its records"}


def background_record(entry, templates=0, sets=None, calibration=None, states_from=None, what=None):
    """The background that a row was given.

    entry is none for a chain that reads motion and template for one that reads a template of
    the room without a target. calibration names the target-absent training windows a template
    was fitted on, by the hash of their sample file. states_from says where the clutter state
    behind each template was taken from: the training group, or nowhere.
    """
    return {"entry": entry, "templates": templates, "set": sets, "calibration": calibration, "states_from": states_from,
            "what": what}


def check_background(background, where="a row"):
    """Refuse a background that was not fitted on target-absent training windows, or that reads the state of a window it scores."""
    if not isinstance(background, dict) or background.get("entry") not in BACKGROUNDS \
            or not _count(background.get("templates")):
        raise DomainError(f"{where} states the background it was given: none or template, with the count of its templates")
    if background["entry"] == "none":
        if background["templates"] != 0 or background.get("calibration") is not None \
                or background.get("states_from") is not None:
            raise DomainError(f"{where} reads no background and names templates, calibration windows or clutter states")
        return background
    calibration = background.get("calibration")
    if not isinstance(calibration, dict) or calibration.get("group") != "training" or calibration.get("label") != 0 \
            or not HEX.match(str(calibration.get("sha256"))) or not _count(calibration.get("windows")) \
            or calibration["windows"] < 1:
        group = calibration.get("group") if isinstance(calibration, dict) else None
        label = calibration.get("label") if isinstance(calibration, dict) else None
        raise DomainError(f"the template of {where} was fitted on windows of the group {group!r} with the label {label!r}: "
                          "a template is fitted on target-absent training windows alone, named by the hash of their "
                          "sample file")
    if background["templates"] < 1 or background.get("set") not in ("pooled", "per_clutter_state"):
        raise DomainError(f"{where} names no template of its background")
    wanted = "training" if background["set"] == "per_clutter_state" else None
    if background.get("states_from") != wanted:
        raise DomainError(f"{where} takes the clutter state behind its templates from {background.get('states_from')!r}: "
                          "the state of a training entry is a label of its calibration, and the clutter state of a "
                          "validation or a held-out window is never an input")
    return background


def check_row(row):
    """One row of this step. Raises DomainError with the row and the rule."""
    where = f"the row {row.get('id')!r}" if isinstance(row, dict) else "a row"
    if not isinstance(row, dict) or row.get("schema") != dm.ROW_SCHEMA:
        raise DomainError(f"{where} is no {dm.ROW_SCHEMA} object")
    fields = dm.ROW_FIELDS + ROW_EXTRA
    missing = [name for name in fields if name not in row]
    unknown = sorted(set(row) - set(fields) - set(dm.ROW_OPTIONAL))
    if missing or unknown:
        raise DomainError(f"{where} " + (f"lacks the field {missing[0]}" if missing else
                                         f"holds the field {unknown[0]}, which its record does not define"))
    if row["chain"] not in CHAINS or row["cell"] not in dm.CELL_SHORT or row["role"] not in ROLES:
        raise DomainError(f"{where} names the chain {row['chain']!r} at the cell {row['cell']!r} under the role "
                          f"{row['role']!r}")
    dm.check_arm(row["trained_on"], row["support"])
    if row["tested_on"] not in dm.STAGES:
        raise DomainError(f"{where} is tested on {row['tested_on']!r}, which is no stage")
    if row["group"] not in ws.OPEN_GROUPS:
        raise DomainError(f"{where} reads the group {row['group']!r}: a build acceptance reads training and validation "
                          "entries, and held_out is read under the frozen protocol alone (rule 1)")
    inputs = row["inputs"]
    if not isinstance(inputs, dict) or set(inputs) != {"training", dm.THRESHOLD_GROUP} \
            or any(not HEX.match(str(value)) for value in inputs.values()):
        raise DomainError(f"{where} does not name the inputs of its fit and of its threshold by their hashes")
    acquisition = row["acquisition"]
    if not isinstance(acquisition, dict) or acquisition.get("tag") not in ENTRIES \
            or acquisition.get("entry") != ENTRIES[acquisition["tag"]] or not _count(acquisition.get("periods")) \
            or type(acquisition.get("window_ms")) not in (int, float) or not acquisition["window_ms"] > 0:
        raise DomainError(f"{where} does not state the acquisition time of its window: its entry, its periods and the "
                          "time from its first sample to the end of its last")
    tag, oracle = acquisition["tag"], row["role"] == "oracle"
    role = role_of(row["chain"], tag, row["trained_on"], row["tested_on"], oracle)
    if row["role"] != role:
        raise DomainError(f"{where} carries the role {row['role']!r}, and such a row of the chain {row['chain']} on the "
                          f"window {tag} is {role}")
    background = check_background(row["background"], where)
    if row["chain"] == "delay_doppler":
        if background["entry"] != "none" or row["support"] != dm.PAIRED_SUPPORT:
            raise DomainError(f"{where} is of the delay-Doppler chain: it reads motion on the pilot support and no template")
        stages = (ORACLE,) if oracle else FITTED
        if row["trained_on"] not in stages or row["tested_on"] not in stages:
            raise DomainError(f"{where}: " + ("an oracle row counts on " + ORACLE if oracle else
                                              "the delay-Doppler chain is fitted on " + ", ".join(FITTED)
                                              + f", and nothing is fitted on {ORACLE}"))
    else:
        if background["entry"] != "template" or tag != ONE_PERIOD or row["trained_on"] != row["tested_on"]:
            raise DomainError(f"{where} is a row of F14: the CNN or a statistic on one arm, on a window of one period and "
                              "with a template")
    producer = row["producer"]
    if dm.EXECUTED_STAGE in (row["trained_on"], row["tested_on"]):
        if not isinstance(producer, dict) or not _text(producer.get("backend")) or not _text(producer.get("path")) \
                or not isinstance(producer.get("steps"), list) or not producer["steps"]:
            raise DomainError(f"{where} reads {dm.EXECUTED_STAGE} and does not name the backend that produced it, with its "
                              "executed path and its chain of steps")
    predictor = dm.check_predictor(row["predictor"], where)
    statistic = predictor.get("statistic")
    if (row["chain"] == CONTROL_CHAIN) != (statistic in STATISTICS) or (statistic is not None and statistic not in STATISTICS):
        raise DomainError(f"{where}: a row of the chain {CONTROL_CHAIN} names its statistic, one of " + ", ".join(STATISTICS)
                          + ", and no other row names one")
    if row["chain"] != "delay_doppler":
        detector = "cusense_like" if row["chain"] == "cusense_like" else statistic
        if background["set"] != TEMPLATE_SETS[detector]:
            raise DomainError(f"{where}: {detector} reads the templates {TEMPLATE_SETS[detector]}, and the row names "
                              f"{background['set']!r}")
    seeds = row["seeds"]
    if not isinstance(seeds, list) or not seeds or not isinstance(row["by_condition"], list) \
            or len(row["by_condition"]) != len(seeds):
        raise DomainError(f"{where} holds no seed, or not its counts by noise level and clutter state for each of them")
    if not isinstance(row["cells"], list) or not isinstance(row["runs"], list) or not row["runs"]:
        raise DomainError(f"{where} names the cells of the cell list it realizes and the runs behind it")
    if oracle:
        if row["operating_point"] is not None or any(item.get("threshold") is not None for item in seeds) \
                or predictor["fields"]:
            raise DomainError(f"{where} is an oracle row: it counts the windows with moving power, and it has no fit, no "
                              "threshold and no operating point")
        return row
    point = row["operating_point"]
    if not isinstance(point, dict) or point.get("group") != dm.THRESHOLD_GROUP or not isinstance(point.get("target"), float) \
            or not _count(point.get("negatives")) or not _count(point.get("allowed")):
        raise DomainError(f"{where} states no operating point on the {dm.THRESHOLD_GROUP} negatives of its arm")
    common = point.get("common")
    if not isinstance(common, dict) or set(common) != {"alerts", "of", "allowed"} \
            or common["allowed"] != common_allowed(point["negatives"], common):
        raise DomainError(f"{where} does not state the common target beside its own, with the alerts it allows among its "
                          "validation negatives in exact arithmetic")
    seen = set()
    for item in seeds:
        if item.get("seed") in seen:
            raise DomainError(f"{where} holds the seed {item.get('seed')} twice")
        seen.add(item.get("seed"))
        if not HEX.match(str(item.get("artifact_sha256"))):
            raise DomainError(f"{where} names an artifact without its hash")
        for name, level, allowed in (("its own", item.get("threshold"), point["allowed"]),
                                     ("the common", (item.get("common") or {}).get("threshold"), common["allowed"])):
            dm.check_threshold(level, where)
            if level["negatives"] != point["negatives"] or level["allowed"] != allowed:
                raise DomainError(f"{where} holds a threshold at {name} target that allows {level['allowed']} of "
                                  f"{level['negatives']} negatives, and its operating point allows {allowed} of "
                                  f"{point['negatives']}")
    return row


def detector_of(row):
    """The entry of the factor of F14 that a row stands for."""
    return "cusense_like" if row["chain"] == "cusense_like" else row["predictor"].get("statistic")


def area_of(row):
    """The area under the curve of a row: the least of its seeds, or None for a row without scores."""
    values = [item["detection"]["area_under_curve"] for item in row["seeds"]
              if isinstance(item.get("detection"), dict) and item["detection"].get("area_under_curve") is not None]
    return min(values) if values else None


# ---------------------------------------------------------------- pairs
def check_pair(first, second, family, records=None, blocked=()):
    """One pair of rows of a family of this step: the same inputs, and one factor between them. Returns the key it varies.

    second is the control. records maps the hash of an input record to the record, so that a
    refusal names the episode and what differs in it. blocked lists the rows under their floor:
    such a row is an arm of no pair.
    """
    if family not in FAMILIES:
        raise DomainError(f"{family!r} is no family of this step: " + ", ".join(FAMILIES))
    for row in (first, second):
        check_row(row)
        if row["id"] in blocked:
            raise DomainError(f"the row {row['id']} is under its floor and is a blocked row: a chain that does not "
                              "function is an arm of no pair (rule 14)")
        if row["role"] == "oracle":
            raise DomainError(f"the row {row['id']} is an oracle row: it has no fit and no threshold, and is an arm of "
                              "no pair")
    names = f"the rows {first['id']} and {second['id']}"
    for name in ("cell", "set", "group"):
        if first[name] != second[name]:
            raise DomainError(f"{names} differ in {name}, {first[name]!r} and {second[name]!r}: a comparison changes one "
                              f"axis, and the family {family} varies {FAMILIES[family]} (rule 4)")
    if first["inputs"] != second["inputs"]:
        for group in sorted(first["inputs"]):
            mine, theirs = first["inputs"][group], second["inputs"][group]
            if mine != theirs and mine in (records or {}) and theirs in (records or {}):
                dm.check_inputs(records[mine], records[theirs])
        raise DomainError(f"{names} were not formed from the same inputs: a pair shares its channel, its grant and its "
                          "noise")
    mine, theirs = first["acquisition"], second["acquisition"]
    if family == "F14":
        chains = {first["chain"], second["chain"]}
        if second["chain"] != "cusense_like" or first["chain"] != CONTROL_CHAIN or chains & {"delay_doppler"}:
            raise DomainError(f"{names} are no pair of the family F14: a statistic on the input of the CNN, with the CNN "
                              "of that arm as its control. The delay-Doppler chain reads other information and is "
                              "ranked beside neither (rule 13)")
        if (first["support"], first["tested_on"]) != (second["support"], second["tested_on"]):
            raise DomainError(f"{names} are on two arms, {dm.arm_name(first['tested_on'], first['support'])} and "
                              f"{dm.arm_name(second['tested_on'], second['support'])}: a pair of F14 is on one arm")
        if (mine["tag"], mine["periods"], mine["window_ms"]) != (theirs["tag"], theirs["periods"], theirs["window_ms"]):
            raise DomainError(f"{names} read two windows, {mine['tag']} of {mine['window_ms']:.2f} ms and {theirs['tag']} "
                              f"of {theirs['window_ms']:.2f} ms: the arms of a pair of F14 read one window (rule 13)")
        if first["background"]["calibration"] != second["background"]["calibration"]:
            raise DomainError(f"{names} were given two sets of calibration windows: the arms of a pair of F14 read one "
                              "background, fitted on the same target-absent training windows (rule 13)")
        if first["operating_point"] != second["operating_point"]:
            raise DomainError(f"{names} are at different operating points: an arm at another target is not ranked beside "
                              "the others (rule 2)")
        return "detector"
    if first["chain"] != "delay_doppler" or second["chain"] != "delay_doppler":
        raise DomainError(f"{names} are no pair of the family {family}: its rows are those of the delay-Doppler chain")
    if first["budget"] != second["budget"]:
        raise DomainError(f"{names} were fitted on different budgets: every arm of a comparison has one budget")
    diagonal = first["trained_on"] == first["tested_on"] and second["trained_on"] == second["tested_on"]
    if family == "F1":
        if not diagonal or first["trained_on"] == second["trained_on"] \
                or (mine["tag"], theirs["tag"]) != (RECORD_ENTRY, RECORD_ENTRY):
            raise DomainError(f"{names} are no pair of the family F1: each is the chain fitted and thresholded on the "
                              f"stage it reads, on the window of record {RECORD_ENTRY}, and the two stages differ")
        if first["operating_point"] != second["operating_point"]:
            raise DomainError(f"{names} are at different operating points: an arm at another target is not ranked beside "
                              "the others (rule 2)")
        return "stage"
    if not diagonal or first["trained_on"] != second["trained_on"]:
        raise DomainError(f"{names} differ in their stage, {first['tested_on']} and {second['tested_on']}: a pair of F13 "
                          "varies the observation time on one stage")
    if mine["tag"] == theirs["tag"]:
        raise DomainError(f"{names} read one window, {mine['tag']}: a pair of F13 varies the observation time")
    a, b = first["operating_point"]["common"], second["operating_point"]["common"]
    if (a["alerts"], a["of"]) != (b["alerts"], b["of"]):
        raise DomainError(f"{names} do not state one common target: the entries of F13 differ in their count of windows "
                          "and are compared at the target that all of them resolve (rule 2)")
    return "window_periods"


def member_key(line):
    """What names a member of a pair across two windows: its set, its episode and its case."""
    try:
        key = (line["set"], line["episode"], line["case"])
    except (KeyError, TypeError):
        raise DomainError("a member is joined by its set, its episode and its case") from None
    if any(value is None for value in key):
        raise DomainError("a member is joined by its set, its episode and its case, and one of them is empty")
    return key


def member_coverage(first, second, expected):
    """How much of a comparison of F13 is paired: the members that both arms scored, of those the set holds.

    Two entries of F13 cut their members into different windows, so their arms are joined by
    member and a difference is resampled over episodes (rule 5).
    """
    wanted = {tuple(key) for key in expected}
    mine, theirs = {member_key(line) for line in first}, {member_key(line) for line in second}
    foreign = sorted((mine | theirs) - wanted)
    if foreign:
        raise DomainError(f"the member {foreign[0]} was scored and is no member of the set for the group read")
    both, total = mine & theirs, len(wanted)
    return {"unit": "member", "paired": len(both), "of": total, "fraction": len(both) / total if total else None,
            "first_only": len(mine - theirs), "second_only": len(theirs - mine), "neither": len(wanted - mine - theirs)}


def pairs_of(rows, records=None, blocked=()):
    """Every pair of the three families among the rows of one cell, checked: [(family, row, control, key)].

    The control of F1 is the row of the executed stage on the window of record, that of F13 the
    row of the window of record on the same stage, and that of F14 the CNN of the same arm. A
    row under its floor is in no pair.
    """
    made, dd, cnn = [], {}, {}
    for row in rows:
        if row["chain"] == "delay_doppler" and row["role"] != "oracle" and row["trained_on"] == row["tested_on"]:
            dd[(row["acquisition"]["tag"], row["trained_on"])] = row
        elif row["chain"] == "cusense_like":
            cnn[(row["tested_on"], row["support"])] = row
    for (tag, stage), row in sorted(dd.items()):
        if row["id"] in blocked:
            continue
        if tag == RECORD_ENTRY:
            control = dd.get((RECORD_ENTRY, dm.EXECUTED_STAGE))
            if control is not None and control is not row and control["id"] not in blocked:
                made.append(("F1", row["id"], control["id"], check_pair(row, control, "F1", records, blocked)))
        else:
            control = dd.get((RECORD_ENTRY, stage))
            if control is not None and control["id"] not in blocked:
                made.append(("F13", row["id"], control["id"], check_pair(row, control, "F13", records, blocked)))
    for row in sorted((row for row in rows if row["chain"] == CONTROL_CHAIN), key=lambda row: row["id"]):
        control = cnn.get((row["tested_on"], row["support"]))
        if control is not None and row["id"] not in blocked and control["id"] not in blocked:
            made.append(("F14", row["id"], control["id"], check_pair(row, control, "F14", records, blocked)))
    return made


# ---------------------------------------------------------------- floors
def floor_kind(row, floors):
    """Is the floor of the study a condition of this row, or a figure that is reported beside it? None for an oracle row.

    floors is the declaration of the study. A row of the CNN on its diagonal, a row of the
    delay-Doppler chain on a declared window and stage, and a row of a declared statistic are
    arms of a pair or the control of a family: the floor is a condition of them. The other
    entries of F13 and the other statistics are reported with their figure.
    """
    if row["role"] == "oracle":
        return None
    arms = floors["arms"]
    if row["chain"] == "cusense_like":
        return "arm_of_a_pair"
    if row["chain"] == CONTROL_CHAIN:
        return "arm_of_a_pair" if row["predictor"].get("statistic") in arms["statistics"] else "reported"
    held = arms["delay_doppler"]
    if row["trained_on"] == row["tested_on"] and row["acquisition"]["tag"] in held["windows"] \
            and row["trained_on"] in held["stages"]:
        return "arm_of_a_pair"
    return "reported"


def floors_of(rows, floors):
    """The floor of every row of a cell: [{row, kind, area_under_curve, floor, passes}]. An oracle row has none."""
    made = []
    for row in rows:
        kind = floor_kind(row, floors)
        if kind is None:
            continue
        area = area_of(row)
        made.append({"row": row["id"], "role": row["role"], "kind": kind, "area_under_curve": area,
                     "floor": floors["value"], "passes": area is not None and area >= floors["value"]})
    return made


def blocked_of(found):
    """The rows under a floor that is a condition of them: each is a blocked row with that reason."""
    return [{"row": item["row"], "reason": f"its area under the curve on validation windows is "
                                           f"{'unknown' if item['area_under_curve'] is None else format(item['area_under_curve'], '.4f')}"
                                           f", under the declared floor of {item['floor']:g}: the chain does not function "
                                           "on this arm (rule 14)"}
            for item in found if item["kind"] == "arm_of_a_pair" and not item["passes"]]


# ---------------------------------------------------------------- the spread of a fit
def paired_difference(first, second, seed, count, confidence=0.95):
    """The paired statistic of rule 5 between two arms: their difference in detection, resampled over episodes.

    first and second map an episode to (detected, target-present) of one arm. The statistic is
    the detected share of the first minus that of the second over the episodes that both hold,
    and its interval is the nearest-rank percentile interval of count resamples of the episodes
    with replacement, from the seed of the protocol.
    """
    episodes = sorted(set(first) & set(second))
    if not episodes:
        return {"episodes": 0, "difference": None, "interval": None, "excludes_zero": None, "seed": seed, "count": count}
    if not _count(count) or count < 1 or not 0 < confidence < 1:
        raise DomainError("a resampling takes a count of resamples and a confidence between 0 and 1")
    gaps = [first[name][0] - second[name][0] for name in episodes]
    sizes = [first[name][1] for name in episodes]
    if any(first[name][1] != second[name][1] for name in episodes) or not sum(sizes):
        raise DomainError("the two arms of a paired difference hold the same target-present windows of each episode")
    generator, drawn, total = random.Random(seed), [], len(episodes)
    for _ in range(count):
        chosen = [generator.randrange(total) for _ in range(total)]
        size = sum(sizes[index] for index in chosen)
        drawn.append(sum(gaps[index] for index in chosen) / size if size else 0.0)
    drawn.sort()
    tail = (1.0 - confidence) / 2.0
    low = drawn[min(count - 1, max(0, math.ceil(tail * count) - 1))]
    high = drawn[min(count - 1, max(0, math.ceil((1.0 - tail) * count) - 1))]
    return {"episodes": total, "difference": sum(gaps) / sum(sizes), "interval": [low, high],
            "excludes_zero": not low <= 0.0 <= high, "confidence": confidence, "seed": seed, "count": count,
            "unit": "the detected share of the target-present windows, first minus second, resampled over episodes"}


def spread_of_two(first, second, pairs, labels, seed, count):
    """What two fits of one seed on the same tensors differ by, on the windows that both scored.

    first and second are {"logits", "threshold"} of the two fits on one tested stage, in one
    order of windows; pairs names the episode of each window and labels its label. Returns the
    detections of each, the decisions that differ, the gap of a logit and the paired statistic of
    rule 5.
    """
    if not len(first["logits"]) == len(second["logits"]) == len(pairs) == len(labels):
        raise DomainError("two fits are compared on one list of windows")
    flips, gaps, tally = 0, [], ({}, {})
    for mine, theirs, pair, label in zip(first["logits"], second["logits"], pairs, labels):
        a, b = mine > first["threshold"], theirs > second["threshold"]
        flips += a != b
        gaps.append(abs(mine - theirs))
        if label:
            for side, hit in zip(tally, (a, b)):
                found = side.setdefault(pair, [0, 0])
                found[0] += hit
                found[1] += 1
    gaps.sort()
    detected = [sum(found[0] for found in side.values()) for side in tally]
    return {"windows": len(pairs), "target_present": sum(labels), "detected": detected,
            "detections_that_differ": abs(detected[0] - detected[1]), "decisions_that_differ": int(flips),
            "logit_gap": {"median": gaps[len(gaps) // 2] if gaps else None, "largest": gaps[-1] if gaps else None},
            "paired": paired_difference({name: tuple(found) for name, found in tally[0].items()},
                                        {name: tuple(found) for name, found in tally[1].items()}, seed, count)}


# ---------------------------------------------------------------- position
def error_facts(errors, within_m):
    """The position error of some windows: count, mean, nearest-rank percentiles and the shares within some distances."""
    values = sorted(float(value) for value in errors if value is not None)
    if not values:
        return None
    rank = lambda share: values[min(len(values) - 1, max(0, math.ceil(share * len(values)) - 1))]  # noqa: E731
    return {"count": len(values), "mean_m": sum(values) / len(values), "p50_m": rank(0.5), "p90_m": rank(0.9),
            "p95_m": rank(0.95), "max_m": values[-1],
            "within": {f"{distance:g}": sum(value <= distance for value in values) / len(values) for distance in within_m}}


# ---------------------------------------------------------------- the record of a cell
def check_controls(record):
    """The record of one cell, stage_controls.json: every row, every pair and every floor. Returns its counts."""
    if not isinstance(record, dict) or record.get("schema") != CONTROLS_SCHEMA or not isinstance(record.get("rows"), list):
        raise DomainError(f"the record is no {CONTROLS_SCHEMA} object with its rows")
    rows = [check_row(row) for row in record["rows"]]
    if len({row["id"] for row in rows}) != len(rows):
        raise DomainError("a row is in the record twice")
    cells = {row["cell"] for row in rows}
    if len(cells) != 1:
        raise DomainError("the record of a cell holds the rows of one cell")
    whole = {(row["trained_on"], row["tested_on"]) for row in rows
             if row["chain"] == "delay_doppler" and row["role"] != "oracle" and row["acquisition"]["tag"] == RECORD_ENTRY}
    absent = sorted({(trained, tested) for trained in FITTED for tested in FITTED} - whole)
    if absent:
        raise DomainError(f"the matrix of the delay-Doppler chain on the window of record is not whole: it lacks the "
                          f"chain fitted on {absent[0][0]} and tested on {absent[0][1]}, and {len(absent) - 1} more")
    diagonal = {(row["acquisition"]["tag"], row["trained_on"]) for row in rows
                if row["chain"] == "delay_doppler" and row["role"] in ("F1", "F13")}
    lacking = sorted({(tag, stage) for tag in ENTRIES for stage in FITTED} - diagonal)
    if lacking:
        raise DomainError(f"the family F13 lacks the diagonal row of the window {lacking[0][0]} on {lacking[0][1]}")
    floors = record.get("floors")
    if not isinstance(floors, list):
        raise DomainError("the record states the floor of every row")
    blocked = {item["row"] for item in record.get("blocked") or []}
    # A quick check on a few entries writes its floors and holds no row to them, and says so.
    wanted = {item["row"] for item in blocked_of(floors)} if record.get("floors_checked", True) else set()
    if blocked != wanted:
        raise DomainError("the blocked rows of the record are not the rows under a floor that is a condition of them")
    pairs = pairs_of(rows, record.get("inputs"), blocked)
    listed = sorted((pair["family"], pair["row"], pair["control"]) for pair in record.get("pairs") or [])
    if listed != sorted((family, row, control) for family, row, control, _ in pairs):
        raise DomainError("the pairs of the record are not the pairs of its rows")
    return {"rows": len(rows), "pairs": len(pairs),
            "by_role": {role: sum(row["role"] == role for row in rows) for role in ROLES},
            "by_family": {family: sum(1 for item in pairs if item[0] == family) for family in FAMILIES},
            "blocked": len(blocked), "cells_realized": sorted({name for row in rows for name in row["cells"]})}


def check_registry(record):
    """controls-registry/v1: every head with its window, its stage and its threshold, and every template set, by hash."""
    if not isinstance(record, dict) or record.get("schema") != REGISTRY_SCHEMA or not isinstance(record.get("heads"), list) \
            or not isinstance(record.get("templates"), list):
        raise DomainError(f"the record is no {REGISTRY_SCHEMA} object with its heads and its templates")
    seen = set()
    for item in record["heads"]:
        where = f"the head {item.get('id')!r}"
        for name in ("id", "cell", "window", "trained_on", "artifact_sha256", "threshold", "budget_sha256", "samples",
                     "settings_sha256", "directory", "spec_sha256"):
            if name not in item:
                raise DomainError(f"{where} lacks the field {name}")
        if item["id"] in seen or not HEX.match(str(item["artifact_sha256"])) or item["window"] not in ENTRIES \
                or item["trained_on"] not in FITTED:
            raise DomainError(f"{where} is in the registry twice, names no hash, or is fitted on a window or a stage that "
                              "is not of this step")
        seen.add(item["id"])
    for item in record["templates"]:
        where = f"the templates of the arm {item.get('arm')!r}"
        for name in ("id", "cell", "arm", "sha256", "directory", "templates", "calibration", "delay"):
            if name not in item:
                raise DomainError(f"{where} lack the field {name}")
        if item["id"] in seen or not HEX.match(str(item["sha256"])) or item["arm"] not in CONTROL_ARMS:
            raise DomainError(f"{where} are in the registry twice, name no hash or are of no arm of the control")
        seen.add(item["id"])
        if item["calibration"].get("group") != "training" or item["calibration"].get("label") != 0:
            raise DomainError(f"{where} were not fitted on target-absent training windows")
    return {"heads": len(record["heads"]), "templates": len(record["templates"])}


def check(action, *errors):
    """The message of a refusal, or None where the action is not refused. For a seeded fault."""
    return dm.check(action, *errors)
