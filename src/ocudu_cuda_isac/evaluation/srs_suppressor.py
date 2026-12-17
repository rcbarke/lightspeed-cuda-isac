"""The learned clutter suppressor of the released SRS chain, and its checker (implementation index I-19).

A step of the review addendum of the workshop paper (docs/dev/DEVELOPMENT_PEER_REVIEW.md), family
F15, selector srs_suppressor. The released chain is the detection of the pinned NVIDIA Aerial
ISAC SDK, and its one learned stage is NeuralMTI, in early access: a network behind the rank-1
SVD of the range-Doppler map, which can lower a cell and never raise one. It is run as it was
released, in the environment isac-sdk, from the SDK's own command, with the detection file and
the checkpoint that the pin names, on a set that was traced for it at the numerology of its
checkpoint. Nothing of it is fitted here, and no chain of this project is fitted on the set.

What this module holds is what stands between that chain and a row of F15:

  ws-srs-suppressor/v1      the declared study of the step: the cell, the set, the cadence, the
                            two arms svd and svd_neural_mti, the two conditions of the receive
                            chain, the search of an operating point, the control of the phase
                            compensation and the quick job
  released-checkpoint/v1    what the preflight read: the repository, the revision, the file and
                            its SHA-256 as the pinned source names them, the configuration that
                            the checkpoint holds of its trained chain, the cadence and the
                            impairments of the file that the pin ships for it, and the answer of
                            its stage to the cell
  suppressor-decision/v1    one interval of one member: eligible or skipped, the predecessors
                            that the stage held for it, and where eligible the alert
  baseline-row/v1           a row of F15, with the fields that I-08 gave a row and checked here,
                            since the checker of I-08 holds a row to the two cells of protocol
                            W, to F4 and to its two arms
  srs-suppressor/v1         srs_suppressor.json, the record of the step

The factor of the family is the chain setting suppressor. A pair freezes the occasions, the
interval and its cadence, the search region, the antennas, the detection file, the rule of the
operating point and the condition, and the pair checker refuses a pair that varies more.

A row grades nothing. The entries are validation entries in this step, and the group held_out
is refused without the frozen record of the addendum, which I-20 writes.

Standard library only. Every record of this module carries the label addendum.
"""

import hashlib
import json
import math
import re

from . import srs_baseline as sb
from . import stage_controls as sc
from . import workshop as ws

INDEX, SELECTOR, FAMILY, CLAIM = "I-19", "srs_suppressor", "F15", "C1"
TICKETS = ("S6.14", "S6.1", "S6.9", "S6.15", "S6.7")
LABEL = "addendum"
STUDY_SCHEMA = "ws-srs-suppressor/v1"
CHECKPOINT_SCHEMA = "released-checkpoint/v1"
PREFLIGHT_SCHEMA = "released-checkpoint-preflight/v1"
CELL_SCHEMA = "ws-addendum-cell/v1"
ADDENDUM_SCHEMA = "ws-addendum/v1"
ADDENDUM_FILE = "experiments/infocom_ws/addendum/addendum.json"
RUN_SCHEMA, ROW_SCHEMA = sb.RUN_SCHEMA, sb.ROW_SCHEMA
DECISION_SCHEMA = "suppressor-decision/v1"
POINTS_SCHEMA = "suppressor-points/v1"
RECORD_SCHEMA = "srs-suppressor/v1"
TRACE_SCHEMA = "srs-suppressor-trace/v1"
TRACE_REQUEST_SCHEMA = "srs-suppressor-trace-request/v1"
SDK_NAME, SDK_RESULTS_SCHEMA = sb.SDK_NAME, sb.SDK_RESULTS_SCHEMA
CHAIN_SDK, CHAIN_PROJECT = sb.CHAIN_SDK, sb.CHAIN_PROJECT
SEAL_OF_VERSION_1 = "bbea9c4d8c3cad00"
# The chain setting suppressor: the chain of the shipped file without the network, and the same chain with it.
ARMS = ("svd", "svd_neural_mti")
BASE_ARM = "svd"
ARM_SHORT = {"svd": "svd", "svd_neural_mti": "nmti"}
# The condition of the receive chain. A pair names one, and rx_drift is the condition of the pair of record.
CONDITIONS = ("rx_drift", "as_estimated")
CONDITION_SHORT = {"rx_drift": "drift", "as_estimated": "est"}
POINTS = ("as_shipped", "at_point")
POINT_SHORT = {"as_shipped": "shipped", "at_point": "point"}
GROUPS = ("validation", "held_out")
BUILD_GROUP = "validation"
STATES = ("decided", "blocked")
ROLES = (FAMILY, "control", "oracle")
ROW_FIELDS = sb.ROW_FIELDS
STAGE = sb.STAGE
# What an arm sets and no other run does: the suppressor. What the point at_point may change: cfar.pfa.
ARM_FLAGS = ("--no-neural-mti", "--neural-mti")
POINT_CHANGES = ("--pfa",)
# What names a file of one run. It is no setting of the chain and is never compared.
LOCAL_FLAGS = sb.LOCAL_FLAGS
LOCAL_CONFIG = ("output.dir", "neural_mti.checkpoint")
IMPAIRMENT_KEYS = ("ta_jitter_ns", "phase_random_walk_deg", "cfo_hz")
IMPAIR_FUNCTION = "aerial_isac.pipeline.impairments.impair_csi"
STUDY_FIELDS = ("schema", "index", "selector", "family", "label", "tickets", "records", "protocol", "cell", "set", "group",
                "sdk", "release", "checkpoint", "occasions", "cadence", "trace", "conditions", "pair_of_record",
                "impairments", "run", "base_flags", "arms", "points", "controls", "search_region", "oracle", "probe",
                "cost", "adapted", "readings", "note")
SDK_FIELDS = ("name", "lock", "environment", "export_root", "extra", "constraints", "adapter", "command", "detect",
              "realtime", "detection_file", "tests", "tests_expected_to_fail", "timeout_s", "tests_timeout_s")
CHECKPOINT_FIELDS = ("schema", "index", "label", "sdk", "weights", "early_access", "trained_on", "trained_chain",
                     "train_config", "derived", "tolerance", "detection_file", "simulation_file", "cadence", "answer",
                     "refusals", "software", "utc", "sha256")
TRAINED_KEYS = ("carrier_freq_hz", "subcarrier_spacing_hz", "slot_rate_hz", "window_size", "fft_size_delay",
                "fft_size_doppler", "svd_num_clutter", "srs_config_idx", "srs_comb_size", "n_ant")
HEX = sb.HEX
NAME = sb.NAME
SPEED_OF_LIGHT_M_S = sb.SPEED_OF_LIGHT_M_S


class SuppressorError(ValueError):
    """A record of the suppressor is refused, or a cell, an arm, a row or a pair of it."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value) and value.isascii()


def _count(value, low=0):
    return type(value) is int and value >= low


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _fields(value, fields, name):
    if not isinstance(value, dict) or sorted(value) != sorted(fields):
        found = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise SuppressorError(f"{name} holds the fields {', '.join(sorted(fields))}; found {found}")
    return value


# ---------------------------------------------------------------- the study
def check_study(study):
    """Check a ws-srs-suppressor/v1 study and return it. Every refusal is made before anything is launched."""
    _fields(study, STUDY_FIELDS, "the study of the suppressor")
    if study["schema"] != STUDY_SCHEMA or study["index"] != INDEX or study["selector"] != SELECTOR \
            or study["family"] != FAMILY or study["label"] != LABEL or list(study["tickets"]) != list(TICKETS):
        raise SuppressorError(f"the study is no {STUDY_SCHEMA} record of {INDEX}, selector {SELECTOR}, family {FAMILY}, "
                              f"under the label {LABEL}: the studies of I-07 and of I-08 are records of their own steps "
                              "and are run by their own tools")
    protocol = _fields(study["protocol"], ("protocol", "version"), "protocol")
    if protocol["protocol"] != ws.PROTOCOL_NAME or not _count(protocol["version"], 1):
        raise SuppressorError("the study names the protocol it stands behind by its name and its version, and holds no "
                              "status of it: the freeze of the addendum moves no directory of this step (rule 59)")
    cell = _fields(study["cell"], ("name", "short", "profile", "grant"), "cell")
    if cell["name"] in ws.AXES["cell"] or any(not _text(cell[key]) for key in cell) or not NAME.match(cell["short"]):
        raise SuppressorError("the cell of the study is the cell of the addendum, which is no entry of the axis cell: "
                              f"the checkpoint refuses {' and '.join(ws.AXES['cell'])}")
    chosen = _fields(study["set"], ("id", "config", "tool_config", "data_root"), "set")
    if any(not _text(chosen[key]) for key in chosen):
        raise SuppressorError("set names the set of the step, its configuration, the configuration that the tool of the "
                              "research sets reads and the root of the traced sets")
    if study["group"] != BUILD_GROUP:
        raise SuppressorError(f"this step reads the {BUILD_GROUP} entries: the group held_out is read by I-20 alone, behind "
                              "the frozen record of the addendum")
    sdk = _fields(study["sdk"], SDK_FIELDS, "sdk")
    if sdk["name"] != SDK_NAME or not isinstance(sdk["tests"], list) or not _count(sdk["timeout_s"], 1) \
            or not _count(sdk["tests_timeout_s"], 1) or not isinstance(sdk["tests_expected_to_fail"], list) \
            or any(not _text(sdk[key]) for key in SDK_FIELDS[:11]):
        raise SuppressorError(f"sdk names the locked source {SDK_NAME}, its environment, its command, its detection file "
                              "and its own tests, with the fields that the tool of I-08 reads")
    release = _fields(study["release"], ("simulation_file", "simulated", "example", "neural_mti_readme"), "release")
    example = _fields(release["example"], ("directory", "network", "world", "cpi_slots", "checkpoint_as_named",
                                           "timeout_s"), "release.example")
    if any(not _text(release[key]) for key in ("simulation_file", "simulated", "neural_mti_readme")) \
            or any(not _text(example[key]) for key in ("directory", "network", "world", "checkpoint_as_named")) \
            or not _count(example["cpi_slots"], 2) or not _count(example["timeout_s"], 1):
        raise SuppressorError("release names the file that the pin ships for its simulation, the simulated application "
                              "and the two files of the release's own example")
    held = _fields(study["checkpoint"], ("record", "directory", "file", "early_access", "trained_on"), "checkpoint")
    if any(not _text(held[key]) for key in ("record", "directory", "file", "trained_on")) or held["early_access"] is not True:
        raise SuppressorError("checkpoint names the record of the preflight, where the weights lie below the build "
                              "directory, that they are in early access and what they were trained on")
    occasions = _fields(study["occasions"], ("study_of", "study_sha256", "entries_per_run"), "occasions")
    if not _text(occasions["study_of"]) or not HEX.match(str(occasions["study_sha256"])) \
            or not _count(occasions["entries_per_run"], 1):
        raise SuppressorError("occasions names the study of I-07 whose stage it calls, by its hash, and the entries of a "
                              "run of the native tool")
    cadence = _fields(study["cadence"], ("interval_occasions", "snapshot_interval_s", "intervals", "decided"), "cadence")
    if not _count(cadence["interval_occasions"], 2) or not _number(cadence["snapshot_interval_s"]) \
            or not cadence["snapshot_interval_s"] > 0 or not _count(cadence["intervals"], 1) \
            or not _count(cadence["decided"], 1) or cadence["decided"] > cadence["intervals"]:
        raise SuppressorError("cadence declares the occasions of an interval, the time between two of them, the "
                              "intervals of an entry and how many of its last are decided on")
    trace = _fields(study["trace"], ("time_of_arrival", "gap_members", "rms", "rms_band", "imsi_base", "rnti_base",
                                     "first_ns", "round_trip_records"), "trace")
    if trace["time_of_arrival"] not in sb.TOA_SOURCES or not _count(trace["gap_members"], 1) \
            or not _number(trace["rms"]) or not trace["rms"] > 0 or not isinstance(trace["rms_band"], list) \
            or len(trace["rms_band"]) != 2 or not trace["rms_band"][0] < trace["rms"] < trace["rms_band"][1] \
            or not re.fullmatch("[0-9]{15}", str(trace["imsi_base"])) or not _count(trace["rnti_base"], 1) \
            or trace["rnti_base"] > 0xFFFF or not _count(trace["first_ns"], 1) or not _count(trace["round_trip_records"], 1):
        raise SuppressorError("trace declares the source of the time of arrival, the members of silence between two "
                              "members, the root mean square of a sample with its band, the first IMSI and the first "
                              "RNTI of the members and the records of the round trip")
    if list(study["conditions"]) != list(CONDITIONS) or study["pair_of_record"] != CONDITIONS[0]:
        raise SuppressorError(f"the conditions of the receive chain are {' and '.join(CONDITIONS)}, and the pair of record "
                              f"is that of {CONDITIONS[0]}, the regime that the network was made for")
    drift = _fields(study["impairments"], ("function", "seed", "expected", "expected_snapshot_interval_s"), "impairments")
    if drift["function"] != IMPAIR_FUNCTION or not _count(drift["seed"]) \
            or sorted(drift["expected"]) != sorted(IMPAIRMENT_KEYS) or any(not _number(v) for v in drift["expected"].values()) \
            or drift["expected_snapshot_interval_s"] != cadence["snapshot_interval_s"]:
        raise SuppressorError(f"impairments names the function of the pin that applies them, {IMPAIR_FUNCTION}, the seed "
                              "that the study declares and the values that it expects in the file of the pin: the adapter "
                              "forms no impairment of its own and tunes none")
    if sorted(study["run"]) != ["device", "workers"] or not _text(study["run"]["device"]) \
            or not (study["run"]["workers"] is None or _count(study["run"]["workers"], 1)):
        raise SuppressorError("run names the device that the SDK processes on and its worker processes, or none")
    flags = study["base_flags"]
    if not isinstance(flags, list) or any(not _text(word) for word in flags):
        raise SuppressorError("base_flags holds the flags that every run of an arm carries")
    named = sb.settings_of(flags)
    if named.get("--cpi-slots") != str(cadence["interval_occasions"]) \
            or float(named.get("--snapshot-interval-s", "nan")) != float(cadence["snapshot_interval_s"]) \
            or any(name in named for name in ARM_FLAGS + POINT_CHANGES + LOCAL_FLAGS + ("--config",)):
        raise SuppressorError("the flags of every run name the interval and the cadence of the study, and no setting that "
                              "an arm, a point or a run sets")
    arms = study["arms"]
    if not isinstance(arms, dict) or list(arms) != list(ARMS):
        raise SuppressorError(f"the arms are {' and '.join(ARMS)}, in that order: the chain of the shipped file without "
                              "the network, and the same chain with the checkpoint of the preflight")
    for name, arm in arms.items():
        _fields(arm, ("flags", "what"), f"the arm {name}")
        chosen_flags = sb.settings_of(arm["flags"])
        if not _text(arm["what"]) or sorted(chosen_flags) != [ARM_FLAGS[0] if name == BASE_ARM else ARM_FLAGS[1]]:
            raise SuppressorError(f"the arm {name} sets the suppressor and nothing else: --no-neural-mti for {BASE_ARM}, "
                                  "--neural-mti with the checkpoint for the other")
    points = _fields(study["points"], POINTS, "points")
    _fields(points["as_shipped"], ("what",), "points.as_shipped")
    point = _fields(points["at_point"], ("changes", "search", "allowed", "what"), "points.at_point")
    if list(point["changes"]) != list(POINT_CHANGES):
        raise SuppressorError(f"the point at_point changes {', '.join(POINT_CHANGES)} and no other setting")
    search = _fields(point["search"], ("log10_low", "log10_high", "bisections", "digits"), "points.at_point.search")
    if not _number(search["log10_low"]) or not _number(search["log10_high"]) \
            or not search["log10_low"] < search["log10_high"] < 0 or not _count(search["bisections"], 1) \
            or search["bisections"] > 40 or not _count(search["digits"], 2) or search["digits"] > 6:
        raise SuppressorError("the search of cfar.pfa declares its bounds as powers of ten below one, its bisections and "
                              "the digits of a value")
    allowed = _fields(point["allowed"], ("alerts", "of"), "points.at_point.allowed")
    if not _count(allowed["alerts"]) or not _count(allowed["of"], 1):
        raise SuppressorError("points.at_point.allowed states the alerts that the rule of the study allows among the "
                              "validation negatives of the set")
    seen = set()
    if not isinstance(study["controls"], list):
        raise SuppressorError("controls is a list")
    for control in study["controls"]:
        _fields(control, ("id", "flags", "what"), "a control")
        if not NAME.match(str(control["id"])) or control["id"] in seen or not isinstance(control["flags"], list) \
                or not control["flags"] or not _text(control["what"]):
            raise SuppressorError("a control has a name of its own, the flags it adds and what it shows")
        clash = [name for name in sb.settings_of(control["flags"]) if name in named or name in ARM_FLAGS + POINT_CHANGES
                 or name in LOCAL_FLAGS or name == "--config"]
        if clash:
            raise SuppressorError(f"the control {control['id']} sets {clash[0]}, which an arm, a point or a run sets")
        seen.add(control["id"])
    region = _fields(study["search_region"], ("delay_bound_ns", "doppler_bound_hz"), "search_region")
    if any(not _number(region[key]) or not region[key] > 0 for key in region):
        raise SuppressorError("search_region holds a positive path time and a positive Doppler bound")
    oracle = _fields(study["oracle"], ("stage", "static", "delay", "doppler", "floor_db"), "oracle")
    if oracle["stage"] != ws.TRUTH_STAGE or (oracle["static"], oracle["delay"], oracle["doppler"]) != ("window_mean", "ifft", "fft"):
        raise SuppressorError(f"the oracle row reads {ws.TRUTH_STAGE}, the stored channel on the comb, with the window "
                              "mean removed, as the oracle row of I-08 does")
    probe = _fields(study["probe"], ("periods", "validation_per_trajectory", "sizes", "bisections", "entries_per_run",
                                     "preflight"), "probe")
    if not _count(probe["periods"], 1) or not _count(probe["validation_per_trajectory"], 1) \
            or not isinstance(probe["sizes"], list) or len(probe["sizes"]) != 2 \
            or any(not _count(size, 1) for size in probe["sizes"]) or not probe["sizes"][0] < probe["sizes"][1] \
            or not _count(probe["bisections"], 1) or probe["bisections"] > search["bisections"] \
            or not isinstance(probe["entries_per_run"], list) or len(set(probe["entries_per_run"])) < 2:
        raise SuppressorError("probe declares the periods and the validation entries of the probe of the set, two sizes "
                              "of a run of the SDK (rule 23 of the testing page), the bisections of its search and runs "
                              "of the native tool of two sizes")
    bound = _fields(study["cost"], ("approval", "set_approval"), "cost")
    if any(not _text(bound[key]) for key in bound):
        raise SuppressorError("cost names the recorded approval of the job and that of the budget of the set")
    if not isinstance(study["adapted"], dict) or not _text(study["adapted"].get("arm")):
        raise SuppressorError("adapted names the arm that a checkpoint of the owner would be, with its declared recipe")
    if not isinstance(study["readings"], list) or not study["readings"] or any(not _text(item) for item in study["readings"]):
        raise SuppressorError("the study lists the readings of its card, as text")
    return study


# ---------------------------------------------------------------- the group
def check_group(group, addendum=None):
    """May the functions of this step read a group? validation is read by this step. held_out is read behind the
    frozen record of the addendum alone, and every other group by nothing."""
    if group == BUILD_GROUP:
        return group
    if group != "held_out":
        raise SuppressorError(f"the group {group!r} is read by no step of the addendum: the set of the suppressor is read "
                              f"on its {BUILD_GROUP} entries by I-19 and on its held_out entries by I-20")
    if not isinstance(addendum, dict) or addendum.get("schema") != ADDENDUM_SCHEMA:
        raise SuppressorError(f"the group held_out is read only behind the frozen record of the addendum, {ADDENDUM_FILE}, "
                              "which I-20 writes once: nothing of the addendum is read on a held-out entry before the "
                              "addendum is frozen by hash (rule 3 of the plan)")
    seal = (addendum.get("seal") or {}).get("sha256")
    body = {key: value for key, value in addendum.items() if key != "seal"}
    if seal != sha256_of(body) or not str(addendum.get("protocol_seal", "")).startswith(SEAL_OF_VERSION_1):
        raise SuppressorError("the record of the addendum does not have the seal that it names, or does not stand behind "
                              f"the seal of version 1, {SEAL_OF_VERSION_1}")
    return group


# ---------------------------------------------------------------- the checkpoint and the cell
def check_checkpoint(record, commit=None):
    """Check a released-checkpoint/v1 record and return it: a run with another file is no arm."""
    _fields(record, CHECKPOINT_FIELDS, "the record of the checkpoint")
    if record["schema"] != CHECKPOINT_SCHEMA or record["index"] != INDEX or record["label"] != LABEL:
        raise SuppressorError(f"the record is no {CHECKPOINT_SCHEMA} record of {INDEX} under the label {LABEL}")
    if record["sha256"] != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise SuppressorError("the record of the checkpoint does not have the hash it names: it was edited after the "
                              "preflight wrote it")
    try:
        weights = record["weights"]
        if commit is not None and record["sdk"]["commit"] != commit:
            raise SuppressorError(f"the checkpoint was read at the commit {record['sdk']['commit'][:12]} of the SDK, and "
                                  f"the lock names {commit[:12]}")
        if not HEX.match(str(weights["sha256"])) or weights["sha256"] != weights["sha256_named_by_the_pin"]:
            raise SuppressorError(f"the file of the weights has the SHA-256 {str(weights['sha256'])[:16]}, and the pinned "
                                  f"source names {str(weights['sha256_named_by_the_pin'])[:16]}: a run with another file "
                                  "is no arm")
        if any(not _text(weights[key]) for key in ("repository", "revision", "file", "path")):
            raise SuppressorError("the record names the repository, the revision and the file of the weights as the "
                                  "pinned source names them")
        if record["early_access"] is not True or not _text(record["trained_on"]):
            raise SuppressorError("the record says that the checkpoint is in early access and what it was trained on")
        trained = record["trained_chain"]
        missing = [key for key in TRAINED_KEYS if not _number(trained.get(key))]
        if missing:
            raise SuppressorError(f"the configuration that the checkpoint holds of its trained chain names no {missing[0]}")
        for name in ("detection_file", "simulation_file"):
            if not HEX.match(str(record[name]["sha256"])) or not _text(record[name]["path"]):
                raise SuppressorError(f"the record names the {name.replace('_', ' ')} of the pin by its hash")
        drift = record["simulation_file"]["impairments"]
        if sorted(drift) != sorted(IMPAIRMENT_KEYS) or not _number(record["simulation_file"]["snapshot_interval_s"]):
            raise SuppressorError("the record holds the cadence and the impairments of the file that the pin ships for "
                                  "the checkpoint")
        if not _number(record["tolerance"]["bin_relative"]):
            raise SuppressorError("the record holds the tolerance of the stage on its bins")
    except (KeyError, TypeError) as error:
        raise SuppressorError(f"the record of the checkpoint is incomplete: {error!r}") from None
    return record


def cell_facts(profile):
    """What a cell profile gives the stage of the checkpoint: the carrier, the slot rate of the SRS and its comb."""
    carrier, entry = profile["carrier"], profile["sources"]["srs"]
    made = entry["configuration"]
    slot_s = 1e-3 * 15 / carrier["scs_khz"]
    return {"cell": profile["cell"], "carrier_hz": float(carrier["carrier_hz"]), "scs_hz": 1000.0 * carrier["scs_khz"],
            "slot_rate_hz": 1.0 / (entry["period_slots"] * slot_s), "comb_size": made["comb_size"],
            "configuration_index": made["configuration_index"], "antennas": profile["antennas"]["rx_ports"]}


def velocity_bin_ratio(facts, trained):
    """The velocity bin of a cell over that of the trained chain: the bin follows the slot rate over the carrier."""
    return (facts["slot_rate_hz"] / facts["carrier_hz"]) / (float(trained["slot_rate_hz"]) / float(trained["carrier_freq_hz"]))


def cell_refusals(profile, checkpoint):
    """Why the stage of a checkpoint refuses a cell: every setting that lies outside what the record holds, with both
    values. Empty where the cell is the one the checkpoint was trained on."""
    facts, trained = cell_facts(profile), checkpoint["trained_chain"]
    tolerance = float(checkpoint["tolerance"]["bin_relative"])
    found = []
    for name, mine, theirs, unit in (
            ("the subcarrier spacing", facts["scs_hz"], float(trained["subcarrier_spacing_hz"]), "Hz"),
            ("the slot rate of the SRS", facts["slot_rate_hz"], float(trained["slot_rate_hz"]), "occasions a second"),
            ("the comb", facts["comb_size"], int(trained["srs_comb_size"]), ""),
            ("the SRS configuration index", facts["configuration_index"], int(trained["srs_config_idx"]), ""),
            ("the receive antennas", facts["antennas"], int(trained["n_ant"]), "")):
        if mine != theirs:
            found.append(f"{name} of {facts['cell']} is {mine:g} {unit}".rstrip() + f", and the checkpoint was trained on "
                         f"{theirs:g} {unit}".rstrip())
    ratio = velocity_bin_ratio(facts, trained)
    if abs(ratio - 1.0) > tolerance:
        found.append(f"the carrier of {facts['cell']} is {facts['carrier_hz'] / 1e9:.5f} GHz at {facts['slot_rate_hz']:g} "
                     f"occasions a second, and the checkpoint was trained at {float(trained['carrier_freq_hz']) / 1e9:.5f} "
                     f"GHz at {float(trained['slot_rate_hz']):g}: the velocity bin is {100.0 * abs(ratio - 1.0):.1f} percent "
                     f"off, and the stage holds a bin within {100.0 * tolerance:g} percent")
    return found


def check_cell(profile, checkpoint):
    """Refuse a cell that the checkpoint was not trained on, before a set is planned. Returns the facts of the cell."""
    found = cell_refusals(profile, checkpoint)
    if found:
        raise SuppressorError(f"the checkpoint refuses the cell {profile['cell']}: " + "; ".join(found)
                              + ". The cell is held to what the checkpoint states, and the profile is written from it")
    return cell_facts(profile)


# ---------------------------------------------------------------- the cadence and the search region
def intervals_of(occasions, interval, step):
    """How many intervals a member of some occasions holds: one every step occasions, each of interval occasions."""
    return 0 if occasions < interval else (occasions - interval) // step + 1


def needed_occasions(intervals, interval, step):
    return step * (intervals - 1) + interval


def cadence_of(study, slot_rate_hz, occasions=None):
    """The cadence of the study on the occasions of an entry: the intervals of a member and which of them are decided on.

    occasions is the count of an entry. Without it the entry is that of the set: the intervals
    of the study. An entry of fewer occasions than its intervals need is refused with the two
    numbers. A probe names its own count and holds the intervals that fit it.
    """
    declared = study["cadence"]
    interval = declared["interval_occasions"]
    step = declared["snapshot_interval_s"] * slot_rate_hz
    if abs(step - round(step)) > 1e-9 or round(step) < interval:
        raise SuppressorError(f"an interval every {declared['snapshot_interval_s']:g} s is {step:g} occasions at "
                              f"{slot_rate_hz:g} occasions a second: the cadence is a whole number of occasions, at least "
                              "an interval")
    step = int(round(step))
    wanted = declared["intervals"]
    if occasions is None:
        occasions, held = needed_occasions(wanted, interval, step), wanted
    else:
        held = intervals_of(occasions, interval, step)
    decided = min(declared["decided"], held)
    return {"interval_occasions": interval, "step_occasions": step, "snapshot_interval_s": declared["snapshot_interval_s"],
            "slot_rate_hz": slot_rate_hz, "interval_s": interval / slot_rate_hz, "occasions": occasions,
            "intervals": held, "decided": decided, "decided_intervals": list(range(held - decided, held)),
            "history_intervals": list(range(held - decided)),
            "needed_occasions": needed_occasions(wanted, interval, step), "intervals_of_the_study": wanted}


def check_entry_occasions(occasions, study, slot_rate_hz):
    """Refuse an entry of fewer occasions than the intervals of the study need at the cadence, with the two numbers."""
    cadence = cadence_of(study, slot_rate_hz)
    if occasions < cadence["needed_occasions"]:
        raise SuppressorError(f"{cadence['intervals_of_the_study']} intervals every {cadence['step_occasions']} occasions "
                              f"need {cadence['needed_occasions']}, and an entry holds {occasions}")
    return cadence


def search_region(pilots, comb_size, scs_hz, study, occasion_period_s):
    """The search region that both arms of a pair are held to, computed from the profile of the cell (rule 5).

    The delay bins are those of I-08 at the declared bound, on the comb of this cell. The
    Doppler is the declared bound, inside the unambiguous span of the occasions of this cell.
    """
    declared = study["search_region"]
    made = sb.search_region(pilots, comb_size, scs_hz, declared["delay_bound_ns"], occasion_period_s)
    limit = made["doppler_hz"][1]
    if declared["doppler_bound_hz"] > limit:
        raise SuppressorError(f"the Doppler bound of the search region, {declared['doppler_bound_hz']:g} Hz, lies outside "
                              f"the unambiguous span of the occasions of this cell, {limit:g} Hz")
    made["doppler_unambiguous_hz"] = made["doppler_hz"]
    made["doppler_hz"] = [-float(declared["doppler_bound_hz"]), float(declared["doppler_bound_hz"])]
    made["zero_doppler"] = "removed by the released chain: the rank-1 SVD of the shipped file"
    return made


def doppler_cell_mps(carrier_hz, interval_s):
    """The Doppler cell of an interval as a rate of the path length: the wavelength over the length of the interval."""
    return SPEED_OF_LIGHT_M_S / float(carrier_hz) / float(interval_s)


# ---------------------------------------------------------------- the trace: one member, one link
def identity_of(trace, member):
    """The UE of one member in a trace: (RNTI, IMSI). Member n has the first RNTI and the first IMSI plus n."""
    return int(trace["rnti_base"]) + member, f"{int(trace['imsi_base']) + member:015d}"


def member_period_ns(study, occasions, occasion_period_ns):
    """The time between the starts of two members on the clock of a trace: a member and the declared members of
    silence behind it, as the export of I-08 lays out its intervals."""
    return (1 + study["trace"]["gap_members"]) * int(occasions) * int(occasion_period_ns)


def export_view(study, occasions):
    """What the export of I-08 reads of a study, for a member that holds every occasion of its entry.

    That export writes one interval for a member. Here its interval is the whole member, of the
    occasions of an entry, and the intervals of the released chain are formed inside it by the
    cadence, which is a flag of the application. The UE that the export names is that of the
    first member: the trace writer of this step gives every member a UE of its own.
    """
    trace = study["trace"]
    return {"interval": {"occasions": int(occasions)},
            "trace": {"time_of_arrival": trace["time_of_arrival"], "gap_intervals": trace["gap_members"],
                      "rms": trace["rms"], "rms_band": list(trace["rms_band"]), "imsi": trace["imsi_base"],
                      "rnti": trace["rnti_base"], "first_ns": trace["first_ns"],
                      "round_trip_records": trace["round_trip_records"]}}


def check_links(links):
    """Refuse a trace in which two members share a link: the stage of the pin keeps the last intervals of a link
    whatever time lies between them. links are the links of an srs-suppressor-trace/v1 record."""
    seen = {}
    for link in links:
        for key in ("imsi", "rnti"):
            other = seen.setdefault((key, link[key]), link["member"])
            if other != link["member"]:
                raise SuppressorError(f"two members share a link: the members {other} and {link['member']} have the {key.upper()} "
                                      f"{link[key]}. A link holds one member, so that its first interval has no predecessor")
    return links


def trace_request(study, condition, cadence, simulation_file=None, simulation_sha256=None):
    """The request that the trace writer of the step reads: the condition, the cadence and the UE of the members."""
    if condition not in CONDITIONS:
        raise SuppressorError(f"a trace says under which condition it was written: {' or '.join(CONDITIONS)}")
    trace = study["trace"]
    made = {"schema": TRACE_REQUEST_SCHEMA, "condition": condition,
            "cadence": {"interval_occasions": cadence["interval_occasions"], "step_occasions": cadence["step_occasions"],
                        "intervals": cadence["intervals"]},
            "ue": {"imsi_base": trace["imsi_base"], "rnti_base": trace["rnti_base"]},
            "round_trip_records": trace["round_trip_records"]}
    if condition == "rx_drift":
        drift = study["impairments"]
        if simulation_file is None or not HEX.match(str(simulation_sha256)):
            raise SuppressorError("a trace under rx_drift names the file of the pin by its hash")
        made["impairments"] = {"file": str(simulation_file), "sha256": simulation_sha256, "expected": dict(drift["expected"]),
                               "seed": drift["seed"]}
    return made


def check_trace(report, condition, study, export_sha256=None):
    """Hold the record of a trace to the condition it was asked for, to the values of the study and to one member a link."""
    if not isinstance(report, dict) or report.get("schema") != TRACE_SCHEMA:
        raise SuppressorError(f"the trace has no {TRACE_SCHEMA} record")
    try:
        if report["condition"] != condition:
            raise SuppressorError(f"the trace was written under {report['condition']!r}, and the run asks for {condition}")
        if export_sha256 is not None and report["export"]["sha256"] != export_sha256:
            raise SuppressorError("the trace is not that of the export of this job")
        check_links(report["links"])
        if len(report["links"]) != report["members"] or report["one_member_per_link"] is not True:
            raise SuppressorError("the trace does not hold one link for each member")
        drift = report["impairments"]
        if (condition == "rx_drift") != (drift is not None):
            raise SuppressorError("a trace under as_estimated holds the estimates as they are, and one under rx_drift "
                                  "names its impairments")
        if drift is not None:
            wanted = study["impairments"]
            if drift["function"] != wanted["function"] or drift["seed"] != wanted["seed"] \
                    or sorted(drift["values"]) != sorted(wanted["expected"]) \
                    or any(float(drift["values"][key]) != float(wanted["expected"][key]) for key in wanted["expected"]):
                raise SuppressorError("the impairments of the trace are not those of the file of the pin under the seed "
                                      f"that the study declares: the trace names {json.dumps(drift['values'], sort_keys=True)} "
                                      f"under the seed {drift['seed']}")
    except (KeyError, TypeError) as error:
        raise SuppressorError(f"the record of the trace is incomplete: {error!r}") from None
    return report


# ---------------------------------------------------------------- decisions
def import_results(results, members, cadence, region, carrier_hz, toa_ns=None):
    """The results document of one run of the SDK as decisions, one for each interval of each member of its trace.

    members are the members of the trace in its order, each with its member number, its IMSI,
    its entry, its case and its label. A member is one link of the results, by its IMSI, and
    an interval is named by the records of that link: interval n begins at record n times the
    step. An interval that the SDK skipped is ineligible and stays in its denominator. The
    predecessors of an interval are the earlier intervals of the same member that the SDK
    formed, which are what the stage of the pin held for it. toa_ns maps a member number to the
    times of arrival of its records.
    """
    if not isinstance(results, dict) or results.get("schema") != SDK_RESULTS_SCHEMA:
        raise SuppressorError(f"the results are no {SDK_RESULTS_SCHEMA} document: a results document of another version "
                              "is mapped by a step that read it")
    interval, step, held = cadence["interval_occasions"], cadence["step_occasions"], cadence["intervals"]
    decided = set(cadence["decided_intervals"])
    try:
        by_imsi = {}
        for link in results["links"]:
            imsi = link["source"]["imsi"]
            if imsi in by_imsi:
                raise SuppressorError(f"the results hold two links of the IMSI {imsi}: a link holds one member")
            by_imsi[imsi] = link
        known = {item["imsi"] for item in members}
        if len(known) != len(members):
            raise SuppressorError("two members share a link: a trace of this step holds one member a link")
        unknown = sorted(set(by_imsi) - known)
        if unknown:
            raise SuppressorError(f"the SDK decided on the UE {unknown[0]}, which is no member of the trace")
        decisions = []
        for item in members:
            link, seen, mode, bound = by_imsi.get(item["imsi"]), {}, None, None
            if link is not None:
                source = link["source"]
                timing = source["corrections"]["timing_advance"]
                mode, bound = timing["mode"], timing["max_abs_us"]
                if source["n_slots"] != interval:
                    raise SuppressorError(f"the SDK formed intervals of {source['n_slots']} records, and the cadence of "
                                          f"the study holds {interval}")
                for snapshot in link["snapshots"]:
                    first, stop = snapshot["records"]
                    if first % step or stop - first != interval or first // step >= held:
                        raise SuppressorError(f"an interval of the SDK spans the records {first} to {stop} of the member "
                                              f"{item['member']}, which is no interval of the cadence: one of {interval} "
                                              f"occasions every {step}")
                    if first // step in seen:
                        raise SuppressorError(f"the SDK decided twice on the interval {first // step} of the member "
                                              f"{item['member']}")
                    seen[first // step] = snapshot
            for number in range(held):
                made = {"schema": DECISION_SCHEMA, "member": item["member"], "imsi": item["imsi"],
                        "episode_id": item["episode_id"], "case": item["case"], "label": item["label"],
                        "interval": number, "decided": number in decided,
                        "predecessors": sum(1 for other in seen if other < number)}
                snapshot = seen.get(number)
                if snapshot is None:
                    made.update(eligible=False, alert=None, observations=0, inside=0, outside=0, strongest=None,
                                reason="the SDK formed no uniformly sampled interval on these records of the member")
                else:
                    records = (toa_ns or {}).get(item["member"], ())
                    reference = sb.timing_reference_ns(records[number * step:number * step + interval], mode, bound)
                    found = [sb.observation_of(raw, carrier_hz, reference) for raw in snapshot["observations"]]
                    made.update(eligible=True, reason=None, timing_reference_ns=reference,
                                direct_path_ns=sb.path_time_ns(snapshot["los_range_m"]) + reference,
                                **sb.decide(found, region))
                decisions.append(made)
    except (KeyError, TypeError, ValueError, sb.BaselineError) as error:
        if isinstance(error, SuppressorError):
            raise
        raise SuppressorError(f"the results of the SDK are refused: {error}") from None
    return decisions


def corrections_of(results):
    """The corrections that the SDK names for its links, each once: what it applied by default is read in what it wrote."""
    found = {canonical(link["source"]["corrections"]).decode("ascii") for link in results["links"]}
    return [json.loads(text) for text in sorted(found)]


def stage_ran(results):
    """Whether the results document names the NeuralMTI stage: the configuration that the SDK wrote of its run."""
    return (results.get("detection_config") or {}).get("neural_mti") is not None


def counts_of(decisions):
    """The decisions of one arm on the decided intervals, by label, with every denominator. A decision on an interval
    that fills the history of the stage is in no count of a row."""
    return sb.counts_of([item for item in decisions if item["decided"]])


def history_of(decisions):
    """The decisions on the intervals that fill the history, by the count of their predecessors: stated apart, and
    they grade nothing."""
    made = {}
    for item in decisions:
        if item["decided"]:
            continue
        made.setdefault(str(item["predecessors"]), []).append(item)
    return {key: sb.counts_of(found) for key, found in sorted(made.items(), key=lambda pair: int(pair[0]))}


def predecessors_of(decisions):
    """How many predecessors the decided intervals held, as counts: the stage fills a history of eight."""
    made = {}
    for item in decisions:
        if item["decided"] and item["eligible"]:
            made[str(item["predecessors"])] = made.get(str(item["predecessors"]), 0) + 1
    return dict(sorted(made.items(), key=lambda pair: int(pair[0])))


# ---------------------------------------------------------------- command lines and settings
def flags_of(study, arm, checkpoint_path, pfa=None, extra=()):
    """The flags of one run of an arm: those of every run, the suppressor of the arm, and cfar.pfa where a point sets it."""
    if arm not in study["arms"]:
        raise SuppressorError(f"{arm!r} is no arm of the study: " + ", ".join(study["arms"]))
    flags = list(study["base_flags"]) + [str(checkpoint_path) if word == "{checkpoint}" else word
                                         for word in study["arms"][arm]["flags"]]
    if pfa is not None:
        flags += ["--pfa", str(pfa)]
    return flags + [str(word) for word in extra]


def changed_settings(first, second):
    """Every setting in which the flags of two runs differ, with both values. What names a file of a run is left out,
    and so is the path of the checkpoint: its file is held by hash."""
    one, two = sb.settings_of(first), sb.settings_of(second)
    made = []
    for name in sorted(set(one) | set(two)):
        if name in LOCAL_FLAGS or one.get(name) == two.get(name):
            continue
        made.append({"setting": name, "first": one.get(name), "second": two.get(name)})
    return made


def check_changed(changed, listed, what):
    """Refuse a setting that differs between two runs and that the study does not list."""
    for item in changed:
        if item["setting"] not in listed:
            raise SuppressorError(f"{what} differ in the setting {item['setting']}, {item['first']!r} and "
                                  f"{item['second']!r}, which the study does not list: it lists " + ", ".join(listed))
    return changed


def config_changes(first, second, listed):
    """The keys in which two effective configurations of the SDK differ. Refused where a key is not one that a listed
    setting changes: cfar.pfa for --pfa, and the block neural_mti for the suppressor."""
    one, two = sb.flatten(first), sb.flatten(second)
    allowed = set()
    if "--pfa" in listed:
        allowed.add("cfar.pfa")
    block = any(name in listed for name in ARM_FLAGS)
    changed = [{"key": key, "first": one.get(key), "second": two.get(key)} for key in sorted(set(one) | set(two))
               if key not in LOCAL_CONFIG and one.get(key) != two.get(key)]
    for item in changed:
        if item["key"] not in allowed and not (block and (item["key"] == "neural_mti" or item["key"].startswith("neural_mti."))):
            raise SuppressorError(f"the effective configurations of two runs differ in {item['key']}, {item['first']!r} "
                                  f"and {item['second']!r}, which no listed setting changes")
    return changed


def differs_from_shipped(configuration, shipped_file):
    """Every key of the shipped detection file whose value the effective configuration of a run does not hold."""
    mine, theirs = sb.flatten(configuration), sb.flatten(shipped_file)
    return [{"key": key, "shipped": theirs[key], "run": mine.get(key)} for key in sorted(theirs)
            if key not in LOCAL_CONFIG and mine.get(key) != theirs[key]]


def allowed_of(study, negatives, quick=False):
    """The rule of the operating point on some validation negatives: that of the study of the workshop paper.

    The job counts the validation negatives of the set, and the alerts that the rule allows
    among them are those the study declares before a run.
    """
    point = sc.rule_point(negatives, quick)
    declared = study["points"]["at_point"]["allowed"]
    if not quick and negatives == declared["of"] and point["allowed"] != declared["alerts"]:
        raise SuppressorError(f"the rule of the study allows {point['allowed']} alerts of {negatives} validation "
                              f"negatives, and the study declares {declared['alerts']} of {declared['of']}")
    return point


# ---------------------------------------------------------------- rows
def row_id(short, arm=None, condition=None, point=None, role=FAMILY, name=None):
    if role == "oracle":
        return f"x-{short}-oracle"
    stem = f"{short}-{ARM_SHORT[arm]}-{CONDITION_SHORT[condition]}"
    if role == "control":
        return f"x-{stem}-{name}"
    return f"f15-{stem}-{POINT_SHORT[point]}"


def check_row(row, cell=None):
    """Check one row of F15 with the fields of baseline-row/v1 and return it."""
    _fields(row, ROW_FIELDS, "a row of the suppressor")
    where = f"the row {row.get('id')!r}"
    if row["schema"] != ROW_SCHEMA or row["role"] not in ROLES or row["family"] != FAMILY or row["label"] != LABEL \
            or row["graded"] is not False or row["group"] not in GROUPS or row["state"] not in STATES:
        raise SuppressorError(f"{where} is no {ROW_SCHEMA} row of {FAMILY} under the label {LABEL} that grades nothing")
    if row["cell"] in ws.AXES["cell"] or (cell is not None and row["cell"] != cell):
        raise SuppressorError(f"{where} is at {row['cell']!r}: a row of the suppressor is at the cell of the addendum, and "
                              "the checkpoint refuses the cells of protocol W")
    made = row["made_of"]
    if not isinstance(made, dict):
        raise SuppressorError(f"{where} does not say what it is made of")
    if row["role"] == "oracle":
        if row["chain"] != CHAIN_PROJECT or row["arm"] is not None or row["stage"] != ws.TRUTH_STAGE:
            raise SuppressorError(f"{where}: the oracle row reads the stored channel and is a row of no arm")
    else:
        if row["chain"] != CHAIN_SDK or row["arm"] not in ARMS or made.get("suppressor") != row["arm"]:
            raise SuppressorError(f"{where}: a row of the released chain names its arm, " + " or ".join(ARMS))
        if made.get("condition") not in CONDITIONS or made.get("point") not in POINTS:
            raise SuppressorError(f"{where} names the condition of the receive chain that it was run under, "
                                  + " or ".join(CONDITIONS) + ", and its point, " + " or ".join(POINTS))
        held = made.get("checkpoint") or {}
        if held.get("early_access") is not True or not _text(held.get("trained_on")) or not HEX.match(str(held.get("sha256"))):
            raise SuppressorError(f"{where} says that its checkpoint is in early access, names the scene it was trained on "
                                  "and its file by hash")
        if made["condition"] == "rx_drift":
            drift = made.get("impairments") or {}
            if drift.get("function") != IMPAIR_FUNCTION or not _count(drift.get("seed")) \
                    or sorted(drift.get("values") or {}) != sorted(IMPAIRMENT_KEYS):
                raise SuppressorError(f"{where} was run under impairments and names their values, the function of the pin "
                                      "that applied them and its seed")
        elif made.get("impairments") is not None:
            raise SuppressorError(f"{where} was run on the estimates as they are and names impairments")
        if not HEX.match(str(made.get("detection_file_sha256"))) or not isinstance(made.get("flags"), list):
            raise SuppressorError(f"{where} names its detection file by hash and its flags in full")
        if not HEX.match(str(row["baseline_record_sha256"])):
            raise SuppressorError(f"{where} names no frozen record of the points: the points of a condition are frozen "
                                  "and hashed before a positive of it is read")
    if row["state"] == "blocked":
        if not _text(row["reason"]) or row["detection"] is not None:
            raise SuppressorError(f"{where} is blocked: it states the reason that a run showed and no detection")
        return row
    if row["reason"] is not None:
        raise SuppressorError(f"{where} is decided and holds a reason")
    try:
        interval, region, point, found = row["interval"], row["search_region"], row["operating_point"], row["detection"]
        if not _count(interval["occasions"], 2) or not _count(interval["step_occasions"], interval["occasions"]) \
                or not _number(interval["snapshot_interval_s"]) or not _count(interval["decided_per_member"], 1) \
                or not _count(interval["intervals_per_member"], interval["decided_per_member"]) \
                or len(region["delay_ns"]) != 2 or len(region["doppler_hz"]) != 2 or not _count(row["antennas"], 1) \
                or not HEX.match(str(row["occasions"]["sha256"])) or not _count(row["occasions"]["members"], 2):
            raise SuppressorError(f"{where} does not state its interval with its cadence, its search region, its antennas "
                                  "and its occasions")
        if point["group"] != BUILD_GROUP or not _count(point["negatives"], 1) or not _count(point["allowed"]) \
                or not isinstance(point["met"], bool):
            raise SuppressorError(f"{where}: the operating point is a count of alerts allowed among {BUILD_GROUP} negatives")
        wanted = (row["occasions"]["members"] // 2) * interval["decided_per_member"]
        for label, keys in (("target_present", ("detected", "missed")), ("target_absent", ("alerts", "quiet"))):
            tally = found[label]
            if any(not _count(tally[key]) for key in ("of", "eligible", "skipped") + keys) \
                    or tally["eligible"] + tally["skipped"] != tally["of"] or tally[keys[0]] + tally[keys[1]] != tally["eligible"]:
                raise SuppressorError(f"{where}: the counts of {label} do not add up to their denominators")
            if tally["of"] != wanted:
                raise SuppressorError(f"{where} counts {tally['of']} intervals of {label}, and its members hold {wanted} "
                                      f"decided intervals: {interval['decided_per_member']} of an entry. A decision on an "
                                      "interval that fills the history of the stage is in no count of a row")
        if point["met"] and found["target_absent"]["alerts"] > point["allowed"]:
            raise SuppressorError(f"{where} says that its operating point is met with {found['target_absent']['alerts']} "
                                  f"alerts where {point['allowed']} are allowed")
    except (KeyError, TypeError) as error:
        raise SuppressorError(f"{where} is incomplete: {error!r}") from None
    return row


def _same(first, second, value, what):
    one, two = value(first), value(second)
    if one != two:
        raise SuppressorError(f"the arms {first['id']} and {second['id']} differ in {what}: {one!r} and {two!r}. A pair of "
                              f"{FAMILY} varies the suppressor alone")


def check_pair(with_network, without):
    """Refuse a pair of two rows of the released chain that varies more than the suppressor.

    Refused: a blocked arm, a pair of two arms with the network or of two without, arms that
    differ in the detection file, in the interval, in its cadence, in the condition, in the
    search region, in the occasions and the traces they read or in the rule of the operating
    point, a pair of as_shipped with at_point, and arms whose flags differ in a setting that the
    study does not list.
    """
    check_row(with_network)
    check_row(without)
    for row in (with_network, without):
        if row["role"] != FAMILY or row["chain"] != CHAIN_SDK:
            raise SuppressorError(f"a pair of {FAMILY} holds two rows of the released chain, and {row['id']} is none")
        if row["state"] != "decided":
            raise SuppressorError(f"the row {row['id']} is blocked and is the arm of no pair: {row['reason']}")
    if without["arm"] != BASE_ARM or with_network["arm"] == BASE_ARM:
        raise SuppressorError(f"a pair of {FAMILY} holds an arm with the network and the arm {BASE_ARM}: "
                              f"{with_network['id']} and {without['id']} are {with_network['arm']} and {without['arm']}")
    first, second = with_network, without
    for key in ("cell", "set", "group", "stage", "antennas"):
        _same(first, second, lambda row, key=key: row[key], key)
    _same(first, second, lambda row: row["made_of"]["point"], "the point: as_shipped is paired with as_shipped and "
                                                              "at_point with at_point")
    _same(first, second, lambda row: row["made_of"]["condition"], "the condition of the receive chain")
    _same(first, second, lambda row: row["made_of"]["detection_file_sha256"], "the detection file")
    _same(first, second, lambda row: row["interval"]["occasions"], "the interval")
    _same(first, second, lambda row: (row["interval"]["step_occasions"], row["interval"]["snapshot_interval_s"],
                                      row["interval"]["intervals_per_member"], row["interval"]["decided_per_member"]),
          "the cadence of the interval")
    _same(first, second, lambda row: (row["search_region"]["delay_ns"], row["search_region"]["doppler_hz"]),
          "the search region")
    _same(first, second, lambda row: (row["occasions"]["sha256"], row["occasions"]["members"]), "the occasions they read")
    _same(first, second, lambda row: row["made_of"].get("traces"), "the traces they read")
    _same(first, second, lambda row: tuple(row["operating_point"][key] for key in ("group", "negatives", "allowed")),
          "the rule of the operating point")
    _same(first, second, lambda row: row["baseline_record_sha256"], "the frozen record of their points")
    listed = list(ARM_FLAGS) + (list(POINT_CHANGES) if first["made_of"]["point"] == "at_point" else [])
    check_changed(changed_settings(first["made_of"]["flags"], second["made_of"]["flags"]), listed,
                  f"the arms {first['id']} and {second['id']}")
    if first["made_of"]["point"] == "at_point" and not (first["operating_point"]["met"] and second["operating_point"]["met"]):
        raise SuppressorError(f"an arm of the pair {first['id']} and {second['id']} does not meet the rule of its operating "
                              "point and is paired with no arm")
    return {"family": FAMILY, "varies": ["suppressor"], "first": first["id"], "second": second["id"],
            "cell": first["cell"], "group": first["group"], "condition": first["made_of"]["condition"],
            "point": first["made_of"]["point"], "interval": first["interval"], "search_region": first["search_region"],
            "occasions": first["occasions"],
            "operating_point": {key: first["operating_point"][key] for key in ("group", "negatives", "allowed")}}


def pair_table(first, second):
    """The decided intervals that both arms decided on, by what each decided: exact counts and no statistic."""
    return sb.pair_table(first, second)


def check_points(record, checkpoint_sha256=None):
    """Hold the frozen record of the points of a group to the hash it names and to the order of the step."""
    if not isinstance(record, dict) or record.get("schema") != POINTS_SCHEMA or record.get("label") != LABEL:
        raise SuppressorError(f"the points have no {POINTS_SCHEMA} record under the label {LABEL}")
    if record.get("sha256") != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise SuppressorError("the record of the points does not have the hash it names")
    try:
        read = record["read_before_the_freeze"]
        if read["target_absent"] is not True or read["target_present"] is not False:
            raise SuppressorError("the points were not frozen on the validation negatives alone: the positives of a "
                                  "condition are read only behind the freeze of both of its points")
        if checkpoint_sha256 is not None and record["checkpoint_sha256"] != checkpoint_sha256:
            raise SuppressorError("the points were frozen for another checkpoint than the record of the preflight holds")
        for condition in CONDITIONS:
            for arm in ARMS:
                item = record["conditions"][condition][arm]
                if item["state"] not in STATES or (item["state"] == "decided" and not _text(item["pfa"])):
                    raise SuppressorError(f"the point of {arm} under {condition} is decided with its value of cfar.pfa, or "
                                          "blocked with its reason")
    except (KeyError, TypeError) as error:
        raise SuppressorError(f"the record of the points is incomplete: {error!r}") from None
    return record


def check_record(record):
    """Check srs_suppressor.json and return it: the checkpoint, every row and every pair of it."""
    if not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA or record.get("index") != INDEX \
            or record.get("label") != LABEL or record.get("graded") is not False:
        raise SuppressorError(f"the record is no {RECORD_SCHEMA} record of {INDEX} under the label {LABEL} that grades nothing")
    try:
        sb.check_verify(record["sdk"]["verify"], record["sdk"]["commit"])
        checkpoint = check_checkpoint(record["checkpoint"], record["sdk"]["commit"])
        check_points(record["points"], checkpoint["weights"]["sha256"])
        rows = {row["id"]: check_row(row, record["cell"]["name"]) for row in record["rows"]}
        if len(rows) != len(record["rows"]):
            raise SuppressorError("the record names a row twice")
        for row in rows.values():
            if row["role"] != "oracle" and row["made_of"]["checkpoint"]["sha256"] != checkpoint["weights"]["sha256"]:
                raise SuppressorError(f"the row {row['id']} names another checkpoint than the record of the preflight: a "
                                      "run with another file is no arm")
            if row["role"] != "oracle" and row["baseline_record_sha256"] != record["points"]["sha256"]:
                raise SuppressorError(f"the row {row['id']} does not name the frozen record of the points")
        for pair in record["pairs"]:
            again = check_pair(rows[pair["first"]], rows[pair["second"]])
            if any(pair[key] != again[key] for key in again):
                raise SuppressorError(f"the pair {pair['first']} and {pair['second']} is not the one that its rows form")
        for condition in CONDITIONS:
            for arm in ARMS:
                for point in POINTS:
                    if row_id(record["cell"]["short"], arm, condition, point) not in rows:
                        raise SuppressorError(f"the arm {arm} under {condition} has no row {point}")
        if row_id(record["cell"]["short"], role="oracle") not in rows:
            raise SuppressorError("the record holds no oracle row: the floor of the family is the stored channel on the "
                                  "decided intervals")
    except (KeyError, TypeError, sb.BaselineError) as error:
        if isinstance(error, SuppressorError):
            raise
        raise SuppressorError(f"the record of the suppressor is incomplete or refused: {error}") from None
    return record


# ---------------------------------------------------------------- the planned cells of F15
def cell_lines(study):
    """The planned cells of F15 as ws-addendum-cell/v1 lines: one for each arm, condition and point.

    A line has the fields of ws-cell/v1 and the label addendum. It names the cell of the
    addendum and the family F15, which the sealed checker of a cell does not hold: the axis
    cell has two entries and the protocol fourteen families. So these lines are checked by
    check_cell_line of this module and by the tool of the addendum.
    """
    cell, chosen = study["cell"], study["set"]
    lines = []
    for condition in CONDITIONS:
        for point in POINTS:
            for arm in ARMS:
                other = None if arm == BASE_ARM else row_id(cell["short"], BASE_ARM, condition, point)
                lines.append({
                    "schema": CELL_SCHEMA, "id": row_id(cell["short"], arm, condition, point), "family": FAMILY,
                    "claim": CLAIM,
                    "run": {"schema": "isac-run/v1",
                            "axes": {"source": ws.EXTERNAL_SOURCE, "cell": cell["name"], "ue": "replayed_cfr",
                                     "stage": STAGE, "memory_path": "pinned_host_ring", "gpu_sharing": "mps_default",
                                     "placement": "one_spark", "split": "staged_harness", "host": "deepsig_ocudu",
                                     "chain": CHAIN_SDK}},
                    "not_named": {name: "the SDK's own, recorded with its configuration" for name in ws.CHAIN_OWNED}
                    | {"training_domain": "the released chain is run as it was released: nothing of it is fitted here",
                       "window_periods": "the interval of the released chain is its own and is recorded with its "
                                         "configuration",
                       "conditioning": "the chain of this cell reads no conditioning input"},
                    "cell_profile": cell["name"], "set": chosen["id"], "group": "held_out", "arms": ["replay"],
                    "repetitions": 1, "duration": {"of": "every entry of the group, replayed once", "seconds": None},
                    "paired_with": other,
                    "chain_settings": {"suppressor": arm, "condition": condition, "point": point},
                    "labels": [LABEL, "early_access"], "reports": ["detection"], "ota_path": [ws.TWIN_ONLY],
                    "ota_reason": "the suppressor on captures is left to the twin and to the over-the-air document: its "
                                  "checkpoint was trained on simulation alone",
                    "status": "planned", "reason": None, "built_in": [INDEX],
                    "note": "a cell of the addendum of 2026-12-16 and no cell of protocol W: the released SRS chain "
                            f"{'with' if arm != BASE_ARM else 'without'} the learned suppressor of the pinned SDK, in early "
                            f"access, at the cell of its checkpoint, under the condition {condition} and at the point "
                            f"{point}"})
    return lines


def check_cell_line(line, study):
    """Check one planned cell of F15. The sealed checker of a cell refuses it: it is at the third cell and of F15."""
    where = f"the cell {line.get('id')!r}" if isinstance(line, dict) else "a cell"
    if not isinstance(line, dict) or line.get("schema") != CELL_SCHEMA:
        raise SuppressorError(f"{where} is no {CELL_SCHEMA} object")
    missing = [key for key in ws.CELL_REQUIRED if key not in line]
    extra = [key for key in line if key not in ws.CELL_REQUIRED + ws.CELL_OPTIONAL]
    if missing or extra:
        raise SuppressorError(f"{where} has the fields of ws-cell/v1: " + (f"it lacks {missing[0]}" if missing else
                                                                          f"{extra[0]} is none of them"))
    if LABEL not in (line.get("labels") or []):
        raise SuppressorError(f"{where} does not carry the label {LABEL}: no row of the addendum is set into a table of "
                              "version 1 without it")
    axes = line["run"]["axes"]
    settings = line.get("chain_settings") or {}
    if line["family"] != FAMILY or line["cell_profile"] != study["cell"]["name"] or axes.get("cell") != study["cell"]["name"] \
            or axes.get("chain") != CHAIN_SDK or axes.get("source") != ws.EXTERNAL_SOURCE or line["set"] != study["set"]["id"] \
            or settings.get("suppressor") not in ARMS or settings.get("condition") not in CONDITIONS \
            or settings.get("point") not in POINTS or line["group"] not in ws.GROUPS or line["status"] not in ws.CELL_STATES:
        raise SuppressorError(f"{where} is no planned cell of {FAMILY}: the released chain on the set of the study at the "
                              "cell of the addendum, with its suppressor, its condition and its point as chain settings")
    for axis, entry in axes.items():
        if axis != "cell" and (axis not in ws.AXES or entry not in ws.AXES[axis]):
            raise SuppressorError(f"{where} names {entry!r} on the axis {axis}, which is no entry of the registry")
    if line["id"] != row_id(study["cell"]["short"], settings["suppressor"], settings["condition"], settings["point"]):
        raise SuppressorError(f"{where} does not have the identifier of its arm, its condition and its point")
    return line


def check(action, *errors):
    """The message of the refusal that an action raises, or None where it raises none."""
    try:
        action()
    except (SuppressorError, sb.BaselineError, ws.WorkshopError) + tuple(errors) as error:
        return str(error)
    return None


__all__ = ["SuppressorError", "check_study", "check_group", "check_checkpoint", "cell_refusals", "check_cell",
           "cadence_of", "check_entry_occasions", "search_region", "trace_request", "check_trace", "check_links",
           "import_results", "counts_of", "history_of", "flags_of", "changed_settings", "check_changed", "config_changes",
           "check_row", "check_pair", "check_points", "check_record", "cell_lines", "check_cell_line"]
