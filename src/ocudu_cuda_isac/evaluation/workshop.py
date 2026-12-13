"""Protocol W of the workshop paper: its records, their validator and the pair checker (implementation index I-01, selector ws_protocol).

The workshop paper is a first, lean study cut out of paper 1: what the observation that a
communications receiver exposes, and the GPU execution conditions under which it is processed,
do to the quality and the timeliness of sensing while the radio keeps decoding. Its plan is
docs/dev/DEVELOPMENT_INFOCOM_WS.md, and its study is frozen once as protocol W, beside protocol A
of the twin and protocol B over the air. This module holds the four records of that protocol and
everything that is decided from them without hardware:

  ws-protocol/v1   the study: its families with the claim each supports and the axis each varies,
                   the sets, the artifacts and the engines by hash, the decision rule and the
                   seed of the resampling. A draft holds empty slots. A frozen one holds every
                   hash and a seal, and a run reads the group held_out only by naming that seal.
  ws-cell/v1       one planned cell: its family and claim, one entry per axis as an isac-run/v1
                   object, its cell profile, its set and group, its arms, its repetitions and
                   duration, the cell it is paired with, its path over the air, and its status
                   planned or blocked with a reason.
  ws-levels/v1     the radio allowance, the two sensing deadlines and the false-alarm target, each
                   with its basis, under the status declared. They follow from the air interface
                   and are not calibrated: Sprint 4.6 stays with the twin.
  ws-claims/v1     for every number, table and figure the claim it supports, its cells, its runs
                   and the hash of its inputs. A number without an entry is not in the paper.

The registry of the axes is the page docs/architecture/ABLATIONS.md. AXES below holds its names,
and tests/unit/test_ws_protocol.py reads the page and fails where it lacks one of them. The page may
run ahead of a draft: an axis it lists and AXES does not is named by the driver of this step as a
note, and the step that varies it adds it to AXES, to the axis list of the protocol and to every cell.

  Pair checker     a comparison changes one axis. Two cells are compared key by key: the entries
                   they name, the factors of a step that are no registered axis, and the settings
                   that belong to one host or one chain. A pair that differs in no key, in two, or
                   in a key that its family does not vary is refused, and every key is named.
  Entries          a set has the groups training, validation, held_out and reserve. held_out is
                   read only by a run that names the frozen protocol by its hash, and reserve by
                   no run of version 1.
  Operating point  one rule for every arm: 0.01 alerts per eligible target-absent opportunity, on
                   a threshold frozen on validation negatives. The rule needs 500 of them. An arm
                   with fewer resolves the finest target that leaves it five expected alerts and
                   is not ranked beside an arm at another target.
  Levels           at 30 kHz the allowance is one slot, 500 us, and a decision has the deadlines
                   d_slot, one slot, and d_period, one TDD period, after the last sample of its
                   window. A level whose status is proposed grades nothing.
  Tables           a number of a table of the accepted environment names its run and the hash of
                   the file it was read from, or it is refused.

  The freeze       implementation index I-15 freezes the record once. A frozen protocol holds
                   every hash and a seal, which is the hash of everything it holds but the seal
                   and but the slot of the reduction, which I-17 fills behind the collection: the
                   comparisons and their decision rules are frozen here, and the code that counts
                   is hashed when it exists. No deadline is the primary one: every endpoint that
                   names a deadline is stated at both. A run of the campaign names the frozen
                   protocol once for its process, name_protocol, and check_read then holds every
                   read of the group held_out in that process to that name.

Nothing here starts a process or reads a clock. Standard library only. ASCII only.

    python -m ocudu_cuda_isac.evaluation.workshop validate [experiments/infocom_ws]
    python -m ocudu_cuda_isac.evaluation.workshop hash [experiments/infocom_ws]
"""

import argparse
import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys

PROTOCOL_SCHEMA = "ws-protocol/v1"
CELL_SCHEMA = "ws-cell/v1"
LEVELS_SCHEMA = "ws-levels/v1"
CLAIMS_SCHEMA = "ws-claims/v1"
RUN_SCHEMA = "isac-run/v1"
TABLES_SCHEMA = "ws-tables/v1"
PROTOCOL_NAME = "W"
PROTOCOL_FILE, CELLS_FILE, LEVELS_FILE, CLAIMS_FILE = "protocol.json", "cells.jsonl", "levels.json", "claims.json"
RECORDS = {"cells": (CELLS_FILE, CELL_SCHEMA), "levels": (LEVELS_FILE, LEVELS_SCHEMA),
           "claims": (CLAIMS_FILE, CLAIMS_SCHEMA)}
REGISTRY_PAGE = "docs/architecture/ABLATIONS.md"

# The registry of the ablation axes, as docs/architecture/ABLATIONS.md lists it. The first entry of an axis
# is the one the demonstration uses. A cell names one entry per axis; heads names several.
AXES = {
    "source": ("pusch_dmrs", "pucch_dmrs", "pdsch_dmrs", "pdcch_dmrs", "srs", "csi_rs", "prs", "ssb"),
    "cell": ("demo_20mhz", "ota_100mhz"),
    "ue": ("replayed_cfr", "oai_softue", "cots_ue"),
    "stage": ("o3_executed", "o2_pilot_ls", "o1_grid", "o0_reference"),
    "clutter": ("background_magnitude", "background_complex", "background_recursive", "mti_2", "mti_3", "whitening",
                "projection", "nlms", "rls", "none"),
    "detector": ("frozen_threshold", "cfar_ca", "cfar_os", "cfar_go", "cfar_so", "template_energy",
                 "template_energy_nearest", "template_delay"),
    "angle": ("none", "bartlett", "music"),
    "model": ("cusense_cnn", "linear", "gru", "transformer", "joint", "none"),
    "heads": ("presence", "location_grid", "position", "delay", "doppler", "angle"),
    "training_domain": ("receiver_executed", "observation_matched", "ideal"),
    "memory_path": ("pinned_host_ring", "device_copy", "shared_mapping"),
    "gpu_sharing": ("mps_default", "mps_thread_pct", "mps_static_sm", "mps_priority", "mps_mem_limit", "time_slicing",
                    "mig"),
    "placement": ("one_spark", "two_sparks_cx7", "gb300_instances", "in_process"),
    "split": ("staged_harness", "monolithic", "split_8", "split_7_2"),
    "host": ("deepsig_ocudu", "aerial_framework", "aerial_ocudu"),
    "runtime": ("native", "reference", "fused_trt"),
    "chain": ("project", "aerial_isac_sdk"),
    "window_periods": ("8_one_symbol", "8", "4", "2", "1"),
    "conditioning": ("none", "mask_time_state"),
}
MULTI = ("heads",)
# A run that names the released SRS chain names no entry on these axes: they are the SDK's own, and are
# recorded with its configuration. The SDK reads SRS.
CHAIN_OWNED = ("clutter", "detector", "angle", "model", "heads", "runtime")
EXTERNAL_CHAIN, EXTERNAL_SOURCE = "aerial_isac_sdk", "srs"
# The entries of the axis detector that are a statistic on the input of a chain and fit no model (implementation
# index I-06.5, family F14). A cell that names one names no entry on these axes: a statistic has no model and no
# head, and where a pair sets it against a detector that has both, the detector is the one key that differs.
STATISTIC_DETECTORS = ("template_energy", "template_energy_nearest", "template_delay")
DETECTOR_OWNED = ("model", "heads")
# The models of this project that have a native unit. Every other chain reports accuracy (rule 7).
NATIVE_MODELS = ("cusense_cnn",)
REFERENCE_LABEL = "reference_runtime"

GROUPS = ("training", "validation", "held_out", "reserve")
OPEN_GROUPS = ("training", "validation")
OTA_PATHS = ("acar_replay", "rusim", "ota", "twin_only")
TWIN_ONLY = "twin_only"
TRUTH_STAGE = "o0_reference"
# A withdrawn cell is one that version 1 does not collect, by a decision that is written before the freeze with its
# reason and its date. It is no blocked cell: no pin, host or release refused it (rule 9).
CELL_STATES = ("planned", "blocked", "withdrawn")
PROTOCOL_STATES = ("draft", "frozen")
# A slot of a frozen protocol that a later step fills without a new version: the reduction of I-17 is built
# behind the collection, so its slot says until when it stays open, and the seal does not hold its path or hash.
OPEN_SLOTS = ("reduction",)
# The claim map is bound by I-17, entry by entry, behind the freeze: its slot among the records may stay open
# the same way. The cell list and the levels are hashed at the freeze and never change behind it.
OPEN_RECORDS = ("claims",)
BOTH_DEADLINES = ["d_slot", "d_period"]
# What implementation index I-15 writes into the record beside the fields of I-01: the lists of the campaign,
# the rule of a derived level, the reading of a tie, the rule of the spread of a fit and the record of the
# rehearsal. Its content is checked by ocudu_cuda_isac.evaluation.campaign.
CAMPAIGN_FIELD = "campaign"
LEVEL_STATES = ("declared", "proposed")
GRADING_STATE = "declared"
ENTRY_STATES = ("declared", "bound")
ENTRY_KINDS = ("table", "figure", "number")
REPORTS = ("detection", "radio", "latency")
# Rule 2 of the study: the operating point of every arm.
FALSE_ALARM_TARGET = 0.01
EXPECTED_ALERTS = 5
# Rule 3 of the study: what the air interface fixes.
SUBCARRIER_SPACINGS_KHZ = (15, 30, 60, 120)
TABLE_LABEL = "accepted demonstration, build acceptance"
TABLE_STATES = ("made", "blocked")

CELL_REQUIRED = ("schema", "id", "family", "claim", "run", "cell_profile", "set", "group", "arms", "repetitions",
                 "duration", "paired_with", "ota_path", "status", "reason", "reports", "built_in")
CELL_OPTIONAL = ("not_named", "stimulus", "factors", "host_settings", "chain_settings", "labels", "shares_run_with",
                 "ota_reason", "chain_fit", "note")
NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
FAMILY = re.compile(r"^F[1-9]\d*$")
CLAIM = re.compile(r"^(C[1-9]\d*|E)$")
STEP = re.compile(r"^I-\d\d(\.5)?$")  # a half step, as I-06.5, is built behind the step it completes
SHA256 = re.compile(r"^[0-9a-f]{64}$")
DATE = re.compile(r"^\d{4}-\d\d-\d\d$")


class WorkshopError(ValueError):
    """A record of protocol W is refused, or a run may not read what it asks for. The message says why."""


# ---------------------------------------------------------------- small things
def canonical(value):
    """The bytes that a record is hashed by: sorted keys, no spaces, ASCII."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _some(items, most=6):
    items = [str(item) for item in items]
    return ", ".join(items[:most]) + (f" and {len(items) - most} more" if len(items) > most else "")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _count(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fields(record, required, optional, where):
    if not isinstance(record, dict):
        raise WorkshopError(f"{where} is no object")
    missing = [name for name in required if name not in record]
    if missing:
        raise WorkshopError(f"{where} lacks the field {missing[0]}" + (f" and {len(missing) - 1} more" if missing[1:] else ""))
    unknown = sorted(set(record) - set(required) - set(optional))
    if unknown:
        raise WorkshopError(f"{where} holds the field {unknown[0]}, which its record does not define")


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise WorkshopError(f"cannot read {path}: {error}") from None


def load_cells(path):
    """The cells of a cell list, one ws-cell/v1 object per line. An empty line is refused: a list has no gaps."""
    try:
        lines = Path(path).read_text(encoding="ascii").split("\n")
    except (OSError, ValueError) as error:
        raise WorkshopError(f"cannot read {path}: {error}") from None
    if lines and lines[-1] == "":
        lines.pop()
    cells = []
    for number, line in enumerate(lines, 1):
        try:
            cells.append(json.loads(line))
        except ValueError as error:
            raise WorkshopError(f"{path}, line {number}: no JSON object: {error}") from None
    return cells


# ---------------------------------------------------------------- the registry
def check_axes(axes, where):
    """Resolve the entries that a run names against the registry. An unknown axis or entry is refused by name."""
    if not isinstance(axes, dict) or not axes:
        raise WorkshopError(f"{where} names no entry: its axes are an object of axis and entry")
    for axis, entry in axes.items():
        if axis not in AXES:
            raise WorkshopError(f"{where} names the axis {axis!r}, which the registry does not hold ({REGISTRY_PAGE})")
        entries = entry if axis in MULTI else [entry]
        if axis in MULTI and (not isinstance(entry, list) or not entry or len(set(entry)) != len(entry)):
            raise WorkshopError(f"{where} names on the axis {axis} a list of different entries, and holds {entry!r}")
        for name in entries:
            if not isinstance(name, str) or name not in AXES[axis]:
                raise WorkshopError(f"{where} names the entry {name!r} on the axis {axis}, which holds: "
                                    + ", ".join(AXES[axis]))


def axes_of(cell):
    return cell["run"]["axes"]


# ---------------------------------------------------------------- one cell
def _settings(cell, name, where):
    found = cell.get(name)
    if found is None:
        return
    if not isinstance(found, dict) or not found or any(not NAME.match(str(key)) or isinstance(value, (dict, list))
                                                       or value is None for key, value in found.items()):
        raise WorkshopError(f"{where}: {name} is an object of a name and one value each")


def check_cell(cell, families=None):
    """One planned cell. Raises WorkshopError with the cell and the rule. families is {id: family} of a protocol."""
    where = f"the cell {cell.get('id')!r}" if isinstance(cell, dict) else "a cell"
    _fields(cell, CELL_REQUIRED, CELL_OPTIONAL, where)
    if cell["schema"] != CELL_SCHEMA:
        raise WorkshopError(f"{where} is no {CELL_SCHEMA} object")
    if not isinstance(cell["id"], str) or not NAME.match(cell["id"]):
        raise WorkshopError(f"{where} has no identifier of lower-case letters, digits, dots, hyphens and underscores")
    if not isinstance(cell["family"], str) or not FAMILY.match(cell["family"]) \
            or not isinstance(cell["claim"], str) or not CLAIM.match(cell["claim"]):
        raise WorkshopError(f"{where} names a family F<n> and a claim C<n>, and holds {cell['family']!r} and "
                            f"{cell['claim']!r}")
    if families is not None:
        if cell["family"] not in families:
            raise WorkshopError(f"{where} names the family {cell['family']}, which the protocol does not hold")
        if families[cell["family"]]["claim"] != cell["claim"]:
            raise WorkshopError(f"{where} supports the claim {cell['claim']}, and its family {cell['family']} the claim "
                                f"{families[cell['family']]['claim']}")
    # One entry per axis, as an isac-run/v1 object. An axis that the cell does not name says why.
    run = cell["run"]
    if not isinstance(run, dict) or set(run) != {"schema", "axes"} or run["schema"] != RUN_SCHEMA:
        raise WorkshopError(f"{where}: its run is an {RUN_SCHEMA} object with the axes it names")
    axes = run["axes"]
    check_axes(axes, where)
    silent = cell.get("not_named") or {}
    if not isinstance(silent, dict) or any(not _text(reason) for reason in silent.values()):
        raise WorkshopError(f"{where}: not_named gives a reason for each axis that the cell does not name")
    for axis in AXES:
        if axis in axes and axis in silent:
            raise WorkshopError(f"{where} names an entry on the axis {axis} and says that it names none")
        if axis not in axes and axis not in silent:
            raise WorkshopError(f"{where} names no entry on the axis {axis} and does not say why: a cell names one entry "
                                "per axis")
    unknown = sorted(set(silent) - set(AXES))
    if unknown:
        raise WorkshopError(f"{where}: not_named holds {unknown[0]!r}, which is no axis of the registry")
    if axes.get("chain") == EXTERNAL_CHAIN:
        named = [axis for axis in CHAIN_OWNED if axis in axes]
        if named:
            raise WorkshopError(f"{where} runs the chain {EXTERNAL_CHAIN} and names an entry on {_some(named)}: those "
                                "are the SDK's own and are recorded with its configuration")
        if axes.get("source") != EXTERNAL_SOURCE:
            raise WorkshopError(f"{where} runs the chain {EXTERNAL_CHAIN} on the source {axes.get('source')!r}: the SDK "
                                f"reads {EXTERNAL_SOURCE}")
    if axes.get("detector") in STATISTIC_DETECTORS:
        named = [axis for axis in DETECTOR_OWNED if axis in axes]
        if named:
            raise WorkshopError(f"{where} names the statistic {axes['detector']} on the axis detector and an entry on "
                                f"{_some(named)}: a statistic fits no model and has no head, and says so under not_named")
    if "cell" not in axes or cell["cell_profile"] != axes["cell"]:
        raise WorkshopError(f"{where} names the cell profile {cell['cell_profile']!r} and the entry "
                            f"{axes.get('cell')!r} on the axis cell: a result names one cell")
    # The path over the air (rule 10). Truth never reaches a deployed predictor.
    paths = cell["ota_path"]
    if not isinstance(paths, list) or not paths:
        raise WorkshopError(f"{where} names no path over the air: every planned cell names the path it could take, "
                            + ", ".join(OTA_PATHS[:3]) + f" or {TWIN_ONLY} with its reason")
    wrong = [path for path in paths if path not in OTA_PATHS]
    if wrong or len(set(paths)) != len(paths):
        raise WorkshopError(f"{where} names the path {(wrong or paths)[0]!r}: a path is one of " + ", ".join(OTA_PATHS)
                            + ", each once")
    if TWIN_ONLY in paths and (len(paths) != 1 or not _text(cell.get("ota_reason"))):
        raise WorkshopError(f"{where} names the path {TWIN_ONLY}: it stands alone and carries its reason in ota_reason")
    if TWIN_ONLY not in paths and cell.get("ota_reason") is not None:
        raise WorkshopError(f"{where} carries a reason for {TWIN_ONLY} and names another path")
    if axes.get("stage") == TRUTH_STAGE and paths != [TWIN_ONLY]:
        raise WorkshopError(f"{where} reads the stage {TRUTH_STAGE} and names the path {_some(paths)}: truth never "
                            f"reaches a deployed predictor, and its only path is {TWIN_ONLY}")
    # What it replays: a set and a group, or a stimulus that is no episode.
    if cell["set"] is None:
        if cell["group"] is not None or not _text(cell.get("stimulus")):
            raise WorkshopError(f"{where} replays no set: it names its stimulus and no group")
    elif not isinstance(cell["set"], str) or not NAME.match(cell["set"]) or cell["group"] not in GROUPS:
        raise WorkshopError(f"{where} replays a set by its name and one group of " + ", ".join(GROUPS))
    arms = cell["arms"]
    if not isinstance(arms, list) or not arms or len(set(arms)) != len(arms) \
            or any(not isinstance(arm, str) or not NAME.match(arm) for arm in arms):
        raise WorkshopError(f"{where} names its arms, each once")
    if not _count(cell["repetitions"]) or cell["repetitions"] < 1:
        raise WorkshopError(f"{where} declares at least one repetition")
    duration = cell["duration"]
    if not isinstance(duration, dict) or set(duration) != {"of", "seconds"} or not _text(duration["of"]) \
            or not (duration["seconds"] is None or (_number(duration["seconds"]) and duration["seconds"] > 0)):
        raise WorkshopError(f"{where}: its duration says what one repetition replays, and the seconds it took in the "
                            "rehearsal or null before it")
    for name in ("paired_with", "shares_run_with"):
        other = cell.get(name)
        if other is not None and (not isinstance(other, str) or not NAME.match(other) or other == cell["id"]):
            raise WorkshopError(f"{where}: {name} names another cell or is null")
    if cell["status"] not in CELL_STATES:
        raise WorkshopError(f"{where} has the status {cell['status']!r}: a cell is " + " or ".join(CELL_STATES))
    if (cell["status"] != "planned") != _text(cell["reason"]) or (cell["status"] == "planned" and cell["reason"] is not None):
        raise WorkshopError(f"{where}: a blocked cell carries its reason, a withdrawn cell the decision that withdrew it, "
                            "and a planned cell none (rule 9)")
    labels = cell.get("labels") or []
    if not isinstance(labels, list) or len(set(labels)) != len(labels) \
            or any(not isinstance(label, str) or not NAME.match(label) for label in labels):
        raise WorkshopError(f"{where}: its labels are names, each once")
    # What it reports (rule 7): a latency is stated from a run of the native core.
    reports = cell["reports"]
    if not isinstance(reports, list) or not reports or len(set(reports)) != len(reports) \
            or any(name not in REPORTS for name in reports):
        raise WorkshopError(f"{where} reports one or more of " + ", ".join(REPORTS) + ", each once")
    if "latency" in reports and REFERENCE_LABEL not in labels:
        if axes.get("chain") == EXTERNAL_CHAIN:
            raise WorkshopError(f"{where} reports a latency of the chain {EXTERNAL_CHAIN}: its time per interval is "
                                "recorded beside no latency of this project")
        if axes.get("runtime") != "native" or axes.get("model") not in NATIVE_MODELS:
            raise WorkshopError(f"{where} reports a latency on the runtime {axes.get('runtime')!r} with the model "
                                f"{axes.get('model')!r}: a latency is stated from a run of the native core, which has a "
                                f"unit for {_some(NATIVE_MODELS)} (rule 7). A run on the Python reference reports its "
                                f"latency under the label {REFERENCE_LABEL}")
    if REFERENCE_LABEL in labels and axes.get("runtime") != "reference":
        raise WorkshopError(f"{where} carries the label {REFERENCE_LABEL} on the runtime {axes.get('runtime')!r}")
    for name in ("factors", "host_settings", "chain_settings"):
        _settings(cell, name, where)
    steps = cell["built_in"]
    if not isinstance(steps, list) or not steps or any(not isinstance(step, str) or not STEP.match(step) for step in steps):
        raise WorkshopError(f"{where} names the steps that build it, I-<nn>, or I-<nn>.5 for a half step")
    for name in ("stimulus", "chain_fit", "note"):
        if cell.get(name) is not None and not _text(cell[name]):
            raise WorkshopError(f"{where}: {name} is a text or absent")


# ---------------------------------------------------------------- pairs
def differences(first, second):
    """The keys in which two cells differ, sorted.

    An axis by its name. A factor of a step that is no registered axis as factor.<name>. A
    setting that belongs to one host or to one chain as host.<name> or chain.<name>: it is
    compared where both cells run that host or that chain, and is part of the entry where they
    do not. Where the chain differs, the axes that the external chain owns are not compared.
    Where the detector differs and one of the two is a statistic that fits no model, the axes
    model and heads are not compared: they are part of that entry. An axis that one cell names
    and the other does not is a difference.
    """
    mine, theirs = axes_of(first), axes_of(second)
    owned = CHAIN_OWNED if mine.get("chain") != theirs.get("chain") else ()
    if mine.get("detector") != theirs.get("detector") \
            and {mine.get("detector"), theirs.get("detector")} & set(STATISTIC_DETECTORS):
        owned = tuple(owned) + DETECTOR_OWNED
    found = [axis for axis in AXES if axis not in owned and mine.get(axis) != theirs.get(axis)]
    groups = [("factors", "factor", True), ("host_settings", "host", mine.get("host") == theirs.get("host")),
              ("chain_settings", "chain", mine.get("chain") == theirs.get("chain"))]
    for name, prefix, compared in groups:
        if not compared:
            continue
        a, b = first.get(name) or {}, second.get(name) or {}
        found += [f"{prefix}.{key}" for key in set(a) | set(b) if a.get(key) != b.get(key)]
    return sorted(found)


def check_pair(first, second, vary=None):
    """The one key in which a pair differs. Raises WorkshopError where it differs in none, in several or in another.

    vary is the list of keys that the family of the pair may vary, or None for any one key.
    """
    found = differences(first, second)
    names = f"the cells {first['id']} and {second['id']}"
    if not found:
        raise WorkshopError(f"{names} differ in no key: they are one cell and no pair")
    if len(found) > 1:
        raise WorkshopError(f"{names} differ in {' and '.join(found)}: a comparison changes one axis, and the pair "
                            "checker refuses another (rule 4)")
    if vary is not None and found[0] not in vary:
        raise WorkshopError(f"{names} differ in {found[0]}, and their family varies {_some(vary)}")
    return found[0]


# ---------------------------------------------------------------- the cell list
def families_of(protocol):
    return {family["id"]: family for family in protocol["families"]}


def check_cells(cells, protocol):
    """Every cell of a list against its protocol, and every pair. Returns the counts of the list."""
    families = families_of(protocol)
    by_id = {}
    for cell in cells:
        check_cell(cell, families)
        if cell["id"] in by_id:
            raise WorkshopError(f"the cell {cell['id']} is in the list twice")
        by_id[cell["id"]] = cell
    profiles, sets = protocol["cell_profiles"], protocol["sets"]
    pairs = []
    for cell in cells:
        where = f"the cell {cell['id']}"
        if cell["cell_profile"] not in profiles:
            raise WorkshopError(f"{where} names the cell profile {cell['cell_profile']}, which the protocol does not hold")
        if cell["set"] is not None:
            if cell["set"] not in sets:
                raise WorkshopError(f"{where} replays the set {cell['set']}, which the protocol does not hold")
            if sets[cell["set"]]["cell_profile"] != cell["cell_profile"]:
                raise WorkshopError(f"{where} is at {cell['cell_profile']} and replays the set {cell['set']}, which was "
                                    f"traced against {sets[cell['set']]['cell_profile']}: a set names its cell and is "
                                    "refused on another")
        family = families[cell["family"]]
        if cell["cell_profile"] not in family["at"]:
            raise WorkshopError(f"{where} is at {cell['cell_profile']}, and its family {cell['family']} is planned at "
                                f"{_some(family['at'])}")
        other = cell["paired_with"]
        if other is not None:
            if other not in by_id:
                raise WorkshopError(f"{where} is paired with {other}, which is no cell of the list")
            if by_id[other]["family"] != cell["family"]:
                raise WorkshopError(f"{where} is paired with {other} of the family {by_id[other]['family']}")
            pairs.append((cell["id"], other, check_pair(cell, by_id[other], family["vary"])))
        shared = cell.get("shares_run_with")
        if shared is not None:
            if shared not in by_id:
                raise WorkshopError(f"{where} shares the run of {shared}, which is no cell of the list")
            source = by_id[shared]
            if source.get("shares_run_with") is not None or differences(cell, source) \
                    or (cell["set"], cell["group"]) != (source["set"], source["group"]):
                raise WorkshopError(f"{where} shares the run of {shared}: the two name the same entries, set and group, "
                                    "and the run is executed by the cell that shares none")
    counts = {name: {"cells": 0, "pairs": 0, "blocked": 0} for name in families}
    for cell in cells:
        counts[cell["family"]]["cells"] += 1
        counts[cell["family"]]["blocked"] += cell["status"] == "blocked"
    for first, _, _ in pairs:
        counts[by_id[first]["family"]]["pairs"] += 1
    for name, family in families.items():
        mine = [cell for cell in cells if cell["family"] == name]
        if not mine:
            raise WorkshopError(f"the family {name} has no cell: a claim without a cell is rewritten before the freeze")
        if family["vary"] == ["arm"]:
            short = [cell["id"] for cell in mine if len(cell["arms"]) < 2]
            if short:
                raise WorkshopError(f"the family {name} compares the arms of a cell, and the cell {short[0]} has one")
        elif not counts[name]["pairs"]:
            raise WorkshopError(f"the family {name} varies {_some(family['vary'])} and holds no pair")
    paths = {path: sum(path in cell["ota_path"] for cell in cells) for path in OTA_PATHS}
    return {"cells": len(cells), "planned": sum(cell["status"] == "planned" for cell in cells),
            "blocked": sum(cell["status"] == "blocked" for cell in cells),
            "withdrawn": sum(cell["status"] == "withdrawn" for cell in cells), "pairs": len(pairs),
            "shared_runs": sum(cell.get("shares_run_with") is not None for cell in cells),
            "varied": {key: sum(1 for _, _, found in pairs if found == key) for key in sorted({p[2] for p in pairs})},
            "by_family": counts, "by_path": paths,
            "by_profile": {name: sum(cell["cell_profile"] == name for cell in cells) for name in sorted(profiles)},
            "blocked_cells": [{"id": cell["id"], "reason": cell["reason"]} for cell in cells if cell["status"] == "blocked"]}


# ---------------------------------------------------------------- entries of a set
def protocol_sha256(protocol):
    """The hash that names a protocol: of everything it holds but its seal.

    A slot of OPEN_SLOTS that says until when it stays open is hashed without its path and its
    hash, so that the step which fills it leaves the name of the protocol as it was: filling a
    declared slot is no new version, and a changed threshold, split or rule is.
    """
    held = {key: value for key, value in protocol.items() if key != "seal"}
    for name in OPEN_SLOTS:
        slot = held.get(name)
        if isinstance(slot, dict) and _text(slot.get("open_until")):
            held[name] = {key: value for key, value in slot.items() if key not in ("path", "sha256")}
    records = held.get("records")
    if isinstance(records, dict) and any(isinstance(slot, dict) and _text(slot.get("open_until"))
                                         for slot in records.values()):
        held["records"] = {name: ({key: value for key, value in slot.items() if key != "sha256"}
                                  if isinstance(slot, dict) and _text(slot.get("open_until")) else slot)
                           for name, slot in records.items()}
    return sha256_of(held)


def frozen_sha256(protocol):
    """The hash of a frozen protocol, or None where it is a draft or its seal does not hold."""
    seal = protocol.get("seal")
    if protocol.get("status") != "frozen" or not isinstance(seal, dict) or seal.get("sha256") != protocol_sha256(protocol):
        return None
    return seal["sha256"]


_NAMED = [None]


def name_protocol(sha256):
    """A run of the campaign names the frozen protocol for its process, once. Returns the name.

    A tool of a build step reads a set through research_set.rows_of and names nothing, so it
    reads the open groups alone. The runner of I-15 starts a process for a unit of the campaign,
    and that process names the frozen protocol here before it loads a tool: check_read then
    holds every read of the group held_out to this name. None takes the name back.
    """
    if sha256 is not None and not SHA256.match(str(sha256)):
        raise WorkshopError(f"a run names the frozen protocol by its SHA-256, and {sha256!r} is none")
    _NAMED[0] = sha256
    return sha256


def named_protocol():
    """The frozen protocol that this process named, or None."""
    return _NAMED[0]


def draft_of(protocol):
    """The draft that a protocol was frozen from. A protocol that is a draft is returned as a copy of itself.

    Everything that a freeze fills is emptied again: the status, the seal, the hashes of the
    records beside the protocol, the comparisons, the slots of the runner and of the reduction,
    the primary endpoint and what the field of the campaign gained. The unit modules of the
    build steps form their test trees from it, so that a case that needs a draft holds before
    the freeze of the tree and after it. It is no way back from a freeze: a change behind the
    seal is a new version.
    """
    made = copy.deepcopy(protocol)
    if made.get("status") == "draft":
        return made
    made.update(status="draft", seal=None, comparisons=[])
    for slot in made["records"].values():
        slot["sha256"] = None
        slot.pop("open_until", None)
    made["runner"] = dict({key: value for key, value in made["runner"].items() if key != "files"}, sha256=None)
    made["reduction"] = dict({key: value for key, value in made["reduction"].items() if key != "open_until"},
                             path=None, sha256=None)
    made["primary_endpoint"] = {"deadline": None, "reason": None,
                                "fixed": "at the freeze, from validation runs: d_slot or d_period of the levels"}
    field = made.get(CAMPAIGN_FIELD)
    if isinstance(field, dict):
        field["lists"] = dict(field["lists"], sha256=None)
        for name in ("rehearsal", "comparisons", "frozen_utc", "cut", "derived_levels"):
            field.pop(name, None)
    return made


def check_read(group, protocol, named_sha256=None):
    """May a run read this group of a set? Raises WorkshopError where it may not (rule 1).

    Training and validation entries are read by every step. held_out is read only by a run that
    names the frozen protocol by its hash: in this call, or once for its process by
    name_protocol. reserve is read by no run of version 1.
    """
    if named_sha256 is None:
        named_sha256 = _NAMED[0]
    if group not in GROUPS:
        raise WorkshopError(f"{group!r} is no group of a set: " + ", ".join(GROUPS))
    if group in OPEN_GROUPS:
        return
    if group == "reserve" and protocol.get("version") == 1:
        raise WorkshopError("the group reserve is read by no run of protocol version 1: a change that the analysis asks "
                            "for is a new version, graded on it")
    frozen = frozen_sha256(protocol)
    if frozen is None:
        raise WorkshopError(f"the group {group} is read only under the frozen protocol, and protocol {protocol.get('protocol')} "
                            f"version {protocol.get('version')} is {protocol.get('status')!r}"
                            + ("" if protocol.get("status") != "frozen" else " with a seal that does not hold"))
    if named_sha256 != frozen:
        raise WorkshopError(f"the group {group} is read only by a run that names the frozen protocol by its hash: the "
                            f"run names {named_sha256!r}, and the protocol is {frozen[:16]}")


# ---------------------------------------------------------------- the operating point and the levels
def operating_point(negatives, target=FALSE_ALARM_TARGET, expected_alerts=EXPECTED_ALERTS):
    """What a count of eligible validation negatives resolves under rule 2.

    The rule needs as many negatives as leave the target the expected alerts: 500 for 0.01 and
    five. An arm with fewer resolves the finest target that leaves it that many, expected alerts
    over negatives, and is not ranked beside an arm at another target. An arm with fewer
    negatives than expected alerts resolves none.
    """
    if not _count(negatives) or negatives < 0 or not _count(expected_alerts) or expected_alerts < 1 \
            or not _number(target) or not 0 < target < 1:
        raise WorkshopError("an operating point takes a count of negatives, a target between 0 and 1 and a count of "
                            "expected alerts")
    wanted = Fraction(str(target))
    needed = math.ceil(Fraction(expected_alerts) / wanted)
    if negatives >= needed:
        resolved = wanted
    elif negatives >= expected_alerts:
        resolved = Fraction(expected_alerts, negatives)
    else:
        resolved = None
    return {"target": float(wanted), "expected_alerts": expected_alerts, "negatives": negatives, "needed": needed,
            "meets": negatives >= needed, "resolved_target": None if resolved is None else float(resolved),
            "ranked_at_target": negatives >= needed}


def require_target(negatives, target=FALSE_ALARM_TARGET, expected_alerts=EXPECTED_ALERTS):
    """Refuse a count of validation negatives that does not resolve the target, with the count the rule needs."""
    found = operating_point(negatives, target, expected_alerts)
    if not found["meets"]:
        finest = "no target" if found["resolved_target"] is None else \
            f"the target {found['resolved_target']:.4g}, with {expected_alerts} expected alerts"
        raise WorkshopError(f"{negatives} eligible validation negatives do not resolve the target {found['target']:g}: the "
                            f"rule needs {found['needed']} of them. They resolve {finest}, and an arm at another target "
                            "is not ranked beside the others (rule 2)")
    return found


def slot_us(subcarrier_spacing_khz):
    """The duration of one slot in microseconds: one millisecond at 15 kHz, halved with every doubling."""
    if subcarrier_spacing_khz not in SUBCARRIER_SPACINGS_KHZ:
        raise WorkshopError(f"{subcarrier_spacing_khz!r} kHz is no subcarrier spacing of " + ", ".join(
            str(value) for value in SUBCARRIER_SPACINGS_KHZ))
    return Fraction(1000 * 15, subcarrier_spacing_khz)


def _us(value):
    return int(value) if value.denominator == 1 else float(value)


def deadlines(subcarrier_spacing_khz, tdd_period_slots):
    """What the air interface fixes (rule 3), in microseconds: the allowance of the radio from the release of a slot,
    and the two deadlines of a sensing decision after the last sample of its window."""
    if not _count(tdd_period_slots) or tdd_period_slots < 1:
        raise WorkshopError("a TDD period holds one slot or more")
    slot = slot_us(subcarrier_spacing_khz)
    return {"slot_us": _us(slot), "radio_allowance_us": _us(slot), "d_slot_us": _us(slot),
            "d_period_us": _us(slot * tdd_period_slots)}


def check_levels(levels):
    """The declared levels of protocol W. Every figure follows from the numerology the record states."""
    required = ("schema", "protocol", "status", "declared", "numerology", "radio_allowance", "sensing_deadlines",
                "primary_deadline", "false_alarm", "reporting", "replaced_by")
    _fields(levels, required, ("note",), "the levels")
    if levels["schema"] != LEVELS_SCHEMA or levels["protocol"] != PROTOCOL_NAME:
        raise WorkshopError(f"the levels are no {LEVELS_SCHEMA} object of protocol {PROTOCOL_NAME}")
    if levels["status"] not in LEVEL_STATES:
        raise WorkshopError(f"the levels carry the status {levels['status']!r}: they are " + " or ".join(LEVEL_STATES)
                            + ", and the calibrated levels of S4.6 are the twin's")
    numerology = levels["numerology"]
    _fields(numerology, ("subcarrier_spacing_khz", "tdd_pattern", "tdd_period_slots", "cells"), (), "the numerology")
    if len(str(numerology["tdd_pattern"])) != numerology["tdd_period_slots"]:
        raise WorkshopError(f"the TDD pattern {numerology['tdd_pattern']!r} does not hold "
                            f"{numerology['tdd_period_slots']} slots")
    wanted = deadlines(numerology["subcarrier_spacing_khz"], numerology["tdd_period_slots"])
    allowance, sensing = levels["radio_allowance"], levels["sensing_deadlines"]
    if not isinstance(sensing, dict) or set(sensing) != {"d_slot", "d_period"}:
        raise WorkshopError("a sensing decision has two deadlines, d_slot and d_period")
    stated = {"radio_allowance_us": (allowance, "release"), "d_slot_us": (sensing["d_slot"], "last_sample"),
              "d_period_us": (sensing["d_period"], "last_sample")}
    for name, (level, origin) in stated.items():
        _fields(level, ("us", "from", "inclusive", "basis"), (), f"the level {name}")
        if level["us"] != wanted[name] or level["from"] != origin or level["inclusive"] is not True \
                or not _text(level["basis"]):
            raise WorkshopError(f"the level {name} is {level['us']!r} us from the {level['from']}: at "
                                f"{numerology['subcarrier_spacing_khz']} kHz and {numerology['tdd_period_slots']} slots "
                                f"per period the air interface fixes {wanted[name]} us from the {origin}, inclusive, "
                                "with its basis")
    if levels["primary_deadline"] not in (None, "d_slot", "d_period"):
        raise WorkshopError("the primary deadline is d_slot or d_period, or null until the freeze fixes it")
    alarm = levels["false_alarm"]
    _fields(alarm, ("target", "per", "expected_alerts", "needs_validation_negatives", "threshold", "basis"), (),
            "the false-alarm level")
    point = operating_point(0, alarm["target"], alarm["expected_alerts"])
    if alarm["needs_validation_negatives"] != point["needed"]:
        raise WorkshopError(f"a target of {alarm['target']} with {alarm['expected_alerts']} expected alerts needs "
                            f"{point['needed']} validation negatives, and the levels say "
                            f"{alarm['needs_validation_negatives']!r}")
    if not DATE.match(str(levels["declared"])):
        raise WorkshopError("the levels carry the date they were declared on")
    return dict(wanted, status=levels["status"], grades=grades(levels), false_alarm_target=alarm["target"],
                needs_validation_negatives=point["needed"], primary_deadline=levels["primary_deadline"])


def grades(levels):
    """Do these levels grade in protocol W? Only the status declared does: a proposed level is measured against,
    reported, and grades nothing."""
    return levels.get("status") == GRADING_STATE and levels.get("protocol") == PROTOCOL_NAME


# ---------------------------------------------------------------- the claim map
def check_claims(claims, protocol):
    """The claim map: every family supports one claim, and every entry names its claim, its runs and its inputs."""
    _fields(claims, ("schema", "protocol", "status", "claims", "entries"), ("not_claimed", "note"), "the claim map")
    if claims["schema"] != CLAIMS_SCHEMA or claims["protocol"] != PROTOCOL_NAME:
        raise WorkshopError(f"the claim map is no {CLAIMS_SCHEMA} object of protocol {PROTOCOL_NAME}")
    if claims["status"] not in PROTOCOL_STATES:
        raise WorkshopError("the claim map is " + " or ".join(PROTOCOL_STATES))
    families = families_of(protocol)
    stated, held = {}, {}
    for claim in claims["claims"]:
        _fields(claim, ("id", "title", "states", "families"), ("evidence",), "a claim")
        if not isinstance(claim["id"], str) or not CLAIM.match(claim["id"]) or claim["id"] in stated:
            raise WorkshopError(f"a claim is C<n> or E, once: {claim['id']!r}")
        if not _text(claim["title"]) or not _text(claim["states"]):
            raise WorkshopError(f"the claim {claim['id']} has a title and says what it states")
        stated[claim["id"]] = claim
        for family in claim["families"]:
            if family not in families:
                raise WorkshopError(f"the claim {claim['id']} names the family {family}, which the protocol does not hold")
            if family in held:
                raise WorkshopError(f"the family {family} supports the claims {held[family]} and {claim['id']}")
            if families[family]["claim"] != claim["id"]:
                raise WorkshopError(f"the claim map gives the family {family} to {claim['id']}, and the protocol to "
                                    f"{families[family]['claim']}")
            held[family] = claim["id"]
    missing = sorted(set(families) - set(held))
    if missing:
        raise WorkshopError(f"the family {missing[0]} supports no claim of the map")
    empty = [name for name, claim in stated.items() if name != "E" and not claim["families"]]
    if empty:
        raise WorkshopError(f"the claim {empty[0]} has no family: without a cell it is rewritten before the freeze")
    seen = set()
    for entry in claims["entries"]:
        _fields(entry, ("id", "kind", "claim", "cells", "state", "runs", "inputs_sha256", "source"), ("label", "note"),
                "an entry of the claim map")
        where = f"the entry {entry['id']!r}"
        if not isinstance(entry["id"], str) or not NAME.match(entry["id"]) or entry["id"] in seen:
            raise WorkshopError(f"{where} has a name of its own")
        seen.add(entry["id"])
        if entry["kind"] not in ENTRY_KINDS or entry["claim"] not in stated or entry["state"] not in ENTRY_STATES:
            raise WorkshopError(f"{where} is a " + ", ".join(ENTRY_KINDS) + " of a claim of the map, declared or bound")
        if not isinstance(entry["cells"], list) or not isinstance(entry["runs"], list) or not _text(entry["source"]):
            raise WorkshopError(f"{where} names its cells, its runs and the tool that makes it")
        bound = entry["state"] == "bound"
        inputs = entry["inputs_sha256"]
        if bound and (not entry["runs"] or not isinstance(inputs, dict) or not inputs
                      or any(not SHA256.match(str(value)) for value in inputs.values())):
            raise WorkshopError(f"{where} is bound and names no run or no hash of its inputs: a number without its run is "
                                "not in the paper")
        if not bound and inputs is not None:
            raise WorkshopError(f"{where} is declared and holds hashes: an entry is bound with its runs and its inputs")
        if claims["status"] == "frozen" and not bound:
            raise WorkshopError(f"{where} is declared in a frozen claim map: every number of the paper is bound")
    return {"claims": len(stated), "entries": len(claims["entries"]),
            "bound": sum(entry["state"] == "bound" for entry in claims["entries"]),
            "families_by_claim": {name: list(claim["families"]) for name, claim in stated.items()}}


# ---------------------------------------------------------------- tables of the accepted environment
def check_number(number, where):
    """A number of a table names its run and the hash of the file it was read from."""
    _fields(number, ("name", "value", "unit", "run", "file", "sha256", "pointer"), ("note",), f"a number of {where}")
    said = f"the number {number['name']!r} of {where}"
    if not _text(number["name"]):
        raise WorkshopError(f"a number of {where} has no name")
    if not _text(number["run"]):
        raise WorkshopError(f"{said} names no run: a number without its run is refused")
    if not _text(number["file"]) or not SHA256.match(str(number["sha256"])):
        raise WorkshopError(f"{said} names no file or no hash of it: a number is read from a file of its run, by hash")
    if number["value"] is None or isinstance(number["value"], (dict, list)):
        raise WorkshopError(f"{said} holds no value")


def check_tables(record):
    """The tables of the accepted environment: every number with its run and its hash, under the label that says
    what they are. Returns the counts."""
    _fields(record, ("schema", "label", "graded", "tables"), ("host", "utc", "runs_directory", "config_sha256", "grades",
                                                              "tools"), "the tables")
    if record["schema"] != TABLES_SCHEMA or record["label"] != TABLE_LABEL or record["graded"] is not False:
        raise WorkshopError(f"the tables are a {TABLES_SCHEMA} object under the label {TABLE_LABEL!r}, and grade nothing")
    seen, numbers = set(), 0
    for table in record["tables"]:
        _fields(table, ("id", "title", "ticket", "status", "reason", "label", "runs", "numbers", "rows", "columns"),
                ("notes", "says"), "a table")
        where = f"the table {table['id']!r}"
        if not isinstance(table["id"], str) or not NAME.match(table["id"]) or table["id"] in seen:
            raise WorkshopError(f"{where} has a name of its own")
        seen.add(table["id"])
        if table["status"] not in TABLE_STATES or table["label"] != TABLE_LABEL:
            raise WorkshopError(f"{where} is made or blocked, under the label {TABLE_LABEL!r}")
        if table["status"] == "blocked":
            if not _text(table["reason"]) or table["numbers"]:
                raise WorkshopError(f"{where} is blocked: it carries its reason and no number (rule 9)")
            continue
        if table["reason"] is not None or not table["numbers"] or not table["runs"]:
            raise WorkshopError(f"{where} is made: it names its runs and holds its numbers")
        for number in table["numbers"]:
            check_number(number, where)
            if number["run"] not in table["runs"]:
                raise WorkshopError(f"the number {number['name']!r} of {where} names the run {number['run']}, which the "
                                    "table does not list")
        numbers += len(table["numbers"])
    return {"tables": len(record["tables"]), "made": sum(table["status"] == "made" for table in record["tables"]),
            "blocked": sum(table["status"] == "blocked" for table in record["tables"]), "numbers": numbers}


# ---------------------------------------------------------------- the protocol
def _slot(slot, where, frozen):
    if not isinstance(slot, dict) or "sha256" not in slot:
        raise WorkshopError(f"{where} has a slot for its hash")
    if slot["sha256"] is None:
        if frozen:
            raise WorkshopError(f"{where} has an empty slot in a frozen protocol: the freeze fills every hash")
    elif not SHA256.match(str(slot["sha256"])):
        raise WorkshopError(f"{where} holds no SHA-256 in its slot")


def check_protocol(protocol, directory=None):
    """The protocol record. With directory, the records it names are read beside it and compared with their slots."""
    required = ("schema", "protocol", "version", "status", "title", "plan", "drafted", "due", "records", "registry",
                "groups", "hosts", "cell_profiles", "sets", "artifacts", "engines", "runner", "reduction", "families",
                "comparisons", "decision_rule", "resampling", "primary_endpoint", "cut_order", "not_cut", "ota_paths",
                "seal")
    _fields(protocol, required, ("note", CAMPAIGN_FIELD), "the protocol")
    if protocol["schema"] != PROTOCOL_SCHEMA or protocol["protocol"] != PROTOCOL_NAME:
        raise WorkshopError(f"the protocol is no {PROTOCOL_SCHEMA} object of protocol {PROTOCOL_NAME}")
    if not _count(protocol["version"]) or protocol["version"] < 1 or protocol["status"] not in PROTOCOL_STATES:
        raise WorkshopError("the protocol has a version from 1 and is " + " or ".join(PROTOCOL_STATES))
    frozen = protocol["status"] == "frozen"
    if protocol["registry"].get("page") != REGISTRY_PAGE or protocol["registry"].get("axes") != list(AXES):
        raise WorkshopError(f"the protocol names the registry {REGISTRY_PAGE} with its axes in order: " + ", ".join(AXES))
    if protocol["groups"].get("names") != list(GROUPS) or protocol["ota_paths"] != list(OTA_PATHS):
        raise WorkshopError("the protocol names the groups " + ", ".join(GROUPS) + " and the paths " + ", ".join(OTA_PATHS))
    if set(protocol["records"]) != set(RECORDS):
        raise WorkshopError("the protocol names the records " + ", ".join(RECORDS))
    for name, (path, schema) in RECORDS.items():
        slot = protocol["records"][name]
        if slot.get("path") != path or slot.get("schema") != schema:
            raise WorkshopError(f"the record {name} of the protocol is {path}, a list or an object of {schema}")
        opened = slot.get("open_until") is not None
        if opened and (name not in OPEN_RECORDS or not _text(slot["open_until"])):
            raise WorkshopError(f"the record {name} says that its slot stays open: only {_some(OPEN_RECORDS)} may, with "
                                "the step that fills it")
        _slot(slot, f"the record {name}", frozen and not opened)
    for name, profile in protocol["cell_profiles"].items():
        if name not in AXES["cell"]:
            raise WorkshopError(f"the cell profile {name} is no entry of the axis cell")
        _slot(profile, f"the cell profile {name}", frozen)
    for name, entry in protocol["sets"].items():
        if not NAME.match(name) or entry.get("cell_profile") not in protocol["cell_profiles"] \
                or entry.get("source") not in AXES["source"] and not isinstance(entry.get("source"), list):
            raise WorkshopError(f"the set {name} names its cell profile and its source")
        _slot(entry, f"the set {name}", frozen and not entry.get("blocked"))
        if "splits_sha256" not in entry or (frozen and not entry.get("blocked") and entry["splits_sha256"] is None):
            raise WorkshopError(f"the set {name} has a slot for the hash of its splits, filled at the freeze")
    for name in ("runner", "reduction"):
        slot = protocol[name]
        opened = isinstance(slot, dict) and slot.get("open_until") is not None
        if opened and (name not in OPEN_SLOTS or not _text(slot["open_until"])):
            raise WorkshopError(f"the {name} says that its slot stays open: only {_some(OPEN_SLOTS)} may, with the step "
                                "that fills it")
        _slot(slot, f"the {name}", frozen and not opened)
    if protocol.get(CAMPAIGN_FIELD) is not None and not isinstance(protocol[CAMPAIGN_FIELD], dict):
        raise WorkshopError(f"the field {CAMPAIGN_FIELD} of the protocol is an object: what I-15 wrote for the campaign")
    families, seen = protocol["families"], set()
    if not isinstance(families, list) or not families:
        raise WorkshopError("the protocol holds its families")
    for family in families:
        _fields(family, ("id", "title", "claim", "vary", "freeze", "at", "built_in", "required"),
                ("measured_in", "note", "cut", "common_target"), "a family")
        if not isinstance(family["id"], str) or not FAMILY.match(family["id"]) or family["id"] in seen:
            raise WorkshopError(f"a family is F<n>, once: {family['id']!r}")
        seen.add(family["id"])
        vary = family["vary"]
        if not isinstance(vary, list) or not vary or not CLAIM.match(str(family["claim"])) or family["claim"] == "E":
            raise WorkshopError(f"the family {family['id']} supports a claim C<n> and varies one key or more")
        for key in vary:
            head, _, tail = str(key).partition(".")
            if key != "arm" and key not in AXES and not (head in ("factor", "host", "chain") and NAME.match(tail or "-")):
                raise WorkshopError(f"the family {family['id']} varies {key!r}: an axis of the registry, a factor.<name>, a "
                                    "host.<name>, a chain.<name> or arm")
        at = family["at"]
        if not isinstance(at, list) or not at or any(name not in protocol["cell_profiles"] for name in at):
            raise WorkshopError(f"the family {family['id']} names the cell profiles it is planned at, of those the protocol "
                                "holds")
        common = family.get("common_target")
        if common is not None and (not isinstance(common, dict) or set(common) != {"alerts", "of"}
                                   or not _count(common["alerts"]) or not _count(common["of"])
                                   or not 0 < common["alerts"] < common["of"]):
            raise WorkshopError(f"the family {family['id']} states its common target as alerts of a count of "
                                "target-absent windows: a second target that every entry of the family resolves (rule 2)")
        if not isinstance(family["required"], bool) or not _text(family["freeze"]) or not _text(family["title"]) \
                or any(not STEP.match(str(step)) for step in family["built_in"]):
            raise WorkshopError(f"the family {family['id']} says what it freezes, which steps build it and whether a claim "
                                "stands without it")
    rule, sampling = protocol["decision_rule"], protocol["resampling"]
    if not _number(rule.get("confidence")) or not 0 < rule["confidence"] < 1 or not _text(rule.get("claimed_where")):
        raise WorkshopError("the decision rule states its confidence and where a difference is claimed")
    if not _count(sampling.get("seed")) or not _count(sampling.get("count")) or sampling["count"] < 1 \
            or sampling.get("unit") != "episode" or sampling.get("confidence") != rule["confidence"]:
        raise WorkshopError("the resampling is over episodes, with its seed and its count in the protocol and the "
                            "confidence of the decision rule (rule 5)")
    endpoint = protocol["primary_endpoint"]
    both = endpoint.get("deadline") is None and endpoint.get("stated_at") == BOTH_DEADLINES
    if endpoint.get("deadline") not in (None, "d_slot", "d_period") \
            or (endpoint.get("stated_at") is not None and not both) \
            or (frozen and (not _text(endpoint.get("reason")) or (endpoint.get("deadline") is None and not both))):
        raise WorkshopError("the primary endpoint names d_slot or d_period with its reason, fixed at the freeze; or it "
                            "names none, with its reason, and says that every endpoint is stated at both: stated_at "
                            f"{BOTH_DEADLINES} (rule 3)")
    if frozen and frozen_sha256(protocol) is None:
        raise WorkshopError("the protocol is frozen and its seal does not hold: the hash of a frozen protocol is the hash "
                            "of everything it holds but the seal")
    if not frozen and protocol["seal"] is not None:
        raise WorkshopError("a draft carries no seal")
    facts = {"protocol": protocol["protocol"], "version": protocol["version"], "status": protocol["status"],
             "families": len(families), "required_families": sum(family["required"] for family in families),
             "sets": len(protocol["sets"]), "cell_profiles": len(protocol["cell_profiles"]),
             "sha256": protocol_sha256(protocol),
             "empty_slots": sum(slot["sha256"] is None for slot in list(protocol["records"].values())
                                + list(protocol["cell_profiles"].values()) + list(protocol["sets"].values())
                                + [protocol["runner"], protocol["reduction"]]),
             "open_slots": [name for name in OPEN_SLOTS if protocol[name].get("open_until") is not None
                            and protocol[name]["sha256"] is None]}
    if directory is not None:
        directory = Path(directory)
        for name, (path, _) in RECORDS.items():
            if not (directory / path).is_file():
                raise WorkshopError(f"the protocol names {path}, which is not beside it in {directory}")
            held, found = protocol["records"][name]["sha256"], file_sha256(directory / path)
            if held is not None and held != found and protocol["records"][name].get("open_until") is None:
                raise WorkshopError(f"{path} has the hash {found[:16]} and the protocol holds {held[:16]} for it: a "
                                    "changed record is a new version")
    return facts


# ---------------------------------------------------------------- the four records of a directory
class Records:
    """The records of protocol W as a directory holds them, read and not yet checked."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.protocol = load_json(self.directory / PROTOCOL_FILE)
        self.cells = load_cells(self.directory / CELLS_FILE)
        self.levels = load_json(self.directory / LEVELS_FILE)
        self.claims = load_json(self.directory / CLAIMS_FILE)

    def hashes(self):
        return {name: file_sha256(self.directory / name) for name in (PROTOCOL_FILE, CELLS_FILE, LEVELS_FILE, CLAIMS_FILE)}


def check_records(records):
    """Every record of a directory against the others. Returns what each check counted. Raises WorkshopError."""
    if not isinstance(records.protocol, dict) or not isinstance(records.protocol.get("families"), list):
        raise WorkshopError("the protocol holds no families")
    made = {"protocol": check_protocol(records.protocol, records.directory)}
    made["cells"] = check_cells(records.cells, records.protocol)
    made["levels"] = check_levels(records.levels)
    made["claims"] = check_claims(records.claims, records.protocol)
    return made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("validate", "hash"))
    parser.add_argument("directory", nargs="?", default="experiments/infocom_ws", type=Path)
    args = parser.parse_args(argv)
    try:
        records = Records(args.directory)
        if args.command == "hash":
            for name, digest in records.hashes().items():
                print(f"{digest}  {args.directory / name}")
            print(f"{protocol_sha256(records.protocol)}  protocol {records.protocol.get('protocol')} version "
                  f"{records.protocol.get('version')}, {records.protocol.get('status')}, without its seal")
            return 0
        made = check_records(records)
    except WorkshopError as error:
        print(f"FAIL  {error}")
        return 1
    cells, levels = made["cells"], made["levels"]
    print(f"PASS  protocol {made['protocol']['protocol']} version {made['protocol']['version']}, "
          f"{made['protocol']['status']}: {made['protocol']['families']} families, {made['protocol']['empty_slots']} empty "
          "slots")
    print(f"PASS  {cells['cells']} cells, {cells['planned']} planned, {cells['blocked']} blocked and {cells['withdrawn']} "
          f"withdrawn, {cells['pairs']} pairs "
          f"that each differ in one key; {cells['by_path'][TWIN_ONLY]} stay in the twin")
    print(f"PASS  levels {levels['status']}: allowance {levels['radio_allowance_us']} us, d_slot {levels['d_slot_us']} us, "
          f"d_period {levels['d_period_us']} us, target {levels['false_alarm_target']} on "
          f"{levels['needs_validation_negatives']} validation negatives; they grade: {levels['grades']}")
    print(f"PASS  {made['claims']['claims']} claims, {made['claims']['entries']} entries, {made['claims']['bound']} bound")
    return 0


if __name__ == "__main__":
    sys.exit(main())
