"""The six further sources: their study, their rows and their checker (implementation index I-09).

A lean pass of Sprint 6.9, selector channel_sources, behind the source srs of I-07. The sources
ssb, pdsch_dmrs, pdcch_dmrs, pucch_dmrs, csi_rs and prs are staged at both cells from the
generators of the pin and replayed offline, and each is one entry of the factor of family F3:

  ws-further-sources/v1   the declared study of the step: the sets, the order of the sources,
                          the plane a downlink source is observed through, the quantization of
                          the received grid, the comb that the chain reads of each source, the
                          window, the chain, the two targets, the floor and the quick job
  source-row/v1           one source at one cell, as I-07 defines the record: the digest of its
                          mask, its band, its pilots, its cadence, its nominal resolution and
                          ambiguity in delay and Doppler, the processor that wrote it, the
                          evidence it yields and its eligible counts. It carries no detection
  source-chain-row/v1     the delay-Doppler chain on one source at one cell: its window with the
                          acquisition time, its operating point at the target that its
                          validation negatives resolve and at the common target, its counts by
                          noise level and clutter state, its area under the curve against the
                          floor of rule 14, and an oracle row on the stored channel beside it
  source-family/v1        the entries of F3 at one cell side by side, with the control entry
                          pusch_dmrs of I-06.5 and the entry srs of I-08 read from their jobs

A source reports accuracy alone (rule 7 of the study): no row holds a latency. A row of a
downlink source carries the label simulated_reception: it is observed at the position of the UE
through one receive plane, by reciprocity of the stored channel, and no receiver of a UE ran.

Standard library only.
"""

import hashlib
import json
import math

from ..sensing.sources import further
from . import workshop as ws

INDEX, SELECTOR, TICKETS, FAMILY = "I-09", "channel_sources", ("S6.9",), "F3"
STUDY_SCHEMA = "ws-further-sources/v1"
ROW_SCHEMA = "source-row/v1"
MATRIX_SCHEMA = "source-matrix/v1"
CHAIN_ROW_SCHEMA = "source-chain-row/v1"
CHAINS_SCHEMA = "source-chains/v1"
FAMILY_SCHEMA = "source-family/v1"
SOURCES = further.NAMES
CONTROL_SOURCE, SRS_SOURCE = "pusch_dmrs", "srs"
ENTRIES = (CONTROL_SOURCE, SRS_SOURCE) + SOURCES
CELL_SHORT = {"demo_20mhz": "20", "ota_100mhz": "100"}
STATES = ("staged", "blocked")
DOWNLINK_LABEL = "simulated_reception"
CHAIN = "delay_doppler"
READ_STAGE, ORACLE_STAGE = "o2_pilot_ls", ws.TRUTH_STAGE
QUANTIZATIONS = ("complex_bf16",)
BYTES = {"complex64": 8}
LABEL = "staged and offline, build acceptance on training and validation entries: nothing is graded"
STUDY_FIELDS = ("schema", "index", "selector", "tickets", "status", "family", "sources", "cells", "replay", "view",
                "window", "chain", "targets", "floor", "oracle_stage", "control", "probe", "cost", "entries", "readings",
                "note")
REPLAY_FIELDS = ("data_root", "records", "adapter_build", "entries_per_part", "downlink_plane", "quantization",
                 "timeout_s")
CHAIN_FIELDS = ("static", "delay", "doppler", "doppler_grid", "delay_bins", "floor_db", "min_valid_fraction", "budget_of")
ROW_FIELDS = ("schema", "index", "source", "cell", "set", "entry", "state", "reason", "link_direction", "observed_at",
              "labels", "mask", "band", "cadence", "resolution", "processor", "evidence", "eligible", "view", "controls",
              "inputs", "label")
CHAIN_ROW_FIELDS = ("schema", "index", "id", "role", "family", "cells", "source", "cell", "set", "group", "state", "reason",
                    "link_direction", "labels", "chain", "stage", "reads", "window", "view", "band", "operating_point",
                    "detection", "common", "by_condition", "area_under_curve", "floor", "under_floor", "made_of", "label",
                    "graded")


class FurtherSourcesError(ValueError):
    """A study, a row or a table of the further sources violates the documented interface. The message says why."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _fields(value, fields, name):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise FurtherSourcesError(f"{name} requires exactly {', '.join(fields)}")
    return value


def _count(value, name, low=0, high=10 ** 9):
    if type(value) is not int or not low <= value <= high:
        raise FurtherSourcesError(f"{name} must be an integer from {low} to {high}")
    return value


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value.isascii()


# ---------------------------------------------------------------- the study
def check_study(study):
    """The declared study of the step. Returns it. It is an input of the plan hash of a job."""
    _fields(study, STUDY_FIELDS, "a study of the further sources")
    if study["schema"] != STUDY_SCHEMA or study["index"] != INDEX or study["selector"] != SELECTOR \
            or list(study["tickets"]) != list(TICKETS) or study["family"] != FAMILY or study["status"] != "declared":
        raise FurtherSourcesError(f"the study is no declared {STUDY_SCHEMA} record of {INDEX}, selector {SELECTOR}, "
                                  f"family {FAMILY}")
    if list(study["sources"]) != list(SOURCES):
        raise FurtherSourcesError("the study names the six sources in the order of the card: " + ", ".join(SOURCES)
                                  + ". All six are required, and a day that is lost costs the last source at the second "
                                    "cell")
    cells = study["cells"]
    if not isinstance(cells, dict) or list(cells) != list(CELL_SHORT):
        raise FurtherSourcesError("the study names both cells, demo_20mhz and ota_100mhz, in that order: a source is "
                                  "staged at both and the two are never pooled (rule 8)")
    for name, chosen in cells.items():
        _fields(chosen, ("set", "config"), f"the cell {name} of the study")
    replay = _fields(study["replay"], REPLAY_FIELDS, "the replay of the study")
    _count(replay["entries_per_part"], "entries_per_part", 1, 1000)
    _count(replay["downlink_plane"], "downlink_plane", 0, 15)
    _count(replay["timeout_s"], "timeout_s", 10, 86400)
    if replay["quantization"] not in QUANTIZATIONS:
        raise FurtherSourcesError("the replay declares the quantization of the received grid: " + ", ".join(QUANTIZATIONS))
    view = study["view"]
    if not isinstance(view, dict) or set(view) != set(SOURCES):
        raise FurtherSourcesError("the study names for each source the comb that the chain reads of an occasion")
    for name, chosen in view.items():
        _fields(chosen, ("segment", "why"), f"the view of {name}")
        _count(chosen["segment"], f"the segment of the view of {name}", 0, 15)
        if not _text(chosen["why"]):
            raise FurtherSourcesError(f"the view of {name} says why the chain reads that comb")
    _count(_fields(study["window"], ("occasions",), "the window of the study")["occasions"], "window.occasions", 2, 4096)
    chain = _fields(study["chain"], CHAIN_FIELDS, "the chain of the study")
    if chain["static"] != "window_mean":
        raise FurtherSourcesError("the delay-Doppler chain is fitted with the window mean removed, as I-06.5 restored it")
    grid = _fields(chain["doppler_grid"], ("bins", "step_hz"), "the Doppler grid of the chain")
    _count(grid["bins"], "doppler_grid.bins", 2, 4096)
    _count(chain["delay_bins"], "delay_bins", 1, 3300)
    _fields(chain["budget_of"], ("study", "chain"), "the budget of the chain")
    targets = _fields(study["targets"], ("rule_2", "common"), "the targets of the study")
    common = _fields(targets["common"], ("alerts", "of"), "the common target")
    if _count(common["alerts"], "common.alerts", 1) >= _count(common["of"], "common.of", 1):
        raise FurtherSourcesError("the common target is a count of alerts among more target-absent windows")
    floor = _fields(study["floor"], ("statistic", "group", "value", "of"), "the floor of the study")
    if floor["statistic"] != "area_under_curve" or floor["group"] != "validation" or floor["of"] != CONTROL_SOURCE \
            or type(floor["value"]) is not float or not 0.5 <= floor["value"] < 1:
        raise FurtherSourcesError("the floor of rule 14 is an area under the curve on validation entries, that of the "
                                  f"chain at the control entry {CONTROL_SOURCE}")
    if study["oracle_stage"] != ORACLE_STAGE:
        raise FurtherSourcesError(f"the oracle row counts on {ORACLE_STAGE}")
    control = _fields(study["control"], (CONTROL_SOURCE, SRS_SOURCE), "the entries of F3 that earlier steps built")
    for name, kept in control.items():
        _fields(kept, ("index", "job", "record", "row", "what"), f"the kept row of {name}")
    probe = _fields(study["probe"], ("entries", "min_per_class"), "the quick job of the study")
    if set(probe["entries"]) != set(ws.OPEN_GROUPS):
        raise FurtherSourcesError("the quick job takes entries of the training and of the validation group")
    for group in ws.OPEN_GROUPS:
        _count(probe["entries"][group], f"the entries of {group} in the quick job", 2, 10 ** 6)
    bound = _fields(study["cost"], ("approval_above",), "the cost of the study")["approval_above"]
    _fields(bound, ("hours", "bytes"), "the bound of the cost")
    entries = study["entries"]
    if not isinstance(entries, list) or len({item.get("name") for item in entries if isinstance(item, dict)}) != len(entries):
        raise FurtherSourcesError("the entries beside the default are a list, each under a name of its own")
    for item in entries:
        _fields(item, ("name", "source", "changes", "why"), "an entry beside the default")
        if item["source"] not in SOURCES or not isinstance(item["changes"], dict) or not item["changes"]:
            raise FurtherSourcesError("an entry beside the default names its source and states what it changes")
    if not isinstance(study["readings"], list) or not all(_text(text) for text in study["readings"]):
        raise FurtherSourcesError("the readings of the card are a list of sentences")
    return study


# ---------------------------------------------------------------- what follows from a profile
def planes_of(profile, source, study):
    """The receive planes that a source is observed through, as array elements of the stored channel.

    An uplink source arrives on every receive port of the gNB. A downlink source is observed at
    the position of the UE through one plane: the stored channel of the declared array element,
    by reciprocity, since the cells of the study have one antenna at the UE.
    """
    if profile["sources"][source]["link_direction"] == "uplink":
        return list(range(profile["antennas"]["rx_ports"]))
    plane = study["replay"]["downlink_plane"]
    if plane >= profile["antennas"]["rx_ports"]:
        raise FurtherSourcesError(f"the plane {plane} of a downlink source is no element of the array of {profile['cell']}")
    return [plane]


def view_of(profile, source, study):
    """The comb that the chain reads of one occasion: one segment of the entry, on every symbol that holds it.

    The feature stream of Sprint 3.3 reads a regular comb that is the same on each of its
    symbols. The study names the segment of the profile entry that is such a comb.
    """
    entry = profile["sources"][source]
    index = study["view"][source]["segment"]
    if index >= len(entry["segments"]):
        raise FurtherSourcesError(f"the view of {source} names segment {index}, and its entry holds "
                                  f"{len(entry['segments'])}")
    segment = entry["segments"][index]
    all_elements = sum(len(item["symbols"]) * item["count"] for item in entry["segments"])
    read = len(segment["symbols"]) * segment["count"]
    scs_hz = 1000.0 * profile["carrier"]["scs_khz"]
    return {"segment": index, "signal": segment["signal"], "symbols": list(segment["symbols"]),
            "first_subcarrier": segment["first_subcarrier"], "step": segment["step"], "count": segment["count"],
            "elements": read, "of": all_elements, "span_hz": segment["count"] * segment["step"] * scs_hz,
            "delay_bin_ns": 1e9 / (segment["count"] * segment["step"] * scs_hz),
            "unambiguous_delay_us": 1e6 / (segment["step"] * scs_hz), "why": study["view"][source]["why"]}


def facts_of(profile, source, elements):
    """The band, the pilots, the cadence and the nominal resolution of the default entry of a source at a cell."""
    entry, carrier = profile["sources"][source], profile["carrier"]
    return further.facts(elements, entry["band"]["blocks"], carrier["scs_khz"], carrier["carrier_hz"], entry["period_slots"])


def band_of(profile, source, found):
    entry = profile["sources"][source]
    return {"start_rb": entry["band"]["start_rb"], "blocks": found["blocks"],
            "grid_blocks": profile["carrier"]["grid_size_rb"], "pilots_per_occasion": found["pilots_per_occasion"],
            "symbols": found["symbols"], "occupied_hz": found["occupied_hz"], "subcarrier_step": found["subcarrier_step"]}


def cadence_of(profile, source, found, occasions):
    entry = profile["sources"][source]
    period = found["occasion_period_s"]
    return {"slot": entry["slot"], "period_slots": entry["period_slots"], "occasion_period_s": period,
            "occasions_per_second": found["occasions_per_second"],
            "window": {"occasions": occasions, "span_s": occasions * period,
                       "first_to_last_occasion_ms": 1e3 * (occasions - 1) * period,
                       "read_by": "the delay-Doppler chain of this project, with the window mean removed"}}


def resolution_of(found, occasions):
    """The nominal resolution and the ambiguity of a source in delay and in Doppler."""
    return {"delay_bin_ns": found["delay_bin_ns"], "unambiguous_delay_us": found["unambiguous_delay_us"],
            "doppler_bin_hz": 1.0 / (occasions * found["occasion_period_s"]),
            "unambiguous_doppler_hz": found["unambiguous_doppler_hz"],
            "unambiguous_path_rate_m_s": found["unambiguous_path_rate_m_s"],
            "rule": "the delay bin is the inverse of the band of the entry and the unambiguous delay the inverse of its "
                    "smallest pilot spacing; the Doppler bin is the inverse of the span of a window and the unambiguous "
                    "Doppler half the rate of its occasions"}


def evidence_of(planes, pilots):
    """What each stage of an occasion yields, with its bytes per occasion."""
    values = len(planes) * pilots
    return {
        "o1_grid": {"yields": True, "what": "the received grid on the reference elements of the occasion, as the grid "
                                            "stores it", "shape": [len(planes), pilots], "values": values,
                    "bytes_per_occasion": values * BYTES["complex64"]},
        "o2_pilot_ls": {"yields": True, "what": "the least squares on the reference, H = Y conj(X) / |X|^2",
                        "shape": [len(planes), pilots], "values": values, "bytes_per_occasion": values * BYTES["complex64"]},
        "o3_executed": {"yields": False,
                        "why": "no processor of the pin executes on a received occasion in this step: the source is "
                               "staged and replayed offline. Its executed processor and its estimate are the twin's "
                               "(DT-10)"},
        "decode": {"yields": False, "why": "the staged occasion carries its reference signal and no payload: a decode "
                                           "outcome needs the scheduled channel, which is the twin's (DT-10)"}}


def eligible_of(occasions, windows, target=ws.FALSE_ALARM_TARGET):
    """The eligible counts of a replay with what its validation negatives resolve by rule 2."""
    negatives = windows["validation"]["target_absent"]
    return {"occasions": occasions, "target": target,
            "units": {"window": {"by_group": windows, "validation_negatives": negatives,
                                 "operating_point": ws.operating_point(negatives, target)}}}


# ---------------------------------------------------------------- the row of a source
def blocked_row(source, cell, set_id, profile, reason):
    """The row of a source that the generator of the pin or the default entry of a cell cannot supply (rule 9)."""
    entry = profile["sources"][source]
    if not _text(reason):
        raise FurtherSourcesError("a blocked source carries the reason that a run showed")
    return check_row({"schema": ROW_SCHEMA, "index": INDEX, "source": source, "cell": cell, "set": set_id,
                      "entry": "default", "state": "blocked", "reason": reason,
                      "link_direction": entry["link_direction"], "observed_at": entry["observed_at"],
                      "labels": [] if entry["link_direction"] == "uplink" else [DOWNLINK_LABEL],
                      "mask": None, "band": None, "cadence": None, "resolution": None, "processor": None, "evidence": None,
                      "eligible": None, "view": None, "controls": None, "inputs": None, "label": LABEL})


def check_row(row):
    """Every rule of one row that needs no file. Returns the row."""
    where = f"the row {row.get('source')} at {row.get('cell')}" if isinstance(row, dict) else "a row"
    if isinstance(row, dict) and any(key in row for key in ("latency", "deadline", "detected", "detection", "threshold")):
        raise FurtherSourcesError(f"{where} carries a latency or a detection: a source reports accuracy only, through the "
                                  "row of the chain that is fitted on it (rule 7)")
    _fields(row, ROW_FIELDS, "a row of the source matrix")
    if row["schema"] != ROW_SCHEMA or row["index"] != INDEX or row["label"] != LABEL or row["source"] not in SOURCES \
            or row["cell"] not in CELL_SHORT or row["state"] not in STATES:
        raise FurtherSourcesError(f"{where} is no {ROW_SCHEMA} row of {INDEX} under the label of a build acceptance")
    downlink = row["link_direction"] == "downlink"
    if (row["source"] in further.UPLINK) == downlink or row["observed_at"] != ("ue" if downlink else "gnb") \
            or (DOWNLINK_LABEL in row["labels"]) != downlink:
        raise FurtherSourcesError(f"{where}: a downlink source is observed at the position of the UE and carries the label "
                                  f"{DOWNLINK_LABEL}, and an uplink source is observed at the gNB and does not")
    if row["state"] == "blocked":
        if not _text(row["reason"]) or any(row[key] is not None for key in ("mask", "eligible", "evidence")):
            raise FurtherSourcesError(f"{where} is blocked: it carries the reason that a run showed and nothing of a replay")
        return row
    if row["reason"] is not None:
        raise FurtherSourcesError(f"{where} is staged and holds a reason")
    mask = _fields(row["mask"], ("sha256", "elements", "symbols", "segments", "written_by", "agree"), f"the mask of {where}")
    agree = mask["agree"]
    if not isinstance(agree, dict) or set(agree) != {"pin", "source_module", "cell_profile"} \
            or len(set(agree.values())) != 1 or agree["pin"] != mask["sha256"]:
        raise FurtherSourcesError(f"the mask of {where} is one digest of three: the elements that the generator of the pin "
                                  "filled, the source module and the segments of the cell profile. They differ, and the "
                                  "source is refused before anything is replayed")
    band = row["band"]
    if mask["elements"] != band["pilots_per_occasion"]:
        raise FurtherSourcesError(f"the mask of {where} holds {mask['elements']} elements and its band "
                                  f"{band['pilots_per_occasion']} pilots")
    processor = _fields(row["processor"], ("name", "role", "backend", "written_by", "replay", "planes", "proof"),
                        f"the processor of {where}")
    if processor["backend"] != "host" or not _text(processor["written_by"]) or not _text(processor["replay"]):
        raise FurtherSourcesError(f"{where} names the processor of the pin that wrote its reference, on the host, and how "
                                  "its occasions were replayed")
    if (row["source"] in further.UPLINK) != (processor["proof"] is not None):
        raise FurtherSourcesError(f"{where}: the reference of an uplink source that the pin does not generate is proven "
                                  "by the receiver of the pin on the unity channel, and a generated source needs none")
    if processor["proof"] is not None and processor["proof"].get("passed") is not True:
        raise FurtherSourcesError(f"{where}: the receiver of the pin did not prove the reference on the unity channel")
    if len(processor["planes"]) != (1 if downlink else len(set(processor["planes"]))) or not processor["planes"]:
        raise FurtherSourcesError(f"{where}: a downlink source is observed through one receive plane")
    evidence = row["evidence"]
    if set(evidence) != {"o1_grid", "o2_pilot_ls", "o3_executed", "decode"} or evidence["o3_executed"]["yields"] \
            or evidence["decode"]["yields"] or not evidence["o1_grid"]["yields"] or not evidence["o2_pilot_ls"]["yields"]:
        raise FurtherSourcesError(f"the evidence of {where} names the three receiver stages and the decode outcome: a "
                                  "staged source yields the grid on its elements and the least squares, and no executed "
                                  "estimate and no decode")
    eligible = row["eligible"]
    for group, counted in eligible["occasions"].items():
        if group not in ws.OPEN_GROUPS:
            raise FurtherSourcesError(f"{where} counts occasions of the group {group}: a build reads training and "
                                      "validation entries only (rule 1)")
        if _count(counted["replayed"], "replayed") > _count(counted["of"], "of"):
            raise FurtherSourcesError(f"{where} replayed {counted['replayed']} of {counted['of']} occasions of {group}")
    unit = eligible["units"]["window"]
    if set(unit["by_group"]) != set(ws.OPEN_GROUPS):
        raise FurtherSourcesError(f"the windows of {where} are counted for the training and the validation group")
    again = ws.operating_point(unit["validation_negatives"], eligible["target"])
    if unit["operating_point"] != again or unit["by_group"]["validation"]["target_absent"] != unit["validation_negatives"]:
        raise FurtherSourcesError(f"the operating point of the windows of {where} is not what rule 2 gives for "
                                  f"{unit['validation_negatives']} validation negatives")
    view = row["view"]
    if view["elements"] > mask["elements"] or view["count"] < 1:
        raise FurtherSourcesError(f"the view of {where} reads more elements than its mask holds")
    return row


def whole(row):
    """Why a row is not that of a whole replay, or None: every occasion of both open groups, every window complete."""
    if row["state"] == "blocked":
        return f"the source is blocked: {row['reason']}"
    for group, counted in row["eligible"]["occasions"].items():
        if counted["replayed"] != counted["of"]:
            return f"{counted['replayed']} of {counted['of']} occasions of {group} were replayed"
    for group, counted in row["eligible"]["units"]["window"]["by_group"].items():
        if counted["incomplete"]:
            return f"{counted['incomplete']} window(s) of {group} are incomplete"
    return None


def check_matrix(matrix):
    """A source matrix of this step: one row for each source at each cell, each through check_row."""
    _fields(matrix, ("schema", "index", "selector", "study", "job", "protocol", "rows", "label"), "a source matrix")
    if matrix["schema"] != MATRIX_SCHEMA or matrix["index"] != INDEX or matrix["label"] != LABEL:
        raise FurtherSourcesError(f"the record is no {MATRIX_SCHEMA} of {INDEX} under the label of a build acceptance")
    seen = []
    for row in matrix["rows"]:
        check_row(row)
        seen.append((row["source"], row["cell"]))
    wanted = [(source, cell) for source in SOURCES for cell in CELL_SHORT]
    if sorted(seen) != sorted(wanted):
        raise FurtherSourcesError("the matrix holds one row for each of the six sources at each cell: all six are "
                                  "required, and a source that cannot be supplied is a blocked row with its reason")
    return matrix


# ---------------------------------------------------------------- the row of the chain on a source
def row_id(cell, source, oracle=False):
    """The identifier of a chain row: that of the planned cell it realizes, or of the oracle beside it."""
    return f"x-{CELL_SHORT[cell]}-{source}-oracle" if oracle else f"f3-{CELL_SHORT[cell]}-{source}"


def floor_of(area, floor):
    """What rule 14 says of an area under the curve at a source: the floor is that of the control entry."""
    return {"statistic": floor["statistic"], "group": floor["group"], "floor": floor["value"], "of": floor["of"],
            "value": area, "holds": area is not None and area >= floor["value"]}


def check_tally(found, where):
    try:
        for label, keys in (("target_present", ("detected", "missed")), ("target_absent", ("alerts", "quiet"))):
            tally = found[label]
            if any(type(tally[key]) is not int or tally[key] < 0 for key in ("of", "eligible", "skipped") + keys) \
                    or tally["eligible"] + tally["skipped"] != tally["of"] or tally[keys[0]] + tally[keys[1]] != tally["eligible"]:
                raise FurtherSourcesError(f"{where}: the counts of {label} do not add up to their denominators")
    except (KeyError, TypeError) as error:
        raise FurtherSourcesError(f"{where} holds no complete tally: {error!r}") from None
    return found


def check_chain_row(row):
    """One row of the delay-Doppler chain on a source, or the oracle row beside it. Returns the row."""
    _fields(row, CHAIN_ROW_FIELDS, "a row of the chain on a source")
    where = f"the row {row.get('id')!r}"
    if row["schema"] != CHAIN_ROW_SCHEMA or row["index"] != INDEX or row["family"] != FAMILY or row["chain"] != CHAIN \
            or row["role"] not in (FAMILY, "oracle") or row["cell"] not in CELL_SHORT or row["source"] not in SOURCES \
            or row["graded"] is not False or row["label"] != LABEL or row["state"] not in ("decided", "blocked"):
        raise FurtherSourcesError(f"{where} is no {CHAIN_ROW_SCHEMA} row of {FAMILY} that grades nothing")
    if row["group"] != "validation":
        raise FurtherSourcesError(f"{where} reads the group {row['group']!r}: a build acceptance thresholds and counts on "
                                  "validation entries, and held_out is read under the frozen protocol alone (rule 1)")
    oracle = row["role"] == "oracle"
    if row["id"] != row_id(row["cell"], row["source"], oracle) or row["stage"] != (ORACLE_STAGE if oracle else READ_STAGE):
        raise FurtherSourcesError(f"{where}: a row of the chain reads {READ_STAGE} and the oracle {ORACLE_STAGE}, each "
                                  "under the identifier of its source at its cell")
    downlink = row["link_direction"] == "downlink"
    if (DOWNLINK_LABEL in row["labels"]) != downlink or (row["source"] in further.UPLINK) == downlink:
        raise FurtherSourcesError(f"{where}: a row of a downlink source carries the label {DOWNLINK_LABEL}")
    if row["state"] == "blocked":
        if not _text(row["reason"]) or row["detection"] is not None:
            raise FurtherSourcesError(f"{where} is blocked: it states the reason that a run showed and no detection")
        return row
    if row["reason"] is not None:
        raise FurtherSourcesError(f"{where} is decided and holds a reason")
    window = row["window"]
    if not isinstance(window, dict) or type(window.get("occasions")) is not int \
            or type(window.get("acquisition_ms")) not in (int, float) or not window["acquisition_ms"] > 0:
        raise FurtherSourcesError(f"{where} does not state the acquisition time of its window: its occasions and the time "
                                  "from its first sample to the end of its last, which the cadence of the source sets")
    check_tally(row["detection"], where)
    if oracle:
        if row["operating_point"] is not None or row["common"] is not None or row["floor"] is not None:
            raise FurtherSourcesError(f"{where} is an oracle row: it counts the windows with moving power on the stored "
                                      "channel, and it has no fit, no threshold and no floor")
        return row
    point = row["operating_point"]
    if not isinstance(point, dict) or point.get("group") != "validation" or type(point.get("negatives")) is not int \
            or type(point.get("allowed")) is not int or not isinstance(point.get("common"), dict):
        raise FurtherSourcesError(f"{where} states no operating point on the validation negatives of its arm, with the "
                                  "common target beside it")
    common = point["common"]
    if common.get("allowed") != (common["alerts"] * point["negatives"]) // common["of"]:
        raise FurtherSourcesError(f"{where}: the alerts that the common target allows are counted in exact arithmetic")
    if row["detection"]["target_absent"]["alerts"] > point["allowed"]:
        raise FurtherSourcesError(f"{where} holds {row['detection']['target_absent']['alerts']} alerts where its "
                                  f"operating point allows {point['allowed']}")
    check_tally(row["common"]["detection"], where)
    if row["common"]["detection"]["target_absent"]["alerts"] > common["allowed"]:
        raise FurtherSourcesError(f"{where} holds more alerts at the common target than it allows")
    floor = row["floor"]
    if not isinstance(floor, dict) or floor.get("of") != CONTROL_SOURCE or floor["value"] != row["area_under_curve"] \
            or row["under_floor"] != (not floor["holds"]):
        raise FurtherSourcesError(f"{where} states its area under the curve against the floor of the chain at "
                                  f"{CONTROL_SOURCE}: a source under it is reported as that and is no blocked row")
    counted = row["by_condition"]
    if not isinstance(counted, dict) or set(counted) != {"all", "snr_db", "clutter"}:
        raise FurtherSourcesError(f"{where} states its counts by noise level and by clutter state")
    return row


def check_chains(record):
    """source_chains.json: the rows of the chain on every source at every cell, each through check_chain_row."""
    _fields(record, ("schema", "index", "family", "study", "job", "protocol", "rows", "floors", "label", "graded"),
            "the record of the chain rows")
    if record["schema"] != CHAINS_SCHEMA or record["index"] != INDEX or record["graded"] is not False:
        raise FurtherSourcesError(f"the record is no {CHAINS_SCHEMA} of {INDEX} that grades nothing")
    seen = set()
    for row in record["rows"]:
        check_chain_row(row)
        if row["id"] in seen:
            raise FurtherSourcesError(f"the row {row['id']} is written twice")
        seen.add(row["id"])
    wanted = {row_id(cell, source, oracle) for cell in CELL_SHORT for source in SOURCES for oracle in (False, True)}
    if seen != wanted:
        raise FurtherSourcesError("the record holds a row of the chain and an oracle row for each source at each cell")
    return record


def planned_cells(cells):
    """The planned cells of the cell list that this step builds: {id: cell}, the six sources at both cells."""
    return {cell["id"]: cell for cell in cells
            if cell.get("family") == FAMILY and INDEX in cell.get("built_in", [])
            and cell["run"]["axes"].get("source") in SOURCES}


# ---------------------------------------------------------------- the entries of F3 side by side
def entry_of_chain_row(row):
    """What the table states of one row of this step."""
    if row["state"] == "blocked":
        return {"source": row["source"], "state": "blocked", "reason": row["reason"], "built_in": INDEX}
    common = row["common"]["detection"]
    return {"source": row["source"], "state": "decided", "built_in": INDEX, "set": row["set"],
            "labels": list(row["labels"]), "window": row["window"], "band_hz": row["band"]["occupied_hz"],
            "at_the_common_target": {"detected": common["target_present"]["detected"],
                                     "target_present": common["target_present"]["of"],
                                     "alerts": common["target_absent"]["alerts"],
                                     "target_absent": common["target_absent"]["of"],
                                     "allowed": row["operating_point"]["common"]["allowed"]},
            "area_under_curve": row["area_under_curve"], "under_floor": row["under_floor"]}


def kept_entry(source, row, index):
    """What the table states of a row that an earlier step wrote: the control entry of I-06.5 or the entry srs of I-08.

    The two records differ in their shape, and both state the decisions at the common target of
    5 alerts of 144. Returns the entry, or raises with what the row does not hold.
    """
    try:
        if source == CONTROL_SOURCE:
            seed = row["seeds"][0]
            found, point = seed["common"]["detection"], row["operating_point"]["common"]
            area = seed["detection"].get("area_under_curve")
            window = {"occasions": row["acquisition"]["periods"], "acquisition_ms": row["acquisition"]["window_ms"]}
        else:
            found, point = row["operating_point"]["common"]["detection"], row["operating_point"]["common"]
            area = row["made_of"].get("area_under_curve")
            window = {"occasions": row["acquisition"]["occasions"], "acquisition_ms": row["acquisition"]["window_ms"]}
        return {"source": source, "state": "decided", "built_in": index, "set": row.get("set"), "labels": [],
                "window": window, "band_hz": None,
                "at_the_common_target": {"detected": found["target_present"]["detected"],
                                         "target_present": found["target_present"]["of"],
                                         "alerts": found["target_absent"]["alerts"],
                                         "target_absent": found["target_absent"]["of"], "allowed": point["allowed"]},
                "area_under_curve": area, "under_floor": None if area is None else False}
    except (KeyError, TypeError, IndexError) as error:
        raise FurtherSourcesError(f"the kept row of {source} does not hold its decisions at the common target: "
                                  f"{error!r}") from None


def family_table(cell, entries, common, not_read):
    """The entries of F3 at one cell, side by side. Nothing is ranked and no two cells are pooled.

    entries is {source: entry}; not_read {source: reason} names an entry of an earlier step whose
    job is not on this host. The sets of the entries differ, so no two entries share an episode:
    the table is no pair of rule 4, and a difference between two entries is stated with the
    denominators of both.
    """
    if cell not in CELL_SHORT:
        raise FurtherSourcesError(f"the cell {cell!r} is no registered cell")
    missing = [source for source in ENTRIES if source not in entries and source not in not_read]
    if missing:
        raise FurtherSourcesError(f"the table of {cell} holds no entry {missing[0]} and no reason why it was not read")
    return {"schema": FAMILY_SCHEMA, "index": INDEX, "family": FAMILY, "cell": cell, "common_target": dict(common),
            "control": CONTROL_SOURCE,
            "entries": [entries[source] if source in entries else
                        {"source": source, "state": "not_read", "reason": not_read[source]} for source in ENTRIES],
            "rule": "each entry is thresholded on its own validation negatives and stated at the common target; the sets "
                    "of two entries differ, so the table pairs nothing, ranks nothing and pools no two cells",
            "label": LABEL, "graded": False}


def finest_target(row):
    """The target that the windows of a source row resolve, as a sentence for a line of a grade."""
    point = row["eligible"]["units"]["window"]["operating_point"]
    if point["resolved_target"] is None:
        return f"{point['negatives']} validation negatives resolve no target"
    if point["meets"]:
        return f"{point['negatives']} validation negatives resolve {point['target']:g}"
    return (f"{point['negatives']} validation negatives resolve {point['resolved_target']:.4g}, not {point['target']:g}: "
            "reported at that target and not ranked beside an arm at another (rule 2)")


def close_enough(value, wanted, places):
    """A stated figure against a computed one, to the places it is stated with."""
    return math.isfinite(value) and round(value, places) == round(wanted, places)
