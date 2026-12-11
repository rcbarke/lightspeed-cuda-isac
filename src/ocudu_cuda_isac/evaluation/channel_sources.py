"""The rows of the source matrix and their checker (implementation index I-07, selector channel_sources).

A lean pass of Sprint 6.9. A sensing source is a reference signal that a receiver observes, and
the source matrix states for each source at each cell what a sensing chain can be given of it:

  source-row/v1      one source at one cell: the digest of its mask, its band with the nominal
                     resolution, its cadence with the ambiguities, the processor that executed
                     it with the backend, the evidence each stage yields, and the eligible
                     counts of a replay with the target they resolve by rule 2 of the study
  source-matrix/v1   the rows of one step, with the study and the job they were formed by
  ws-sources/v1      the declared study of the step: the sets, the backends, the tolerances, the
                     window and the interval, the quick job, and the entries that are registered
                     beside the default entry of a cell

I-07 writes the row srs. I-09 adds the six further sources under the same schemas.

A row grades nothing. It carries no detection count and no latency: a source reports accuracy
only, through the chain that a later step fits on it (rule 7 of the study). What a row does state
is checked here: a mask that three implementations agree on, a backend that is named, an executed
stage that is what the estimator of the pin returns and no more, and counts with their
denominators.

Standard library only.
"""

import copy
import hashlib
import json
import math

from ..sensing.sources import srs
from . import workshop as ws

INDEX, SELECTOR, TICKETS = "I-07", "channel_sources", ("S6.9",)
STUDY_SCHEMA = "ws-sources/v1"
ROW_SCHEMA = "source-row/v1"
MATRIX_SCHEMA = "source-matrix/v1"
SOURCE = srs.NAME
CELL_SHORT = {"demo_20mhz": "20", "ota_100mhz": "100"}
BACKENDS = ("cuda", "host")
ACCELERATION_MODES = {"cuda": "enabled", "host": "disabled"}
# The stages of an occasion, by the names of the axis stage.
STAGES = ("o1_grid", "o2_pilot_ls", "o3_executed")
# The cap of the pin's SRS estimator on the ratio of a coefficient to the noise deviation, 40 dB
# (lib/phy/upper/signal_processors/srs/srs_estimator_generic_impl.cpp and lib/phy/cuda/src/srs_estimator.cu).
NOISE_FLOOR_RATIO = 0.01
O3_FIELDS = ("coefficients", "epre_db", "rsrp_db", "noise_variance", "time_alignment_s", "resolution_s", "min_s", "max_s")
STUDY_FIELDS = ("schema", "index", "selector", "tickets", "status", "source", "cells", "replay", "tolerance", "window",
                "interval", "probe", "entries", "readings", "note")
REPLAY_FIELDS = ("data_root", "records", "adapter_build", "entries_per_run", "backends", "executing_backend", "timeout_s")
TOLERANCE_FIELDS = ("sequence", "wideband")
ROW_FIELDS = ("schema", "index", "source", "cell", "set", "entry", "link_direction", "observed_at", "mask", "band",
              "cadence", "processor", "evidence", "eligible", "entries", "controls", "inputs", "label")
BYTES = {"complex_bf16": 4, "complex64": 8}
LABEL = "staged, build acceptance on training and validation entries: nothing is graded"


class SourceMatrixError(ValueError):
    """A study, a row or a matrix of sources violates the documented interface. The message says why."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _fields(value, fields, name, optional=()):
    if not isinstance(value, dict) or set(value) - set(fields) - set(optional) or set(fields) - set(value):
        raise SourceMatrixError(f"{name} requires exactly {', '.join(fields)}")
    return value


def _count(value, name, low=0, high=10 ** 9):
    if type(value) is not int or not low <= value <= high:
        raise SourceMatrixError(f"{name} must be an integer from {low} to {high}")
    return value


# ---------------------------------------------------------------- the study
def check_study(study):
    """The declared study of the step. Returns it. It is an input of the plan hash of a job."""
    _fields(study, STUDY_FIELDS, "a study of sources")
    if study["schema"] != STUDY_SCHEMA or study["index"] != INDEX or study["selector"] != SELECTOR \
            or list(study["tickets"]) != list(TICKETS) or study["source"] != SOURCE or study["status"] != "declared":
        raise SourceMatrixError(f"the study is no declared {STUDY_SCHEMA} record of {INDEX}, selector {SELECTOR}, source "
                                f"{SOURCE}")
    cells = study["cells"]
    if not isinstance(cells, dict) or list(cells) != list(CELL_SHORT):
        raise SourceMatrixError("the study names both cells, demo_20mhz and ota_100mhz, in that order: a source is staged "
                                "at both and the two are never pooled")
    for name, chosen in cells.items():
        _fields(chosen, ("set", "config"), f"the cell {name} of the study")
    replay = _fields(study["replay"], REPLAY_FIELDS, "the replay of the study")
    _count(replay["entries_per_run"], "entries_per_run", 1, 1000)
    _count(replay["timeout_s"], "timeout_s", 60, 86400)
    backends = replay["backends"]
    if not isinstance(backends, list) or not backends or len(set(backends)) != len(backends) \
            or any(name not in BACKENDS for name in backends) or replay["executing_backend"] not in backends:
        raise SourceMatrixError("the replay names its backends, cuda and host, each once, and the one of them that is the "
                                "executing processor of the row")
    tolerance = _fields(study["tolerance"], TOLERANCE_FIELDS, "the tolerances of the study")
    for key in TOLERANCE_FIELDS:
        if type(tolerance[key]) is not float or not 0 < tolerance[key] < 1:
            raise SourceMatrixError(f"the tolerance {key} is a number between 0 and 1")
    _count(_fields(study["window"], ("occasions",), "the window of the study")["occasions"], "window.occasions", 1, 4096)
    _count(_fields(study["interval"], ("occasions",), "the interval of the study")["occasions"], "interval.occasions", 1, 4096)
    probe = _fields(study["probe"], ("entries", "entries_per_run"), "the quick job of the study")
    if set(probe["entries"]) != set(ws.OPEN_GROUPS):
        raise SourceMatrixError("the quick job takes entries of the training and of the validation group")
    sizes = probe["entries_per_run"]
    if not isinstance(sizes, list) or len(set(sizes)) < 2 or any(type(size) is not int or size < 1 for size in sizes):
        raise SourceMatrixError("the quick job declares runs of two sizes, so that what a run costs once is separated from "
                                "what an occasion costs (rule 23 of the testing page)")
    for group in ws.OPEN_GROUPS:
        if _count(probe["entries"][group], f"the entries of {group} in the quick job", 1, 10 ** 6) < sum(sizes):
            raise SourceMatrixError(f"the quick job takes at least {sum(sizes)} entries of {group}: one run of each size")
    entries = study["entries"]
    if not isinstance(entries, list) or len({item.get("name") for item in entries if isinstance(item, dict)}) != len(entries):
        raise SourceMatrixError("the entries beside the default are a list, each under a name of its own")
    for item in entries:
        _fields(item, ("name", "changes", "why"), "an entry beside the default")
        if item["name"] == "default" or not isinstance(item["changes"], dict) or not item["changes"]:
            raise SourceMatrixError("an entry beside the default has a name of its own and states what it changes")
        if set(item["changes"]) - {"configuration", "band", "segments"}:
            raise SourceMatrixError("an entry changes fields of the configuration, the band or the segments of the default")
    if not isinstance(study["readings"], list) or not all(isinstance(text, str) and text for text in study["readings"]):
        raise SourceMatrixError("the readings of the card are a list of sentences")
    return study


# ---------------------------------------------------------------- entries
def entry_of(default, changes):
    """An entry beside the default of a cell: the default with some fields replaced.

    changes holds configuration, a dict of fields of the resource; band, a dict of fields of the
    band; and segments, either "repeat_on_previous_symbol", a second occasion of the comb on the
    symbol before the first, or a list of {field: value} merged into the segments in order.
    """
    entry = copy.deepcopy(default)
    entry["configuration"].update(changes.get("configuration", {}))
    entry["band"].update(changes.get("band", {}))
    segments = changes.get("segments")
    if segments == "repeat_on_previous_symbol":
        second = copy.deepcopy(entry["segments"][0])
        second["symbols"] = [symbol - 1 for symbol in second["symbols"]]
        entry["segments"] = [second] + entry["segments"]
    elif isinstance(segments, list):
        for segment, replaced in zip(entry["segments"], segments):
            segment.update(replaced)
    elif segments is not None:
        raise SourceMatrixError("the segments of an entry are repeat_on_previous_symbol or a list of replaced fields")
    return entry


def registered(default, grid_size_rb, tdd_period_slots, declared):
    """The entries of a cell beside its default: each accepted as an entry, with what refuses it further on.

    An entry is accepted where the tables hold it. Whether the estimator of the pin executes it,
    and whether the unmodified baseline can read it, are two statements of their own, each with
    its reason. Nothing of an entry beside the default is replayed by this step.
    """
    made = []
    for item in declared:
        entry = entry_of(default, item["changes"])
        try:
            found = srs.check_entry(entry, grid_size_rb, tdd_period_slots)
        except srs.SourceError as error:
            raise SourceMatrixError(f"the entry {item['name']} is refused as an entry: {error}") from None
        try:
            information = srs.information(entry["configuration"])
            executed, why = True, None
        except srs.NotExecuted as error:
            information, executed, why = None, False, str(error)
        made.append({"name": item["name"], "accepted": True, "why": item["why"], "changes": item["changes"],
                     "occasions_per_period": found["occasions_per_period"],
                     "executed_by_the_pin": executed, "not_executed_because": why,
                     "sounding_blocks": None if information is None else information["sounding_blocks"],
                     "first_subcarrier": None if information is None else information["mapping_initial_subcarrier"],
                     "baseline_input": found["baseline_refusal"] is None, "baseline_refusal": found["baseline_refusal"],
                     "replayed": False, "replayed_by": "the twin (DT-10)"})
    return made


# ---------------------------------------------------------------- what follows from a profile
def band_of(profile, entry):
    """The band of an entry at a cell, with its nominal resolution in delay."""
    carrier = profile["carrier"]
    found = srs.facts(entry["configuration"], carrier["scs_khz"], carrier["carrier_hz"], entry["period_slots"])
    return {"sounding_blocks": found["sounding_blocks"], "grid_blocks": carrier["grid_size_rb"],
            "pilots_per_occasion": found["pilots"], "zadoff_chu_length": found["zadoff_chu_length"],
            "comb_size": entry["configuration"]["comb_size"], "occupied_hz": found["occupied_hz"],
            "delay_bin_ns": found["delay_bin_ns"], "unambiguous_delay_us": found["unambiguous_delay_us"]}


def cadence_of(profile, entry, window, interval):
    """The cadence of an entry at a cell, with its ambiguity in Doppler and the two spans a chain reads."""
    carrier = profile["carrier"]
    found = srs.facts(entry["configuration"], carrier["scs_khz"], carrier["carrier_hz"], entry["period_slots"])
    period = found["occasion_period_s"]
    return {"period_slots": entry["period_slots"], "occasion_period_s": period,
            "occasions_per_second": found["occasions_per_second"], "unambiguous_doppler_hz": found["unambiguous_doppler_hz"],
            "unambiguous_path_rate_m_s": found["unambiguous_path_rate_m_s"],
            "doppler_of_a_path_that_shortens_by_1_m_s_hz": srs.doppler_hz(-1.0, carrier["carrier_hz"]),
            "window": dict(srs.interval(window, period), acquisition_ms=1e3 * (window - 1) * period,
                           read_by="the delay-Doppler chain of this project, which I-08 fits"),
            "interval": dict(srs.interval(interval, period), acquisition_ms=1e3 * (interval - 1) * period,
                             read_by="the released SRS chain of I-08, one interval per episode")}


def evidence_of(profile, entry):
    """What each stage of an occasion yields, with its bytes per occasion from the configuration."""
    rx = profile["antennas"]["rx_ports"]
    subcarriers = 12 * profile["carrier"]["grid_size_rb"]
    info = srs.information(entry["configuration"])
    symbols, pilots = entry["configuration"]["nof_symbols"], info["sequence_length"]
    grid = rx * symbols * subcarriers
    comb = rx * symbols * pilots
    return {
        "o1_grid": {"yields": True, "what": "the stored grid of the SRS symbol on every receive port, over the carrier",
                    "shape": [rx, symbols, subcarriers], "values": grid,
                    "bytes_per_occasion_stored": grid * BYTES["complex_bf16"],
                    "bytes_per_occasion_archived": grid * BYTES["complex64"]},
        "o2_pilot_ls": {"yields": True, "what": "the least squares on the comb, H = Y conj(X) / |X|^2",
                        "shape": [rx, symbols, pilots], "values": comb,
                        "bytes_per_occasion": comb * BYTES["complex64"]},
        "o3_executed": {"yields": True, "kind": "wideband", "per_subcarrier": False, "fields": list(O3_FIELDS),
                        "what": "the result of the pin's SRS estimator: one wideband coefficient for each receive port, "
                                "over the noise deviation, with an EPRE, an RSRP, a noise variance and a time alignment",
                        "values": rx,
                        "not_yielded": "an estimate per subcarrier: the least squares on the comb is formed inside the "
                                       "estimator and does not leave it, on the host path and on the CUDA path alike. A "
                                       "delay profile is read from o1_grid or o2_pilot_ls",
                        "normalization": "each coefficient is divided by the larger of the noise deviation and one "
                                         "hundredth of the root of the summed coefficient power, a cap of 40 dB; the "
                                         "RSRP and the noise variance of the same result give that deviation back"},
        "decode": {"yields": False, "why": "an SRS carries no payload: the source has no decode outcome"},
        "grid_over_comb": grid * BYTES["complex_bf16"] / (comb * BYTES["complex64"])}


# ---------------------------------------------------------------- eligible counts
def eligible_of(occasions, windows, intervals, target=ws.FALSE_ALARM_TARGET):
    """The eligible counts of a replay with what its validation negatives resolve by rule 2.

    occasions is {group: {"replayed", "of"}}; windows and intervals are {group: {"complete",
    "target_absent", "target_present", "incomplete"}}. A unit with fewer validation negatives
    than the rule needs is reported at the target it resolves and is not ranked beside an arm at
    the target of the rule.
    """
    made = {"occasions": occasions, "target": target, "units": {}}
    for name, counted in (("window", windows), ("interval", intervals)):
        negatives = counted["validation"]["target_absent"]
        made["units"][name] = {"by_group": counted, "validation_negatives": negatives,
                               "operating_point": ws.operating_point(negatives, target)}
    return made


# ---------------------------------------------------------------- the row
def check_row(row):
    """Every rule of one row that needs no file. Returns the row."""
    where = f"the row {row.get('source')} at {row.get('cell')}" if isinstance(row, dict) else "a row"
    if isinstance(row, dict) and any(key in row for key in ("latency", "deadline", "detected", "threshold")):
        raise SourceMatrixError(f"{where} carries a latency or a detection: a source reports accuracy only, through the "
                                "chain of a later step")
    _fields(row, ROW_FIELDS, "a row of the source matrix")
    if row["schema"] != ROW_SCHEMA or row["label"] != LABEL:
        raise SourceMatrixError(f"{where} is no {ROW_SCHEMA} row under the label of a build acceptance")
    if row["cell"] not in CELL_SHORT:
        raise SourceMatrixError(f"{where} names no registered cell")
    mask = _fields(row["mask"], ("sha256", "elements", "symbols", "first_subcarrier", "step", "written_by", "agree"),
                   f"the mask of {where}")
    agree = mask["agree"]
    if not isinstance(agree, dict) or set(agree) != {"pin", "source_module", "cell_profile"} \
            or len(set(agree.values())) != 1 or agree["pin"] != mask["sha256"]:
        raise SourceMatrixError(f"the mask of {where} is one digest of three: the mapping of the pin, the source module "
                                "and the segments of the cell profile. They differ, and the source is refused")
    band = row["band"]
    if mask["elements"] != band["pilots_per_occasion"] * len(mask["symbols"]):
        raise SourceMatrixError(f"the mask of {where} holds {mask['elements']} elements and its band "
                                f"{band['pilots_per_occasion']} pilots on each of {len(mask['symbols'])} symbol(s)")
    processor = _fields(row["processor"], ("name", "backend", "acceleration_mode", "how_named", "estimated", "dropped",
                                           "occasions", "beside", "tool"), f"the processor of {where}")
    if processor["backend"] not in BACKENDS or processor["acceleration_mode"] != ACCELERATION_MODES[processor["backend"]]:
        raise SourceMatrixError(f"{where} does not name its executing backend: a row of an executed stage names the "
                                "backend that produced it")
    if _count(processor["estimated"], "estimated") + _count(processor["dropped"], "dropped") != \
            _count(processor["occasions"], "occasions"):
        raise SourceMatrixError(f"the processor of {where} estimated {processor['estimated']} and dropped "
                                f"{processor['dropped']} of {processor['occasions']} occasions: they do not add up")
    evidence = row["evidence"]
    if set(evidence) != set(STAGES) | {"decode", "grid_over_comb"}:
        raise SourceMatrixError(f"the evidence of {where} names the three receiver stages and the decode outcome")
    executed = evidence["o3_executed"]
    if executed.get("kind") != "wideband" or executed.get("per_subcarrier") is not False \
            or list(executed.get("fields", [])) != list(O3_FIELDS):
        raise SourceMatrixError(f"the executed stage of {where} is the wideband result of the pin's estimator and holds no "
                                "estimate per subcarrier: no delay profile is read from it")
    eligible = row["eligible"]
    for group, counted in eligible["occasions"].items():
        if group not in ws.OPEN_GROUPS:
            raise SourceMatrixError(f"{where} counts occasions of the group {group}: a build reads training and validation "
                                    "entries only (rule 1)")
        if _count(counted["replayed"], "replayed") > _count(counted["of"], "of"):
            raise SourceMatrixError(f"{where} replayed {counted['replayed']} of {counted['of']} occasions of {group}")
    for name, unit in eligible["units"].items():
        if set(unit["by_group"]) != set(ws.OPEN_GROUPS):
            raise SourceMatrixError(f"the {name}s of {where} are counted for the training and the validation group")
        again = ws.operating_point(unit["validation_negatives"], eligible["target"])
        if unit["operating_point"] != again or unit["by_group"]["validation"]["target_absent"] != unit["validation_negatives"]:
            raise SourceMatrixError(f"the operating point of the {name}s of {where} is not what rule 2 gives for "
                                    f"{unit['validation_negatives']} validation negatives")
    for item in row["entries"]:
        if item["accepted"] is not True or (item["baseline_input"] and item["baseline_refusal"]) \
                or (not item["baseline_input"] and not item["baseline_refusal"]) \
                or (not item["executed_by_the_pin"] and not item["not_executed_because"]):
            raise SourceMatrixError(f"the entry {item['name']} of {where} is accepted as an entry, and each refusal of it "
                                    "further on carries its reason")
    return row


def check_matrix(matrix):
    """A source matrix: its rows, one for each source at each cell it names, each through check_row."""
    _fields(matrix, ("schema", "index", "selector", "study", "job", "protocol", "rows", "label"), "a source matrix")
    if matrix["schema"] != MATRIX_SCHEMA or matrix["label"] != LABEL:
        raise SourceMatrixError(f"the record is no {MATRIX_SCHEMA} under the label of a build acceptance")
    seen = set()
    for row in matrix["rows"]:
        check_row(row)
        key = (row["source"], row["cell"])
        if key in seen:
            raise SourceMatrixError(f"the source {key[0]} has two rows at {key[1]}")
        seen.add(key)
    return matrix


def whole(row):
    """Why a row is not that of a whole replay, or None: every occasion of both open groups, every one estimated."""
    for group, counted in row["eligible"]["occasions"].items():
        if counted["replayed"] != counted["of"]:
            return f"{counted['replayed']} of {counted['of']} occasions of {group} were replayed and estimated"
    processor = row["processor"]
    if processor["dropped"] or processor["estimated"] != processor["occasions"]:
        return f"the {processor['backend']} estimator dropped {processor['dropped']} of {processor['occasions']} estimates"
    for name, unit in row["eligible"]["units"].items():
        for group, counted in unit["by_group"].items():
            if counted["incomplete"]:
                return f"{counted['incomplete']} {name}(s) of {group} are incomplete"
    return None


def finest_target(row, unit):
    """The target that a unit of a row resolves, as a sentence for a line of a grade."""
    point = row["eligible"]["units"][unit]["operating_point"]
    if point["resolved_target"] is None:
        return f"{point['negatives']} validation negatives resolve no target"
    if point["meets"]:
        return f"{point['negatives']} validation negatives resolve {point['target']:g}"
    return (f"{point['negatives']} validation negatives resolve {point['resolved_target']:.4g}, not {point['target']:g}: "
            "reported at that target and not ranked beside an arm at another (rule 2)")


def close_enough(value, wanted, places):
    """A stated figure against a computed one, to the places it is stated with."""
    return math.isfinite(value) and round(value, places) == round(wanted, places)
