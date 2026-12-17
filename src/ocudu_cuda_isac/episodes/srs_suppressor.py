"""The set of the released suppressor as its job reads it: the probe, the members, the floor and the truth (I-19).

Implementation index I-19, selector srs_suppressor, a step of the review addendum of the
workshop paper (docs/dev/DEVELOPMENT_PEER_REVIEW.md). The released chain runs in isac-sdk. What
this module does in isac is what stands around it, in NumPy, on the set and on nothing of the
SDK:

  check_set         the set of the study is the SRS set of the cell of the addendum, traced on
                    the slot of its occasion, with entries of the occasions that the cadence of
                    the study needs
  probe_of          the probe of the quick check: a few periods on a few trajectories, with the
                    validation entries that two sizes of a run of the SDK need
  members_of        the members of an export of I-08 with the link of each: member n is the UE
                    with the first IMSI plus n
  oracle            the floor of the family: the stored channel g H on the comb, on the decided
                    intervals of every member, with the window mean removed, through the
                    arithmetic of the feature stream that Sprint 3.3 accepted. Nothing is
                    fitted: an interval with moving power holds a mover
  truth_of          where the truth lies: the rate at which the path length of the target
                    changes in every decided interval, from its trajectory, in Doppler cells of
                    the interval, and how many lie inside the first cell, where a rank-1 SVD
                    takes a mover out with the room

The oracle of I-08 pushes view records through the stream of a specification. The checker of a
specification holds a period to those of the cells of protocol W, so the oracle here calls the
three functions of that stream on the cube of an interval: the same arithmetic and no second
implementation of it.

The group that a function of this module reads is an argument, and it is checked by the module
of the checker: validation in this step, and held_out behind the frozen record of the addendum.
"""

import json
import math
from pathlib import Path

import numpy as np

from ..evaluation import srs_suppressor as sp
from ..sensing import features
from . import episode as episodes
from . import research_set as research
from . import stage_views as views

MOVING, QUIET = "moving", "quiet"
ANSWER_SCHEMA = "suppressor-oracle-answer/v1"


class SetError(ValueError):
    """The set does not hold what the step reads of it. The message says what."""


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise SetError(f"cannot read {path}: {error}") from None


def check_set(whole, study, profile):
    """Hold the configuration of a set to the study and to the profile of its cell. Returns the set."""
    chosen, entry = study["set"], profile["sources"]["srs"]
    if whole.set_id != chosen["id"] or whole.cell != study["cell"]["name"] or whole.kind != "srs" \
            or whole.config["sources"] != ["srs"]:
        raise SetError(f"{chosen['config']} is not the SRS set {chosen['id']} of the cell {study['cell']['name']}")
    if whole.slots != [entry["slot"]]:
        raise SetError(f"the set {whole.set_id} is traced on the slots {whole.slots}, and the SRS occasion of "
                       f"{whole.cell} lies in slot {entry['slot']}")
    return whole


def probe_of(whole, study, trajectories):
    """The probe of a set for the quick check: a few trajectories, the periods and the validation entries of the study.

    The probe of I-03 holds one entry for each trajectory. Two sizes of a run of the SDK need
    more members than that, so a validation trajectory of this probe holds as many entries as
    the study declares, at the stride of the set.
    """
    declared = study["probe"]
    try:
        probe = whole.subset(list(trajectories), declared["periods"])
    except research.ResearchError as error:
        raise SetError(f"the probe of {whole.set_id} is refused: {error}") from None
    probe.config["episodes"]["validation"] = {"per_trajectory": declared["validation_per_trajectory"],
                                              "stride_s": whole.config["episodes"]["validation"]["stride_s"]}
    probe.config_sha256 = research.sha256_of(probe.config)
    return probe


def members_of(export, study):
    """The members of one export as the importer of the step reads them: each with the IMSI of its link."""
    return [{"member": item["member"], "imsi": sp.identity_of(study["trace"], item["member"])[1],
             "episode_id": item["episode_id"], "case": item["case"], "label": item["label"]}
            for item in export["members"]]


def comb_of(resource):
    made = resource["srs"]
    return made["first_subcarrier"] + made["comb_size"] * np.arange(made["pilots"])


def oracle_spec(resource, study, delay_bins):
    """What the three functions of the feature stream read of a specification, for an interval of this cell."""
    declared = study["oracle"]
    return {"radio": {"scs_khz": resource["carrier"]["scs_khz"], "period_slots": resource["srs"]["period_slots"]},
            "steps": {"cube": "comb_cube", "static": declared["static"], "delay": declared["delay"],
                      "doppler": declared["doppler"], "features": "dd_compact"},
            "view": {"delay_bins": delay_bins, "doppler_grid": None, "floor_db": declared["floor_db"]}}


def oracle(rows, resource, cadence, region, study):
    """The floor on the decided intervals of some entries. Returns (answers, account).

    rows are entries of one group as the stage of I-07 wrote them, each with its directory in
    the set and its grid gain. An answer names one decided interval of one member: moving where
    its view holds power outside the static column, quiet where it holds none. Beside a moving
    interval stands its strongest cell, and whether that cell lies inside the search region.
    """
    comb, start = comb_of(resource), resource["srs"]["start_symbol"]
    scs, frames = resource["carrier"]["scs_khz"], resource["carrier"]["slots_per_frame"]
    interval, step = cadence["interval_occasions"], cadence["step_occasions"]
    spec = oracle_spec(resource, study, region["delay_bins"])
    lattice = (resource["srs"]["first_subcarrier"], resource["srs"]["comb_size"], resource["srs"]["pilots"],
               list(range(resource["antennas"])))
    answers, axes_said = [], None
    for row in rows:
        directory = Path(row["directory"])
        listed = read_json(directory / "manifest.json")["opportunities"]
        if len(listed) != row["opportunities"] or row["opportunities"] < cadence["occasions"]:
            raise SetError(f"the entry {row['episode_id']} holds {len(listed)} occasions, and the cadence of the job "
                           f"reads {cadence['occasions']}")
        entry = views.Entry(directory)
        try:
            for case in sorted(episodes.CASES):
                label = int(episodes.CASES[case])
                for number in cadence["decided_intervals"]:
                    first = number * step
                    held = np.stack([views.scaled_channel(entry.h(case, index)[:, start, :][:, comb], row["grid_gain"])
                                     for index in range(first, first + interval)])
                    times = [features.symbol_time_tc(scs, item["sfn"] * frames + item["slot"], start)
                             for item in listed[first:first + interval]]
                    axes = features.axes_of(spec, lattice, times)
                    if axes is None:
                        raise SetError(f"the occasions of the interval {number} of the entry {row['episode_id']} are not "
                                       "one per period of the resource")
                    # The cube of the stream is [frequency, slow time, rx]; held is [slow time, rx, frequency].
                    cube = np.ascontiguousarray(held.transpose(2, 0, 1), dtype=np.complex128)
                    power, scalars = features.view_of(spec, cube, np.ones(cube.shape, dtype=bool), axes)
                    found = features.features_of(spec, power, scalars, axes)
                    made = {"schema": ANSWER_SCHEMA, "entry": row["episode_id"], "case": case, "label": label,
                            "interval": number, "answer": QUIET if isinstance(found, str) else MOVING, "peak": None,
                            "inside_the_search_region": None}
                    if not isinstance(found, str):
                        peak = found[2]["peak"]
                        made["peak"] = {"delay_ns": peak["delay_ns"], "doppler_hz": peak["doppler_hz"]}
                        made["inside_the_search_region"] = bool(
                            region["delay_ns"][0] <= peak["delay_ns"] < region["delay_ns"][1]
                            and region["doppler_hz"][0] <= peak["doppler_hz"] <= region["doppler_hz"][1])
                    answers.append(made)
                    if axes_said is None:
                        axes_said = {"delay": {name: axes["delay"][name] for name in ("bins", "resolution_ns", "kept_ns")},
                                     "doppler": {name: axes["doppler"][name] for name in
                                                 ("resolution_hz", "sample_interval_s", "unambiguous_hz")},
                                     "slow_time_samples": axes["slow_time"]["samples"]}
        finally:
            entry.close()
    account = {"entries": len(rows), "intervals_per_member": len(cadence["decided_intervals"]), "answers": len(answers),
               "axes": axes_said,
               "moving_inside_the_search_region": sum(1 for item in answers if item["inside_the_search_region"]),
               "reads": "the stored channel g H on the comb of the SRS symbol, complex64, as the oracle of I-08 reads it"}
    return answers, account


def oracle_counts(answers, members):
    """What the oracle row counts: the decided intervals with moving power and those with none, by label.

    members is the count of members of one class. A target-present interval with moving power
    is detected and a target-absent one is an alert; an interval without any is quiet.
    """
    per_member = {}
    for item in answers:
        per_member.setdefault((item["entry"], item["case"]), 0)
        per_member[(item["entry"], item["case"])] += 1
    each = max(per_member.values()) if per_member else 0
    made = {"target_present": {"of": members * each, "eligible": 0, "skipped": 0, "detected": 0, "missed": 0},
            "target_absent": {"of": members * each, "eligible": 0, "skipped": 0, "alerts": 0, "quiet": 0}}
    for item in answers:
        side = made["target_present" if item["label"] else "target_absent"]
        side["eligible"] += 1
        if item["label"]:
            side["detected" if item["answer"] == MOVING else "missed"] += 1
        else:
            side["alerts" if item["answer"] == MOVING else "quiet"] += 1
    for side in made.values():
        if side["eligible"] > side["of"]:
            raise SetError("the oracle answered on more intervals than the entries hold")
        side["skipped"] = side["of"] - side["eligible"]
    return made


def truth_of(rows, resource, cadence):
    """Where the truth lies: the rate of the path length of the target in every decided interval. Returns (lines, summary).

    The rate is that of the first-order return, transmitter to target to receiver, from the
    position and the velocity that the entry stores for each occasion and from its geometry
    alone. A Doppler cell of an interval is the wavelength over its length. A rate inside the
    first cell is one that the slow time of an interval does not resolve from the room.
    """
    carrier = resource["carrier"]["carrier_hz"]
    interval, step = cadence["interval_occasions"], cadence["step_occasions"]
    cell = sp.doppler_cell_mps(carrier, cadence["interval_s"])
    lines = []
    for row in rows:
        manifest = read_json(Path(row["directory"]) / "manifest.json")
        try:
            geometry = manifest["geometry"]
            truth = next(case["truth"] for case in manifest["cases"] if case["id"] == "b")
            for number in cadence["decided_intervals"]:
                rates, speeds = [], []
                for item in truth[number * step:number * step + interval]:
                    found = episodes.bistatic(geometry, item["position_m"], item["velocity_m_s"], carrier)
                    rates.append(-found["doppler_hz"] * episodes.SPEED_OF_LIGHT_M_S / carrier)
                    speeds.append(math.sqrt(sum(value * value for value in item["velocity_m_s"])))
                if len(rates) != interval:
                    raise SetError(f"the entry {row['episode_id']} stores the truth of {len(truth)} occasions, and the "
                                   f"interval {number} ends at {number * step + interval}")
                mean = sum(rates) / len(rates)
                lines.append({"entry": row["episode_id"], "trajectory": row["trajectory"], "interval": number,
                              "path_rate_mps": {"mean": mean, "min": min(rates), "max": max(rates)},
                              "speed_mps": sum(speeds) / len(speeds), "doppler_hz": sp.sb.doppler_hz(mean, carrier),
                              "doppler_cells": abs(mean) / cell})
        except (KeyError, TypeError, StopIteration) as error:
            raise SetError(f"the entry {row['episode_id']} stores no truth of its target: {error!r}") from None
    cells = sorted(line["doppler_cells"] for line in lines)
    by_cell = {}
    for value in cells:
        by_cell[str(int(value))] = by_cell.get(str(int(value)), 0) + 1
    summary = {"intervals": len(lines), "doppler_cell_mps": cell, "interval_s": cadence["interval_s"],
               "carrier_hz": carrier, "inside_the_first_cell": sum(1 for value in cells if value < 1.0),
               "by_whole_cells": dict(sorted(by_cell.items(), key=lambda pair: int(pair[0]))),
               "cells": None if not cells else {"min": cells[0], "median": cells[len(cells) // 2], "max": cells[-1]},
               "what": "the rate at which the path length transmitter, target, receiver changes, as the mean over the "
                       "occasions of a decided interval, in Doppler cells of the interval: the wavelength over its "
                       "length. Inside the first cell a rank-1 SVD takes a mover out with the room"}
    return lines, summary


__all__ = ["SetError", "check_set", "probe_of", "members_of", "oracle", "oracle_counts", "truth_of"]
