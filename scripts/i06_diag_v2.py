#!/usr/bin/env python3
"""Read-only diagnostic of the job of the stage matrix (implementation index I-06).

    cd <the checkout>; source isac/bin/activate
    python /path/to/i06_diag.py                      both parts, both cells (a few minutes)
    python /path/to/i06_diag.py --skip-archives      part A alone: the records of the job (seconds)
    python /path/to/i06_diag.py --cell demo_20mhz    one cell

Keep this file outside the checkout: an untracked file fails the tree check of a gate.

It answers four questions about the accepted job, from what the job kept on this host:

  A1  Are the windows and the labels of the two chains the same windows and labels?
  A2  Why is the delay-Doppler branch at chance: do its features carry the target at all, once
      the background of a condition is known, and what did its fit do?
  A3  Where do the detections and the alerts of every row lie, by noise level and clutter state?
  A4  Are o1_grid and o2_pilot_ls the same inputs, and how far apart are two fits on them?
  A5  What does a classical statistic detect on the input of the CNN itself: the same window of
      one period, the same target-absent training windows as background, and no model?
  A6  How far is the position of the CNN from the truth, beside a predictor that knows nothing?
  B1  Are the stages in one unit? The error and the complex gain of o2_pilot_ls and of
      o3_executed against o0_reference, by noise level, and how much of the reference channel
      moves inside one TDD period and across the eight periods of an entry.
  B2  What would the delay-Doppler branch detect with static removal and a window of 1, 2, 4
      or 8 periods, at the false-alarm target that the negatives of each window resolve?

Part A reads JSON files of the job directory, and for A5 the sample tensors of the CNN beside them. Part B opens the kept archives of the replay
(records/<run>/consumer-o2 and consumer-o3) and the entries of the research set, forms the
stages with the code of the step, and runs the accepted feature stream and the accepted fit of
the linear head in this process. It launches no receiver, fits no CNN, uses no GPU, holds no
lock, and changes nothing: it writes one new directory, results/runs/i06-diag-<utc>, which git
ignores. Training and validation entries only (rule 1). Nothing here is a result.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fnmatch
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROLES = ("training", "validation")
ARMS = ("o0", "o1", "o2", "o3")
STAGES = {"o0": "o0_reference", "o1": "o1_grid", "o2": "o2_pilot_ls", "o3": "o3_executed"}
SCANNED = ("o0", "o2", "o3")  # o1_grid is o2_pilot_ls bit for bit: the control of the job


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def read_jsonl(path):
    with open(path, encoding="ascii") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def auc(scores, labels):
    """The probability that a target-present window scores above a target-absent one. Ties count one half."""
    scores, present = np.asarray(scores, dtype=np.float64), np.asarray(labels) == 1
    positives, negatives = int(present.sum()), int((~present).sum())
    if not positives or not negatives:
        return None
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((rank[present].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def db(value):
    return "-inf" if not value > 0 else f"{10.0 * math.log10(value):+.1f}"


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def spread(values):
    values = sorted(values)
    if not values:
        return None
    return {"min": values[0], "median": values[len(values) // 2], "max": values[-1], "count": len(values)}


def conditions_of(table):
    made = {}
    for row in table["episodes"]:
        condition = row.get("condition") or {}
        made[row["episode_id"]] = {"clutter": str(condition.get("clutter", "none")),
                                   "snr_db": condition.get("snr_db", row.get("snr_db")), "group": row["group"]}
    return made


def condition_key(condition):
    return f"{condition['clutter']}/{condition['snr_db']}"


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)
        self.lines.append(text)


# ---------------------------------------------------------------- part A: the records of the job
def load_samples(cell_dir):
    made = {"delay_doppler": {}, "cusense_like": {}}
    for chain in made:
        for arm in ARMS:
            made[chain][arm] = {role: {row["window"]: row for row in read_jsonl(
                cell_dir / "samples" / chain / arm / f"{role}.jsonl")} for role in ROLES}
    return made


def check_join(samples, windows, labels):
    made = {}
    for arm in ARMS:
        for role in ROLES:
            dd, cnn = samples["delay_doppler"][arm][role], samples["cusense_like"][arm][role]
            common = set(dd) & set(cnn)
            made[f"{arm}/{role}"] = {
                "delay_doppler": len(dd), "cusense_like": len(cnn), "common": len(common),
                "target_present": sum(row["label"] for row in dd.values()),
                "label_differs": sum(dd[name]["label"] != cnn[name]["label"] for name in common),
                "pair_differs": sum(dd[name]["pair"] != cnn[name]["pair"] for name in common),
                "not_in_index": sum(name not in windows for name in dd),
                "label_differs_from_index": sum(name in windows and labels[windows[name]["case"]] != dd[name]["label"]
                                                for name in dd),
                "pair_differs_from_index": sum(name in windows and windows[name]["episode"] != dd[name]["pair"]
                                               for name in dd),
                "role_differs_from_index": sum(name in windows and windows[name].get("role", role) != role for name in dd)}
    return made


def check_same_inputs(samples):
    made = {}
    for role in ROLES:
        first, second = samples["cusense_like"]["o1"][role], samples["cusense_like"]["o2"][role]
        common = set(first) & set(second)
        dd_first, dd_second = samples["delay_doppler"]["o1"][role], samples["delay_doppler"]["o2"][role]
        dd_common = set(dd_first) & set(dd_second)
        made[role] = {"windows": len(common),
                      "same_tensors": sum(first[name].get("mean_sha256") == second[name].get("mean_sha256")
                                          and first[name].get("count_sha256") == second[name].get("count_sha256")
                                          for name in common),
                      "delay_doppler_windows": len(dd_common),
                      "same_feature_values": sum(dd_first[name]["values"] == dd_second[name]["values"]
                                                 for name in dd_common)}
    return made


def feature_facts(training, validation, patterns, conditions):
    """What the selected features of one stage hold of the target, on validation windows."""
    names = next(iter(validation.values()))["names"]
    places = [index for index, name in enumerate(names) if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)]
    columns = [names[index] for index in places]

    def matrix(rows):
        rows = list(rows.values())
        return (np.array([[row["values"][index] for index in places] for row in rows], dtype=np.float64),
                np.array([row["label"] for row in rows]), [condition_key(conditions[row["pair"]]) for row in rows])

    xt, yt, ct = matrix(training)
    xv, yv, cv = matrix(validation)
    ct, cv = np.array(ct), np.array(cv)
    per_column = {}
    for place, name in enumerate(columns):
        present, absent = xv[yv == 1, place], xv[yv == 0, place]
        per_column[name] = {"present_mean": float(present.mean()), "present_std": float(present.std()),
                            "absent_mean": float(absent.mean()), "absent_std": float(absent.std()),
                            "auc_one_sided": auc(xv[:, place], yv)}
    # The distance of a window from the target-absent training windows of its own condition.
    score = np.zeros(len(xv))
    unknown = 0
    for key in sorted(set(cv)):
        background = xt[(yt == 0) & (ct == key)]
        chosen = cv == key
        if not len(background):
            unknown += int(chosen.sum())
            continue
        centre, deviation = background.mean(axis=0), background.std(axis=0)
        floor = 1e-9 * np.maximum(1.0, np.abs(centre))
        score[chosen] = (((xv[chosen] - centre) / np.maximum(deviation, floor)) ** 2).sum(axis=1)
    absent = [tuple(row) for row in xv[yv == 0]]
    absent_set = set(absent)
    by_condition = defaultdict(set)
    for row, key in zip(xv[yv == 0], cv[yv == 0]):
        by_condition[key].add(tuple(row))
    return {"columns": columns, "per_column": per_column,
            "auc_distance_from_background_of_condition": auc(score, yv), "windows_without_background": unknown,
            "validation_absent": len(absent), "distinct_absent_vectors": len(absent_set),
            "distinct_absent_vectors_by_condition": {key: len(value) for key, value in sorted(by_condition.items())},
            "present_equal_to_an_absent_vector": int(sum(tuple(row) in absent_set for row in xv[yv == 1])),
            "validation_present": int((yv == 1).sum())}


def scores_by_condition(cell_dir, chain, windows, labels, conditions):
    made = []
    for path in sorted((cell_dir / "scores" / chain).glob("*/*.json")):
        record = read_json(path)
        for tested, kept in sorted(record["tested"].items()):
            level = kept["threshold"]
            tally = defaultdict(lambda: [0, 0, 0, 0])  # detected, present, alerts, absent
            flags, absent = [], []
            for name, logit in zip(kept["windows"], kept["logits"]):
                known = windows[name]
                label, condition = labels[known["case"]], conditions[known["episode"]]
                flags.append(label)
                if not label:
                    absent.append(logit)
                for key in (f"snr={condition['snr_db']}", f"clutter={condition['clutter']}", "all"):
                    cell = tally[key]
                    cell[1 if label else 3] += 1
                    cell[0 if label else 2] += logit > level
            made.append({"trained": path.parent.name, "seed": record["seed"], "tested": tested, "threshold": level,
                         "auc": auc(kept["logits"], flags), "distinct_absent_logits": len(set(absent)),
                         "absent": len(absent), "by": {key: tally[key] for key in sorted(tally)},
                         "logits": dict(zip(kept["windows"], kept["logits"])),
                         "errors_m": [value for value in (kept.get("errors_m") or []) if value is not None]})
    return made


def part_a(cell_dir, patterns, say):
    table = read_json(cell_dir / "split.json")
    windows = read_json(cell_dir / "windows.json")["windows"]
    labels, conditions = table["labels"], conditions_of(table)
    found = {}
    cnn_rows = []
    samples = load_samples(cell_dir)

    say("A1. The windows and the labels of the two chains")
    found["join"] = join = check_join(samples, windows, labels)
    faults = 0
    for name, item in join.items():
        wrong = sum(item[key] for key in item if key.endswith(("differs", "from_index", "not_in_index")))
        wrong += (item["delay_doppler"] != item["common"]) + (item["cusense_like"] != item["common"])
        faults += wrong
        say(f"  {name:14s} {item['common']:5d} windows in both chains, {item['target_present']:5d} target-present, "
            f"{wrong} disagreement(s)")
    say(f"  -> {'the two chains hold the same windows with the same labels, and those of the index' if not faults else 'DISAGREEMENTS: see join in diag.json'}")

    say("A4. o1_grid against o2_pilot_ls as inputs")
    found["same_inputs"] = same = check_same_inputs(samples)
    for role, item in same.items():
        say(f"  {role:10s} CNN window tensors equal by hash on {item['same_tensors']} of {item['windows']}; "
            f"delay-Doppler vectors equal on {item['same_feature_values']} of {item['delay_doppler_windows']}")

    say("A2. What the features of the delay-Doppler branch hold, on validation windows")
    say("    auc1 = the best single selected column read one-sided, as a linear head reads it")
    say("    aucB = the distance of the vector from the target-absent training windows of its own noise level and")
    say("           clutter state, a statistic that knows the background and that no linear head can form")
    found["features"] = {}
    for arm in ARMS:
        facts = feature_facts(samples["delay_doppler"][arm]["training"], samples["delay_doppler"][arm]["validation"],
                              patterns, conditions)
        found["features"][arm] = facts
        one_sided = [abs(item["auc_one_sided"] - 0.5) + 0.5 for item in facts["per_column"].values()
                     if item["auc_one_sided"] is not None]
        say(f"  {arm}: auc1 {fmt(max(one_sided) if one_sided else None)}, aucB "
            f"{fmt(facts['auc_distance_from_background_of_condition'])}; {facts['distinct_absent_vectors']} distinct "
            f"vectors among {facts['validation_absent']} target-absent windows; "
            f"{facts['present_equal_to_an_absent_vector']} of {facts['validation_present']} target-present vectors "
            "equal a target-absent one")
        for name, item in facts["per_column"].items():
            say(f"      {name:22s} present {item['present_mean']:8.3f} +- {item['present_std']:6.3f} dB, absent "
                f"{item['absent_mean']:8.3f} +- {item['absent_std']:6.3f} dB, one-sided auc {fmt(item['auc_one_sided'])}")
    found["fits"] = {}
    for arm in ARMS:
        path = cell_dir / "fits" / "delay_doppler" / arm / "head" / "fit.json"
        if not path.is_file():
            continue
        fit = read_json(path)
        history, at = fit["history"], fit["at_the_frozen_threshold"]
        found["fits"][arm] = fit
        say(f"  fit {arm}: loss {history['initial_loss']:.6f} -> {history['final_loss']:.6f} in "
            f"{history['evaluations']} evaluations, gradient {history['gradient_norm']:.1e}; auc training "
            f"{fmt(at['training']['area_under_curve'])}, validation {fmt(at['validation']['area_under_curve'])}; "
            f"constant columns {fit['normalizer_constant_columns']}")
        say("      weights " + ", ".join(f"{name} {value:+.3f}" for name, value in fit["weights"].items())
            + f", bias {fit['bias']:+.3f}")

    say("A3. Detections of target-present and alerts of target-absent windows by noise level (10 / 20 / 30 dB)")
    found["scores"] = {}
    for chain in ("cusense_like", "delay_doppler"):
        rows = scores_by_condition(cell_dir, chain, windows, labels, conditions)
        found["scores"][chain] = [{key: value for key, value in row.items() if key not in ("logits", "errors_m")}
                                  for row in rows]
        if chain == "cusense_like":
            cnn_rows = rows
        say(f"  {chain}: trained -> tested, seed: detected by noise level | alerts by noise level | auc | distinct "
            "target-absent logits")
        for row in rows:
            levels = [key for key in row["by"] if key.startswith("snr=")]
            levels.sort(key=lambda key: float(key[4:]) if key[4:] not in ("None",) else 0.0)
            detected = " ".join(f"{row['by'][key][0]:4d}/{row['by'][key][1]}" for key in levels)
            alerts = " ".join(f"{row['by'][key][2]:3d}" for key in levels)
            say(f"    {row['trained']:11s} -> {row['tested']:11s} {str(row['seed'] or 'head'):9s} {detected} | {alerts} | "
                f"{fmt(row['auc'])} | {row['distinct_absent_logits']} of {row['absent']}")
        if chain == "cusense_like":
            say("  cusense_like by clutter state, diagonal rows, detected / alerts:")
            for row in rows:
                if row["trained"] != row["tested"]:
                    continue
                states = [key for key in row["by"] if key.startswith("clutter=")]
                say(f"    {row['trained']:11s} {str(row['seed']):9s} " + "  ".join(
                    f"{key[8:]} {row['by'][key][0]}/{row['by'][key][1]} / {row['by'][key][2]}" for key in states))
            say("A4. Two fits on the same inputs: the models of o1 and of o2, one seed, on the same windows")
            found["fit_noise"] = []
            by_key = {(row["trained"], row["seed"], row["tested"]): row for row in rows}
            for (trained, seed, tested), first in sorted(by_key.items(), key=str):
                second = by_key.get(("o2", seed, tested))
                if trained != "o1" or second is None or tested not in ("o2", "o3"):
                    continue
                names = [name for name in first["logits"] if name in second["logits"]]
                gaps = [abs(first["logits"][name] - second["logits"][name]) for name in names]
                flips = sum((first["logits"][name] > first["threshold"]) != (second["logits"][name] > second["threshold"])
                            for name in names)
                item = {"seed": seed, "tested": tested, "windows": len(names), "largest_logit_gap": max(gaps),
                        "median_logit_gap": sorted(gaps)[len(gaps) // 2], "decisions_that_differ": flips}
                found["fit_noise"].append(item)
                say(f"    seed {seed} on {tested}: logits differ by {item['median_logit_gap']:.3f} in the median and "
                    f"{item['largest_logit_gap']:.3f} at most; {flips} of {len(names)} decisions differ")
    try:
        found["template_controls"] = template_controls(cell_dir, table, cnn_rows, say)
    except Exception:  # noqa: BLE001 - a part that stops is reported, and the others stand
        found["template_controls_problem"] = traceback.format_exc()
        say("A5 STOPPED:\n" + found["template_controls_problem"])
    try:
        found["position"] = position_facts(cell_dir, samples, cnn_rows, say)
    except Exception:  # noqa: BLE001
        found["position_problem"] = traceback.format_exc()
        say("A6 STOPPED:\n" + found["position_problem"])
    return found, table, samples


# ---------------------------------------------------------------- A5 and A6: the CNN beside what knows less
def mean_of(means, counts, indices, chunk=256):
    """The complex mean of the records behind some windows, each with its count: cusense.merge_means in pieces."""
    total = np.zeros(means.shape[1:], dtype=np.complex128)
    count = np.zeros(means.shape[1:], dtype=np.uint64)
    for start in range(0, len(indices), chunk):
        part = indices[start:start + chunk]
        weights = counts[part].astype(np.uint64)
        total += (means[part].astype(np.complex128) * weights).sum(axis=0)
        count += weights.sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), 0), count


def differences(means, counts, template, chunk=256):
    """|H_t| - |H_B| averaged over the DM-RS symbols, for every window: cusense.background_subtract in pieces.

    Returns (d [N, A, K] float64, valid [N, A, K]): the input of the CNN before its z-score.
    """
    values, held = template
    magnitude, there = np.abs(values), held > 0
    made, bits = [], []
    for start in range(0, len(means), chunk):
        usable = (counts[start:start + chunk] > 0) & there[None]
        gap = np.where(usable, np.abs(means[start:start + chunk].astype(np.complex128)) - magnitude[None], 0.0)
        symbols = usable.sum(axis=3)
        made.append(np.where(symbols > 0, gap.sum(axis=3) / np.maximum(symbols, 1), 0.0))
        bits.append(symbols > 0)
    return np.concatenate(made), np.concatenate(bits)


def energy(d, valid):
    return (d * d * valid).sum(axis=(1, 2)) / np.maximum(valid.sum(axis=(1, 2)), 1)


def delay_ratio(d, low):
    """The power of d in its lowest delay bins over the median of the others, summed over the antennas."""
    power = (np.abs(np.fft.rfft(d, axis=2)) ** 2).sum(axis=1)
    rest = np.median(power[:, low + 1:], axis=1)
    return power[:, :low + 1].mean(axis=1) / np.maximum(rest, 1e-300)


def template_controls(cell_dir, table, cnn_rows, say):
    from ocudu_cuda_isac.evaluation import domain_matrix as dm
    from ocudu_cuda_isac.sensing import cusense

    conditions = conditions_of(table)
    say("A5. A classical statistic on the input of the CNN: one period, the template of the target-absent training")
    say("    windows, no model. Each is thresholded on its validation negatives at the target they resolve.")
    say("    energy/pooled  = mean of (|H_t| - |H_B|)^2 with the one template that the CNN is given")
    say("    energy/nearest = the same with one template per clutter state, the least of the three taken")
    say("    delay/nearest  = of that difference, the power in the delay bins under 200 ns over the median of the rest")
    found = {}
    for arm in ("o2", "o3"):
        spec = read_json(cell_dir / "specs" / f"cusense_like-{arm}.json")
        training = cusense.read_samples(cell_dir / "samples" / "cusense_like" / arm / "training.jsonl")
        validation = cusense.read_samples(cell_dir / "samples" / "cusense_like" / arm / "validation.jsonl")
        absent = [index for index, row in enumerate(training.rows) if row["label"] == 0]
        state_of = [conditions[row["pair"]]["clutter"] for row in training.rows]
        states = sorted({state_of[index] for index in absent})
        pooled = mean_of(training.means, training.counts, absent)
        by_state = {state: mean_of(training.means, training.counts, [index for index in absent if state_of[index] == state])
                    for state in states}
        flags = [row["label"] for row in validation.rows]
        levels = [conditions[row["pair"]]["snr_db"] for row in validation.rows]
        d_pooled, valid = differences(validation.means, validation.counts, pooled)
        per_state = [differences(validation.means, validation.counts, by_state[state]) for state in states]
        energies = np.stack([energy(d, bits) for d, bits in per_state])
        chosen = energies.argmin(axis=0)
        d_nearest = np.stack([per_state[state][0][index] for index, state in enumerate(chosen)])
        spacing_hz = spec["support"]["subcarrier_step"] * spec["radio"]["scs_khz"] * 1000.0
        low = max(2, int(math.ceil(200e-9 * d_nearest.shape[2] * spacing_hz)))
        right = sum(states[state] == conditions[row["pair"]]["clutter"] for state, row in zip(chosen, validation.rows))
        statistics = {"energy/pooled": energy(d_pooled, valid), "energy/nearest": energies.min(axis=0),
                      "delay/nearest": delay_ratio(d_nearest, low)}
        point = dm.target_of(flags.count(0))
        made = {"states": states, "template_of_the_own_state_chosen": int(right), "windows": len(flags),
                "delay_bins_low": low, "target": point["resolved_target"], "statistics": {}}
        say(f"  {arm}: {len(states)} clutter state(s); the nearest template is that of the window's own state on {right} of "
            f"{len(flags)} validation windows; target {point['resolved_target']:.4f} on {flags.count(0)} negatives")
        for name, values in statistics.items():
            values = [float(value) for value in values]
            level = dm.threshold_of(values, flags, point["resolved_target"])
            by_level = defaultdict(lambda: [0, 0, 0, 0])
            for value, flag, snr in zip(values, flags, levels):
                cell = by_level[snr]
                cell[1 if flag else 3] += 1
                cell[0 if flag else 2] += value > level["logit"]
            order = sorted(by_level, key=lambda value: (value is None, value))
            item = {"auc": auc(values, flags), "detected": sum(by_level[key][0] for key in order),
                    "present": flags.count(1), "alerts": sum(by_level[key][2] for key in order),
                    "by_snr": {str(key): by_level[key] for key in order}}
            made["statistics"][name] = item
            say(f"    {name:15s} auc {fmt(item['auc'])}; detected {item['detected']} of {item['present']}, alerts "
                f"{item['alerts']}; by noise level " + " ".join(f"{by_level[key][0]}/{by_level[key][1]}" for key in order))
        beside = [row for row in cnn_rows if row["trained"] == arm and row["tested"] == arm]
        made["cnn"] = [{"seed": row["seed"], "auc": row["auc"], "detected": row["by"]["all"][0],
                        "alerts": row["by"]["all"][2]} for row in beside]
        say("    the CNN on the same windows: " + "; ".join(
            f"seed {row['seed']} auc {fmt(row['auc'])}, detected {row['by']['all'][0]} of {row['by']['all'][1]}, alerts "
            f"{row['by']['all'][2]}" for row in beside))
        found[arm] = made
        del training, validation, per_state, d_pooled, d_nearest
    return found


def error_facts(errors):
    errors = sorted(errors)
    if not errors:
        return None
    rank = lambda share: errors[min(len(errors) - 1, max(0, int(math.ceil(share * len(errors))) - 1))]  # noqa: E731
    return {"count": len(errors), "mean_m": sum(errors) / len(errors), "p50_m": rank(0.5), "p90_m": rank(0.9),
            "p95_m": rank(0.95), "within_0p5_m": sum(value <= 0.5 for value in errors) / len(errors),
            "within_1_m": sum(value <= 1.0 for value in errors) / len(errors),
            "within_2_m": sum(value <= 2.0 for value in errors) / len(errors)}


def position_facts(cell_dir, samples, cnn_rows, say):
    say("A6. The position of a target-present validation window, per window and without smoothing, in metres")
    grid = read_json(cell_dir / "grid.json")
    area = grid["area"]
    centre = [(area["x_m"][0] + area["x_m"][1]) / 2.0, (area["y_m"][0] + area["y_m"][1]) / 2.0]
    truth = {role: [row["position_m"] for row in samples["cusense_like"]["o2"][role].values()
                    if row["label"] == 1 and row.get("position_m")] for role in ROLES}
    known = [sum(position[axis] for position in truth["training"]) / max(len(truth["training"]), 1) for axis in (0, 1)]
    found = {"centre_of_the_area": error_facts([math.dist(position, centre) for position in truth["validation"]]),
             "mean_training_position": error_facts([math.dist(position, known) for position in truth["validation"]]),
             "rows": []}

    def line(name, facts):
        if facts is None:
            return f"  {name}: no position"
        return (f"  {name}: mean {facts['mean_m']:.2f}, median {facts['p50_m']:.2f}, 90th percentile "
                f"{facts['p90_m']:.2f}, 95th {facts['p95_m']:.2f}; within 0.5 m {100 * facts['within_0p5_m']:.1f} %, "
                f"1 m {100 * facts['within_1_m']:.1f} %, 2 m {100 * facts['within_2_m']:.1f} %")

    say(line("always the centre of the area   ", found["centre_of_the_area"]))
    say(line("always the mean training position", found["mean_training_position"]))
    for row in cnn_rows:
        if row["trained"] != row["tested"]:
            continue
        facts = error_facts(row["errors_m"])
        found["rows"].append({"arm": row["trained"], "seed": row["seed"], "error": facts})
        say(line(f"CNN {row['trained']:11s} seed {row['seed']}", facts))
    return found


# ---------------------------------------------------------------- part B: the archives and the set
def sweep_specs(base, features):
    """The window specifications of part B, from the specification that the job used for the cell."""
    slots, rows = base["sequence"]["slots_in_period"], base["sequence"]["reference_symbols"]

    def make(tag, periods, static, doppler, grid, slots_of=slots, rows_of=rows):
        spec = json.loads(json.dumps(base))
        spec["spec_id"] = f"diag-{tag}"
        spec["sequence"] = {"slots_in_period": list(slots_of), "reference_symbols": list(rows_of)}
        spec["window"] = dict(base["window"], periods=periods, hop_periods=periods)
        spec["steps"] = dict(base["steps"], static=static, doppler=doppler)
        spec["view"] = dict(base["view"], doppler_grid=grid)
        return features.check_spec(spec)

    return {"as-built": features.check_spec(json.loads(json.dumps(base))),
            "p1-mean": make("p1-mean", 1, "window_mean", "ndft", {"bins": 5, "step_hz": 360.0}),
            "p2-mean": make("p2-mean", 2, "window_mean", "ndft", {"bins": 5, "step_hz": 50.0}),
            "p4-mean": make("p4-mean", 4, "window_mean", "ndft", {"bins": 5, "step_hz": 50.0}),
            "p8-mean": make("p8-mean", 8, "window_mean", "ndft", {"bins": 9, "step_hz": 25.0}),
            "p8-s34": make("p8-s34", 8, "window_mean", "fft", None, slots[:1], rows[:1])}


def open_run(where):
    """What one kept capture replays, and its two archives, from the files of its directory."""
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator
    from ocudu_cuda_isac.episodes import grid_apply, presence_head
    from ocudu_cuda_isac.episodes import native_estimate as plans
    from ocudu_cuda_isac.sensing import obs

    try:
        channel = grid_apply.load_plan(where / presence_head.CHANNEL_PLAN)
    except Exception:  # noqa: BLE001 - a plan that was written by the job is read as it is
        channel = read_json(where / presence_head.CHANNEL_PLAN)
    try:
        plan = plans.load_plan(where / presence_head.PLAN)
    except Exception:  # noqa: BLE001
        plan = read_json(where / presence_head.PLAN)
    archives = {stream: obs.open_archive(where / f"consumer-{stream}") for stream in ("o2", "o3")}
    return evaluator.Replay(channel, plan), archives, presence_head.keys_of(channel)


class Sums:
    """Running sums of one group of opportunities, for the error and the gain of two stages against the reference."""

    def __init__(self):
        self.count = self.elements = 0
        self.reference = self.power2 = self.power3 = self.error2 = self.error3 = self.error32 = 0.0
        self.cross2 = self.cross3 = 0j

    def add(self, o0, o2, o3, valid):
        a, b, c = (np.asarray(value, dtype=np.complex128)[valid] for value in (o0, o2, o3))
        self.count += 1
        self.elements += int(valid.sum())
        self.reference += float((np.abs(a) ** 2).sum())
        self.power2 += float((np.abs(b) ** 2).sum())
        self.power3 += float((np.abs(c) ** 2).sum())
        self.error2 += float((np.abs(b - a) ** 2).sum())
        self.error3 += float((np.abs(c - a) ** 2).sum())
        self.error32 += float((np.abs(c - b) ** 2).sum())
        self.cross2 += complex((b * np.conj(a)).sum())
        self.cross3 += complex((c * np.conj(a)).sum())

    def facts(self):
        if not self.reference > 0:
            return {"opportunities": self.count}
        gain2, gain3 = self.cross2 / self.reference, self.cross3 / self.reference
        return {"opportunities": self.count, "elements": self.elements,
                "o2_error_over_reference": self.error2 / self.reference,
                "o3_error_over_reference": self.error3 / self.reference,
                "o3_minus_o2_over_reference": self.error32 / self.reference,
                "o2_power_over_reference": self.power2 / self.reference,
                "o3_power_over_reference": self.power3 / self.reference,
                "o2_gain": {"magnitude": abs(gain2), "phase_deg": math.degrees(math.atan2(gain2.imag, gain2.real))},
                "o3_gain": {"magnitude": abs(gain3), "phase_deg": math.degrees(math.atan2(gain3.imag, gain3.real))},
                # What is left of a stage after its best complex gain onto the reference is taken out.
                "o2_error_after_gain": max(self.power2 / self.reference - abs(gain2) ** 2, 0.0),
                "o3_error_after_gain": max(self.power3 / self.reference - abs(gain3) ** 2, 0.0)}


def motion_of(held, period_slots):
    """How much of the reference channel of one member moves: inside a period, and across its periods."""
    total = float(sum((np.abs(values) ** 2).sum() for _, values in held))
    if not total > 0:
        return None
    periods = defaultdict(list)
    for slot, values in held:
        periods[slot // period_slots].append(values)
    inside = 0.0
    for values in periods.values():
        stack = np.concatenate(values, axis=1)  # [rx, symbols of the period, pilot]
        inside += float((np.abs(stack - stack.mean(axis=1, keepdims=True)) ** 2).sum())
    stack = np.concatenate([values for _, values in held], axis=1)
    across = float((np.abs(stack - stack.mean(axis=1, keepdims=True)) ** 2).sum())
    return {"inside": inside / total, "across": across / total, "periods": len(periods)}


def scan_run(name, role, context, archives, keys, table, specs, state, modules):
    """Every record of one kept capture: the sums of B1, and the lines of every window specification of B2."""
    views, features, presence_head, evaluator = modules
    lookup = presence_head.by_key(table)
    by_directory = {row["directory"]: row for row in table["episodes"]}
    conditions = conditions_of(table)
    period_slots = next(iter(specs.values()))["radio"]["period_slots"]
    streams = {(tag, arm): features.Stream(spec) for tag, spec in specs.items() for arm in SCANNED}
    lines = {key: [] for key in streams}
    by_opportunity = archives["o3"].by_opportunity
    held, held_key = [], None

    def flush():
        if held_key is None or not held:
            return
        found = motion_of(held, period_slots)
        if found is not None:
            label = lookup[held_key]["label"]
            state["motion"][label].append(found)

    for record in archives["o2"].records:
        header = record.header
        executed = by_opportunity.get(header["opportunity"])
        if executed is None:
            state["problems"].append(f"{name}: the O2 record {header['sequence']} has no O3 record")
            continue
        directory, case, index, grant = context.where[(header["episode"], header["opportunity"])]
        lattice, entry = context.lattices[grant], context.entries[directory]
        o0, valid0 = views.o0_view(lattice, entry.h(case, index), context.gain)
        o2, valid2 = views.o2_view(record)
        o3, valid3 = views.o3_view(executed, record)
        condition = conditions[by_directory[directory]["episode_id"]]
        both = valid0 & valid2 & valid3
        for key in (f"snr={condition['snr_db']}", f"clutter={condition['clutter']}", "all"):
            state["sums"][key].add(o0, o2, o3, both)
        key = f"{header['episode']:016x}"
        if key != held_key:
            flush()
            held, held_key = [], key
        held.append((header["absolute_slot"], np.where(valid0, o0, 0).astype(np.complex128)))
        records = {"o0": views.view_record(record, o0, valid0, views.STEPS["o0_reference"]), "o2": record,
                   "o3": views.view_record(record, o3, valid3, views.steps_of(executed))}
        for (tag, arm), stream in streams.items():
            lines[(tag, arm)] += stream.push(records[arm])
    flush()
    for (tag, arm), stream in streams.items():
        rows, _ = presence_head.samples(evaluator._Features(lines[(tag, arm)], stream), table, role, keys)
        state["rows"][(tag, arm)][role] += rows
        tally = state["statuses"][(tag, arm)]
        for line in lines[(tag, arm)]:
            if line["status"] == "insufficient_history" or line["window"] is None:
                continue
            known = lookup.get(line["window"]["episode"])
            tally[(line["status"], None if known is None else known["label"])] += 1


def part_b(cell_dir, table, samples, budget, say, max_runs=None):
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator
    from ocudu_cuda_isac.episodes import presence_head
    from ocudu_cuda_isac.episodes import stage_views as views
    from ocudu_cuda_isac.evaluation import domain_matrix as dm
    from ocudu_cuda_isac.sensing import features, presence

    base = read_json(cell_dir / "specs" / "delay_doppler-o2.json")
    specs = sweep_specs(base, features)
    state = {"sums": defaultdict(Sums), "motion": {0: [], 1: []}, "problems": [],
             "rows": defaultdict(lambda: {role: [] for role in ROLES}), "statuses": defaultdict(lambda: defaultdict(int))}
    captures = sorted(path.parent for path in (cell_dir / "records").glob("*/capture.json"))
    if max_runs:
        chosen = []
        for role in ROLES:
            chosen += [path for path in captures if path.name.startswith(role)][:max_runs]
        captures = chosen
    say(f"B. {len(captures)} kept captures under {cell_dir / 'records'}")
    begun = time.monotonic()
    for where in captures:
        role = read_json(where / "capture.json")["role"]
        context, archives, keys = open_run(where)
        try:
            scan_run(where.name, role, context, archives, keys, table, specs, state,
                     (views, features, presence_head, evaluator))
        finally:
            context.close()
        say(f"  {where.name}: {len(archives['o2'].records)} opportunities read, {time.monotonic() - begun:.0f} s so far")
    return reduce_b(state, specs, table, samples, budget, say, (features, presence, dm))


def reduce_b(state, specs, table, samples, budget, say, modules):
    features, presence, dm = modules
    conditions = conditions_of(table)
    found = {"problems": state["problems"]}

    say("B1. The stages against o0_reference on the pilot support (power ratios in dB; gain = best complex factor)")
    found["fidelity"] = {key: value.facts() for key, value in sorted(state["sums"].items())}
    for key, item in found["fidelity"].items():
        if "o2_gain" not in item:
            continue
        say(f"  {key:26s} {item['opportunities']:6d} opp.  o2: error {db(item['o2_error_over_reference'])} dB, gain "
            f"{20 * math.log10(item['o2_gain']['magnitude']):+.3f} dB {item['o2_gain']['phase_deg']:+.2f} deg | "
            f"o3: error {db(item['o3_error_over_reference'])} dB, gain "
            f"{20 * math.log10(item['o3_gain']['magnitude']):+.3f} dB {item['o3_gain']['phase_deg']:+.2f} deg, after gain "
            f"{db(item['o3_error_after_gain'])} dB | o3 - o2: {db(item['o3_minus_o2_over_reference'])} dB")
    found["motion"] = {}
    for label, name in ((1, "target-present"), (0, "target-absent")):
        items = state["motion"][label]
        inside, across = [item["inside"] for item in items], [item["across"] for item in items]
        found["motion"][name] = {"members": len(items), "inside_one_period": spread(inside),
                                 "across_the_periods_of_an_entry": spread(across)}
        if items:
            say(f"  o0_reference, {name}, {len(items)} members: the share of the channel power that moves inside one "
                f"period is {db(sorted(inside)[len(inside) // 2])} dB in the median ({db(min(inside))} to "
                f"{db(max(inside))}), and across the periods of an entry {db(sorted(across)[len(across) // 2])} dB "
                f"({db(min(across))} to {db(max(across))})")

    say("B2. The delay-Doppler branch by window, with the accepted stream and the accepted fit of the linear head")
    say("    as-built = one period, no static removal (the job). pN-mean = N periods, window mean removed, every")
    say("    DM-RS symbol of the three uplink slots. p8-s34 = the window of Sprint 3.4: slot 7, first symbol, FFT.")
    job_rows = samples["delay_doppler"]
    found["as_built_reproduced"] = {}
    for arm in SCANNED:
        mine = {row["window"]: row for role in ROLES for row in state["rows"][("as-built", arm)][role]}
        theirs = {name: row for role in ROLES for name, row in job_rows[arm][role].items()}
        common = [name for name in mine if name in theirs]
        same = sum(mine[name]["values"] == theirs[name]["values"] and mine[name]["label"] == theirs[name]["label"]
                   for name in common)
        found["as_built_reproduced"][arm] = {"mine": len(mine), "of_the_job": len(theirs), "identical": same}
        say(f"  self-check {arm}: {same} of {len(mine)} windows formed here have the vector and the label that the job "
            f"wrote ({len(theirs)} in the job)")
    patterns = budget["columns"]
    found["sweep"] = {}
    heads = {}
    for tag in specs:
        for arm in ("o2", "o3", "o0"):  # the head of o2 first: it reads the reference stage where no fit is possible
            rows = state["rows"][(tag, arm)]
            statuses = {f"{status}/{'present' if label == 1 else 'absent' if label == 0 else 'unknown'}": count
                        for (status, label), count in sorted(state["statuses"][(tag, arm)].items(), key=str)}
            item = {"statuses": statuses}
            found["sweep"][f"{tag}/{arm}"] = item
            training, validation = rows["training"], rows["validation"]
            counts = {role: (sum(row["label"] for row in rows[role]), sum(1 - row["label"] for row in rows[role]))
                      for role in ROLES}
            item["windows"] = {role: {"present": counts[role][0], "absent": counts[role][1]} for role in ROLES}
            if min(counts["training"]) < 2 or min(counts["validation"]) < 5:
                head = heads.get((tag, "o2"))
                text = f"  {tag:9s} {arm}: no fit: windows with a vector " \
                       f"training {counts['training'][0]}+/{counts['training'][1]}-, " \
                       f"validation {counts['validation'][0]}+/{counts['validation'][1]}-; statuses {statuses}"
                if head is not None and validation:
                    vector, columns, normalizer, weights, bias, level = head
                    try:
                        logits = presence.logits_of(validation, vector, columns, normalizer, weights, bias)
                        present = [value for value, row in zip(logits, validation) if row["label"] == 1]
                        absent = [value for value, row in zip(logits, validation) if row["label"] == 0]
                        item["with_the_head_of_o2"] = {"present_above": sum(value > level for value in present),
                                                       "present": len(present),
                                                       "absent_above": sum(value > level for value in absent),
                                                       "absent": len(absent)}
                        text += f"; with the head and the threshold of o2: {item['with_the_head_of_o2']}"
                    except presence.PresenceError as error:
                        text += f"; the head of o2 does not read it: {error}"
                say(text)
                continue
            vector = training[0]["names"]
            columns = presence.select_columns(vector, patterns)
            normalizer = presence.fit_normalizer(training, vector, columns)
            weights, bias, history = presence.fit_head(training, vector, columns, normalizer, budget["l2"],
                                                       budget["max_iterations"], 1)
            logits = {role: presence.logits_of(rows[role], vector, columns, normalizer, weights, bias) for role in ROLES}
            flags = {role: [row["label"] for row in rows[role]] for role in ROLES}
            point = dm.target_of(counts["validation"][1])
            level = dm.threshold_of(logits["validation"], flags["validation"], point["resolved_target"])
            heads[(tag, arm)] = (vector, columns, normalizer, weights, bias, level["logit"])
            by_level = defaultdict(lambda: [0, 0, 0, 0])
            for row, logit in zip(validation, logits["validation"]):
                cell = by_level[conditions[row["pair"]]["snr_db"]]
                cell[1 if row["label"] else 3] += 1
                cell[0 if row["label"] else 2] += logit > level["logit"]
            place = vector.index("peak_to_median_db")
            ratio = {name: spread([row["values"][place] for row in validation if row["label"] == label])
                     for label, name in ((1, "present"), (0, "absent"))}
            detected = sum(cell[0] for cell in by_level.values())
            item.update(target=point["resolved_target"], ranked_at_target=point["ranked_at_target"],
                        threshold=level, auc={role: auc(logits[role], flags[role]) for role in ROLES},
                        detected=detected, alerts=sum(cell[2] for cell in by_level.values()),
                        by_snr={str(key): value for key, value in sorted(by_level.items(), key=str)},
                        peak_to_median_db=ratio, weights=dict(zip(columns, weights)), bias=bias,
                        loss=[history["initial_loss"], history["final_loss"]],
                        constant_columns=normalizer["constant"])
            levels = sorted(by_level, key=lambda value: (value is None, value))
            say(f"  {tag:9s} {arm}: auc training {fmt(item['auc']['training'])}, validation "
                f"{fmt(item['auc']['validation'])}; at {point['resolved_target']:.4f} on {counts['validation'][1]} "
                f"negatives: detected {detected} of {counts['validation'][0]}, alerts {item['alerts']}; by noise level "
                + " ".join(f"{by_level[key][0]}/{by_level[key][1]}" for key in levels)
                + f"; peak over median present {ratio['present']['min']:.1f}/{ratio['present']['median']:.1f}/"
                  f"{ratio['present']['max']:.1f} dB, absent {ratio['absent']['min']:.1f}/{ratio['absent']['median']:.1f}/"
                  f"{ratio['absent']['max']:.1f} dB (min/median/max)")
    return found


# ---------------------------------------------------------------- the tool
def find_job(root):
    found = []
    for path in sorted((root / "results" / "runs").glob("i06-matrix-*/job.json")):
        try:
            job = read_json(path)
        except (OSError, ValueError):
            continue
        if job.get("plan", {}).get("mode") == "matrix":
            found.append((path.stat().st_mtime, path.parent))
    if not found:
        raise SystemExit("i06_diag: no job of the stage matrix under results/runs. Name one with --job")
    return max(found)[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="the checkout (default: the current directory)")
    parser.add_argument("--job", type=Path, help="the job directory (default: the newest job of the matrix)")
    parser.add_argument("--cell", action="append", help="only this cell (repeatable)")
    parser.add_argument("--skip-archives", action="store_true", help="part A alone")
    parser.add_argument("--max-runs", type=int, help="part B on the first N captures of each group: a quick look")
    parser.add_argument("--out", type=Path, help="the directory to write (default: results/runs/i06-diag-<utc>)")
    args = parser.parse_args(argv)
    root = args.repo.resolve()
    if not (root / "src" / "ocudu_cuda_isac").is_dir():
        raise SystemExit(f"i06_diag: {root} is not the checkout. Run from it, or name it with --repo")
    sys.path.insert(0, str(root / "src"))
    job = (args.job or find_job(root)).resolve()
    record = read_json(job / "job.json")
    plan = record["plan"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or root / "results" / "runs" / f"i06-diag-{stamp}"
    if out.exists():
        raise SystemExit(f"i06_diag: {out} already exists")
    say = Report()
    say(f"i06_diag v2: job {job.name}, plan {plan['sha256'][:16]}, mode {plan['mode']}, commit of the job "
        f"{str(record.get('commit'))[:12]}, {stamp}")
    budget = plan["budget"]["delay_doppler"]
    result = {"schema": "i06-diag/v2", "job": str(job), "plan_sha256": plan["sha256"], "utc": stamp, "cells": {},
              "graded": False}
    status = 0
    for cell in plan["cells"]:
        if args.cell and cell not in args.cell:
            continue
        cell_dir = job / cell
        say("")
        say(f"===== {cell}")
        made = result["cells"][cell] = {}
        try:
            made["a"], table, samples = part_a(cell_dir, budget["columns"], say)
        except Exception:  # noqa: BLE001 - a diagnostic reports what stopped it and goes on
            status = 1
            made["a_problem"] = traceback.format_exc()
            say("PART A STOPPED:\n" + made["a_problem"])
            continue
        if args.skip_archives:
            continue
        try:
            made["b"] = part_b(cell_dir, table, samples, budget, say, args.max_runs)
        except Exception:  # noqa: BLE001
            status = 1
            made["b_problem"] = traceback.format_exc()
            say("PART B STOPPED:\n" + made["b_problem"])
    out.mkdir(parents=True)
    (out / "diag.txt").write_text("\n".join(say.lines) + "\n", encoding="ascii", errors="replace")
    (out / "diag.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str) + "\n", encoding="ascii")
    print(f"i06_diag: wrote {out / 'diag.txt'} and diag.json" + ("" if status == 0 else "; a part stopped, see above"))
    return status


if __name__ == "__main__":
    sys.exit(main())
