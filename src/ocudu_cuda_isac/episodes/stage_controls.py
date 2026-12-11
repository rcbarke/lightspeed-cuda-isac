"""The evaluator of the controls of the stage matrix (implementation index I-06.5, selector domain_matrix).

What stands between the job that I-06 kept and the rows of
ocudu_cuda_isac.evaluation.stage_controls:

  specs      the windows of the family F13 at a cell, from the specification that the job of
             I-06 used for its delay-Doppler chain: 1, 2, 4 and 8 TDD periods without overlap on
             every DM-RS symbol of the uplink slots, with the window mean removed and the Doppler
             step at the actual sample times, and the window of the demonstration
  scan       every record of one kept capture, once: its four stages on the pilot support; the
             windows of I-06 formed again as that step built them; the windows of every entry;
             the error and the best complex factor of two stages against the stored channel; and
             the share of the stored channel that moves
  oracle     on the stored channel nothing is fitted: a window with moving power is counted, and
             a window without any gives no vector and is counted as quiet, never as missing
  control    the statistics of ocudu_cuda_isac.sensing.template_control on the window tensors of
             the CNN, with the templates of the target-absent training windows
  position   the position of a frozen model of the CNN per window and, for the last window of
             each entry, after the smoothing of its artifact, beside two predictors that know
             nothing

The streams, the sample sets, the fit and the scoring are those of the accepted modules, called
and not copied. Evaluator only: this module reads labels, positions and the stored channel. It
needs NumPy and, for the position, PyTorch on the CPU.
"""

import json
import math

import numpy as np

from ..evaluation import stage_controls as sc
from ..sensing import cusense, features
from ..sensing import template_control as control
from . import domain_matrix as evaluator
from . import presence_head
from . import stage_views as views

ARMS = ("o0", "o1", "o2", "o3")
STAGE_OF = {arm: sc.ARM_STAGE[arm] for arm in ARMS}
# The answer of the accepted stream for a window whose cube holds nothing behind its window mean. A unit case
# pushes a static cube through the stream and holds this text against its answer.
QUIET_REASON = "the view holds no finite power outside the static column"


class StageControlsError(ValueError):
    """The controls cannot be formed from what a job left. The message says why."""


# ---------------------------------------------------------------- the windows of F13
def window_spec(base, tag, window, static, arm, short):
    """The specification of one entry of F13 on one arm, from the specification that I-06 used on that arm."""
    slots, rows = base["sequence"]["slots_in_period"], base["sequence"]["reference_symbols"]
    spec = json.loads(json.dumps(base))
    spec["spec_id"] = f"ws-{short}-dd-{tag}-{arm}"
    spec["sequence"] = {"slots_in_period": list(slots if window["slots"] == "every" else slots[:1]),
                        "reference_symbols": list(rows if window["reference_symbols"] == "every" else rows[:1])}
    spec["window"] = dict(base["window"], periods=window["periods"], hop_periods=window["periods"])
    spec["steps"] = dict(base["steps"], static=static, doppler=window["doppler"])
    spec["view"] = dict(base["view"], doppler_grid=None if window["doppler_grid"] is None else dict(window["doppler_grid"]))
    try:
        return features.check_spec(spec)
    except features.FeaturesError as error:
        raise StageControlsError(f"the window {tag} on the arm {arm} is refused: {error}") from None


def specs_of(as_built, study, short):
    """Every specification of this step at a cell: {tag: {arm: spec}}. as_built is {arm: spec} of the job of I-06."""
    missing = [arm for arm in ARMS if arm not in as_built]
    if missing:
        raise StageControlsError(f"the job of {sc.SOURCE_INDEX} holds no specification of the delay-Doppler chain on {missing[0]}")
    return {tag: {arm: window_spec(as_built[arm], tag, window, study["static"], arm, short) for arm in ARMS}
            for tag, window in study["windows"].items()}


def sample_times_ms(spec, dmrs_symbols, first_slot=0):
    """The start of each sample of one window from its first sample, in ms, and the acquisition time of the window.

    dmrs_symbols are the DM-RS symbols of a slot, as the cell profile places them. The
    acquisition time runs from the first sample to the end of the useful part of the last. A
    row states the time that the records of its windows carry: this is the same figure from the
    numerology alone, for a plan and for a unit case.
    """
    scs, period = spec["radio"]["scs_khz"], spec["radio"]["period_slots"]
    symbols = list(dmrs_symbols)
    times = []
    for index in range(spec["window"]["periods"]):
        for slot in spec["sequence"]["slots_in_period"]:
            for row in spec["sequence"]["reference_symbols"]:
                times.append(features.symbol_time_tc(scs, first_slot + index * period + slot, symbols[row]))
    useful = features.estimator.useful_tc(scs)
    scale = 1000.0 / features.TC_PER_SECOND
    return [(value - times[0]) * scale for value in times], (times[-1] + useful - times[0]) * scale


# ---------------------------------------------------------------- one kept capture
class Sums:
    """Running sums of one group of opportunities: the error and the best complex factor of two stages against the reference."""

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
            return {"opportunities": self.count, "elements": self.elements}
        made = {"opportunities": self.count, "elements": self.elements}
        for name, power, error, cross in (("o2_pilot_ls", self.power2, self.error2, self.cross2),
                                          ("o3_executed", self.power3, self.error3, self.cross3)):
            factor = cross / self.reference
            made[name] = {"error_over_reference": error / self.reference, "error_db": decibel(error / self.reference),
                          "power_over_reference": power / self.reference,
                          "factor": {"magnitude": abs(factor), "db": 2.0 * decibel(abs(factor)),
                                     "phase_deg": math.degrees(math.atan2(factor.imag, factor.real))},
                          # What is left of a stage once its best complex factor onto the reference is taken out.
                          "error_after_factor": max(power / self.reference - abs(factor) ** 2, 0.0)}
        made["o3_minus_o2"] = {"over_reference": self.error32 / self.reference, "db": decibel(self.error32 / self.reference)}
        return made


def decibel(value):
    return None if not value > 0 else 10.0 * math.log10(value)


def spread(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {"count": len(values), "least": values[0], "median": values[len(values) // 2], "most": values[-1],
            "median_db": decibel(values[len(values) // 2]), "least_db": decibel(values[0]), "most_db": decibel(values[-1])}


def motion_of(held, period_slots):
    """How much of the stored channel of one member moves: inside a period, and across its periods.

    held is [(absolute slot, values [rx, symbol, pilot])] of one member. The share is the power
    of the channel that is not its mean over time, over its whole power.
    """
    total = float(sum((np.abs(values) ** 2).sum() for _, values in held))
    if not total > 0:
        return None
    periods = {}
    for slot, values in held:
        periods.setdefault(slot // period_slots, []).append(values)
    inside = 0.0
    for values in periods.values():
        stack = np.concatenate(values, axis=1)
        inside += float((np.abs(stack - stack.mean(axis=1, keepdims=True)) ** 2).sum())
    stack = np.concatenate([values for _, values in held], axis=1)
    across = float((np.abs(stack - stack.mean(axis=1, keepdims=True)) ** 2).sum())
    return {"inside": inside / total, "across": across / total, "periods": len(periods)}


def new_state():
    """What a scan accumulates over the captures of one cell."""
    return {"sums": {}, "motion": {0: [], 1: []}, "acquisition_us": {}, "statuses": {}}


def condition_keys(condition):
    return ("all", f"snr_db={condition['snr_db']}", f"clutter={condition['clutter']}",
            f"clutter={condition['clutter']}/snr_db={condition['snr_db']}")


def scan_capture(context, archives, keys, role, table, as_built, specs, state):
    """Every record of one kept capture through the streams of the job of I-06 and of every entry of F13.

    context is a domain_matrix.Replay of the capture, archives its verified archives of O2 and
    O3, as_built {arm: spec} of the job and specs what specs_of() returned. Returns
    {"as_built": {arm: rows}, "rows": {tag: {arm: rows}}, "oracle": {tag: [window]}, "windows":
    {tag: {window: {"episode", "case", "period"}}}, "accounts": ...}. The sums of the fidelity,
    the motion of each member and the acquisition time of each entry are added to state.
    """
    lookup = presence_head.by_key(table)
    by_directory = {row["directory"]: row for row in table["episodes"]}
    conditions = sc.conditions_of(table)
    period_slots = as_built["o2"]["radio"]["period_slots"]
    built = {arm: features.Stream(as_built[arm]) for arm in ARMS}
    streams = {(tag, arm): features.Stream(spec) for tag, arms in specs.items() for arm, spec in arms.items()}
    built_lines = {arm: [] for arm in ARMS}
    lines = {key: [] for key in streams}
    by_opportunity = archives["o3"].by_opportunity
    held, held_key = [], None

    def flush():
        if held_key is not None and held:
            found = motion_of(held, period_slots)
            if found is not None:
                state["motion"][lookup[held_key]["label"]].append(found)

    for record in archives["o2"].records:
        header = record.header
        executed = by_opportunity.get(header["opportunity"])
        if executed is None:
            raise StageControlsError(f"the opportunity of the O2 record {header['sequence']} has no O3 record")
        try:
            found = context.stages(record, executed)
        except (views.StageViewError, evaluator.DomainMatrixError) as error:
            raise StageControlsError(f"the record {header['sequence']}: {error}") from None
        directory = context.where[(header["episode"], header["opportunity"])][0]
        condition = conditions[by_directory[directory]["episode_id"]]
        (o0, valid0), (o2, valid2), (o3, valid3) = found["o0_reference"], found["o2_pilot_ls"], found["o3_executed"]
        both = valid0 & valid2 & valid3
        for name in condition_keys(condition):
            state["sums"].setdefault(name, Sums()).add(o0, o2, o3, both)
        key = f"{header['episode']:016x}"
        if key != held_key:
            flush()
            held, held_key = [], key
        held.append((header["absolute_slot"], np.where(valid0, o0, 0).astype(np.complex128)))
        bits = {"o0": views.STEPS["o0_reference"], "o1": views.steps_of(record), "o3": views.steps_of(executed)}
        records = {"o2": record}
        for arm in ("o0", "o1", "o3"):
            records[arm] = views.view_record(record, *found[STAGE_OF[arm]], bits[arm])
        for arm in ARMS:
            built_lines[arm] += built[arm].push(records[arm])
        for (tag, arm), stream in streams.items():
            lines[(tag, arm)] += stream.push(records[arm])
    flush()

    def rows_of(some, stream):
        try:
            return presence_head.samples(evaluator._Features(some, stream), table, role, keys)
        except presence_head.PresenceHeadError as error:
            raise StageControlsError(f"the windows of the capture give no samples: {error}") from None

    made = {"as_built": {}, "rows": {}, "oracle": {}, "windows": {}, "accounts": {}}
    for arm in ARMS:
        made["as_built"][arm] = rows_of(built_lines[arm], built[arm])[0]
    for (tag, arm), stream in streams.items():
        rows, account = rows_of(lines[(tag, arm)], stream)
        made["rows"].setdefault(tag, {})[arm] = rows
        made["accounts"].setdefault(tag, {})[arm] = {name: account[name] for name in (
            "realizations", "with_a_window", "windows", "target_present", "target_absent")}
        tally = state["statuses"].setdefault(tag, {}).setdefault(arm, {})
        for line in lines[(tag, arm)]:
            if line["status"] != "insufficient_history" and line["window"] is not None:
                known = lookup.get(line["window"]["episode"])
                name = f"{line['status']}/{'unknown' if known is None else ('present' if known['label'] else 'absent')}"
                tally[name] = tally.get(name, 0) + 1
            if line["status"] == "ok":
                state["acquisition_us"].setdefault(tag, set()).add(round(line["time"]["acquisition_us"], 3))
    # The windows of an entry, named once, from the stream of the reference stage: it answers for every window
    # that closed, with moving power or without.
    for tag in specs:
        first, windows, oracle = {}, {}, []
        closed = [line for line in lines[(tag, "o0")] if line["window"] is not None
                  and line["status"] not in ("insufficient_history", "rejected")]
        for line in closed:
            key = line["window"]["episode"]
            first[key] = min(first.get(key, line["window"]["first_period"]), line["window"]["first_period"])
        periods = specs[tag]["o0"]["window"]["periods"]
        for line in closed:
            known = lookup.get(line["window"]["episode"])
            if known is None:
                raise StageControlsError(f"the window {line['window']['id']} belongs to no realization of the set")
            index = (line["window"]["first_period"] - first[line["window"]["episode"]]) // periods
            windows[line["window"]["id"]] = {"episode": known["pair"], "case": known["case"], "period": index}
            if line["status"] == "ok":
                answer = "moving"
            elif line["status"] == "invalid" and line["reason"] == QUIET_REASON:
                answer = sc.QUIET
            else:
                answer = f"{line['status']}: {line['reason']}"
            oracle.append({"window": line["window"]["id"], "label": known["label"], "pair": known["pair"], "answer": answer})
        made["windows"][tag], made["oracle"][tag] = windows, oracle
    return made


def compare_as_built(mine, theirs):
    """The windows of I-06 formed again against the rows that the job wrote: counts, and the first window that differs.

    mine and theirs are sample rows of one arm. A window is the same where its vector, its names
    and its label are those that the job wrote.
    """
    known = {row["window"]: row for row in theirs}
    same, first = 0, None
    for row in mine:
        other = known.get(row["window"])
        if other is not None and other["values"] == row["values"] and other["names"] == row["names"] \
                and other["label"] == row["label"] and other["pair"] == row["pair"]:
            same += 1
        elif first is None:
            first = row["window"]
    absent = sorted(set(known) - {row["window"] for row in mine})
    if first is None and absent:
        first = absent[0]
    return {"formed": len(mine), "of_the_job": len(theirs), "identical": same, "first_that_differs": first}


def oracle_counts(windows, expected):
    """What an oracle row counts: the windows with moving power and those with none, by label, with every denominator.

    windows are the answers of scan_capture() for one entry and one group, and expected
    {"present": n, "absent": m} the windows that the set holds. A target-absent window with
    moving power is an alert, a window without any is quiet, and a window that did not close or
    closed for another reason is missing.
    """
    made = {"target_present": {"of": expected["present"], "scored": 0, "detected": 0, "missed": 0, "missing": 0},
            "target_absent": {"of": expected["absent"], "scored": 0, "alerts": 0, "quiet": 0, "missing": 0},
            "area_under_curve": None, "other_answers": {}}
    for window in windows:
        side = made["target_present" if window["label"] else "target_absent"]
        if window["answer"] == "moving":
            side["scored"] += 1
            side["detected" if window["label"] else "alerts"] += 1
        elif window["answer"] == sc.QUIET:
            side["scored"] += 1
            side["missed" if window["label"] else "quiet"] += 1
        else:
            made["other_answers"][window["answer"]] = made["other_answers"].get(window["answer"], 0) + 1
    for side in (made["target_present"], made["target_absent"]):
        if side["scored"] > side["of"]:
            raise StageControlsError("more windows closed than the set holds for the group")
        side["missing"] = side["of"] - side["scored"]
    return made


def expected_windows(table, group, periods):
    """The window keys that the entries of one group hold for windows of some periods without overlap."""
    return [(table["set_id"], row["episode_id"], case, index) for row in table["episodes"] if row["group"] == group
            for case in sorted(table["labels"]) for index in range(row["periods"] // periods)]


def expected_members(table, group):
    return [(table["set_id"], row["episode_id"], case) for row in table["episodes"] if row["group"] == group
            for case in sorted(table["labels"])]


def fidelity_record(state):
    """What scan_capture() summed over a cell: the stages against the stored channel, and how much of it moves."""
    members = {}
    for label, name in ((1, "target_present"), (0, "target_absent")):
        items = state["motion"][label]
        members[name] = {"members": len(items), "inside_one_period": spread([item["inside"] for item in items]),
                         "across_the_periods_of_an_entry": spread([item["across"] for item in items])}
    return {"by": {name: sums.facts() for name, sums in sorted(state["sums"].items())}, "motion": members,
            "what": "the error and the best complex factor of o2_pilot_ls and of o3_executed against o0_reference on the "
                    "pilot support, as a share of the power of the reference; and the share of the power of the "
                    "reference that is not its mean over time, for both members of a pair"}


# ---------------------------------------------------------------- the control of the CNN
def control_of(training, validation, states, spec, bound_ns):
    """The templates of one arm and the three statistics of its validation windows.

    training and validation are the sample sets of the CNN on one arm, and states maps a pair
    of the training group to its clutter state. Returns (templates, calibration rows, delay
    record, {statistic: [score]}, [nearest template]). No state of a validation window is read.
    """
    chosen = [index for index, row in enumerate(training.rows) if row["label"] == 0]
    rows = [training.rows[index] for index in chosen]
    try:
        named = [states[row["pair"]] for row in rows]
        templates = control.fit_templates(rows, training.means[chosen], training.counts[chosen], named)
        positions = spec["support"]["subcarriers"]
        spacing = spec["support"]["subcarrier_step"] * spec["radio"]["scs_khz"] * 1000.0
        low = control.delay_bin(bound_ns, positions, spacing)
        scores, nearest = control.score(validation.means, validation.counts, templates, low)
    except (control.TemplateError, KeyError) as error:
        raise StageControlsError(f"the control of the arm is refused: {error}") from None
    delay = {"bound_ns": bound_ns, "bin": low, "bins_read": low + 1, "bin_ns": 1e9 / (positions * spacing),
             "positions": positions, "spacing_hz": spacing}
    return templates, rows, delay, scores, nearest


# ---------------------------------------------------------------- position
def predictor_errors(positions, point):
    """The error of a predictor that always answers one point, for some true positions."""
    return [math.dist(position, point) for position in positions]


def position_of(model, samples, kept, within_m):
    """The position of one frozen model on the target-present windows of a sample set.

    samples is the validation sample set of the arm the model reads, and kept the logits and
    the errors that the job of I-06 wrote for these windows, in their order. The maps are formed
    again here, on the CPU, since the job kept no map. Returns the errors per window, the errors
    of the last window of each member after the smoothing of the artifact, over the windows that
    the member holds, and how far the logits and the errors formed again lie from those kept.
    """
    members = {}
    for index, row in enumerate(samples.rows):
        if row["label"] == 1:
            members.setdefault(row["episode"], []).append((int(row["window"].rsplit("/", 1)[1]), index))
    errors, last_map, last_kalman, maps = [], [], [], []
    logit_gap, error_gap, moved = 0.0, 0.0, 0
    try:
        for key in sorted(members):
            smoother, answer, truth = model.smoother(), None, None
            for period, index in sorted(members[key]):
                row = samples.rows[index]
                scored = model.score(samples.means[index], samples.counts[index])
                error = math.dist(cusense.locate(scored["map"], model.grid)["position_m"], row["position_m"])
                errors.append(error)
                logit_gap = max(logit_gap, abs(float(scored["logit"]) - kept["logits"][index]))
                if kept["errors_m"] is not None and kept["errors_m"][index] is not None:
                    gap = abs(error - kept["errors_m"][index])
                    error_gap, moved = max(error_gap, gap), moved + (gap > 1e-9)
                answer = smoother.update((row["window"].split("/", 1)[0], key), period, scored["map"])
                truth = row["position_m"]
            if answer is not None:
                last_map.append(math.dist(answer["position_m"], truth))
                last_kalman.append(math.dist(answer["kalman_position_m"], truth))
                maps.append(answer["maps"])
    except cusense.CuSenseError as error:
        raise StageControlsError(f"the model {model.artifact.sha256[:16]} does not score these windows: {error}") from None
    return {"per_window": sc.error_facts(errors, within_m),
            "last_window_of_each_member": {
                "members": len(last_map), "maps": {"least": min(maps) if maps else None, "most": max(maps) if maps else None},
                "mean_of_the_maps": sc.error_facts(last_map, within_m),
                "mean_of_the_maps_and_kalman": sc.error_facts(last_kalman, within_m),
                "smoothing": dict(model.artifact.manifest["smoothing"])},
            "formed_again": {"windows": len(errors), "largest_logit_difference": logit_gap,
                             "largest_error_difference_m": error_gap, "errors_that_differ": int(moved)}}


def truth_positions(samples):
    """The true position of every target-present window of a sample set, and that of the last window of each member."""
    every, last = [], {}
    for row in samples.rows:
        if row["label"] == 1:
            every.append(row["position_m"])
            period = int(row["window"].rsplit("/", 1)[1])
            if row["episode"] not in last or period > last[row["episode"]][0]:
                last[row["episode"]] = (period, row["position_m"])
    return every, [position for _, position in (last[key] for key in sorted(last))]
