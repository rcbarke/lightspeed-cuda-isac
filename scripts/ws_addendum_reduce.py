#!/usr/bin/env python3
"""The reduction of the addendum to protocol W version 1 (implementation index I-20, selector study_metrics).

This tool launches nothing: no unit, no receiver, no SDK and no GPU client, and it takes no lock.
It reads what the two units of the addendum left below results/infocom_ws/a1, the dataset of
version 1 beside them, and the frozen record of the addendum, and it imports the readers of the
reduction of I-17 as they are (scripts/ws_records.py, scripts/ws_reduce.py), giving them the
results root, the unit and the cell of the addendum.

    python scripts/ws_addendum_reduce.py plan
        say what a reduction would read on this host, and write nothing
    python scripts/ws_addendum_reduce.py reduce
        metrics.json and findings.json of the addendum, under experiments/infocom_ws/addendum/
        reduction: the rows of the trained filter as the rows of F9, F13 and F14 are formed, at
        the thresholds of the paper and at a point of each filter's own, the radio side by noise
        level, the rows of F15 with their pairs, every frozen comparison with its interval, null
        and adverse beside the others, every expectation of the declared study with its verdict,
        and the question that is handed to the longer study. Run twice, it writes the same bytes
    python scripts/ws_addendum_reduce.py notes
        results/infocom_ws/a1/manuscript: every number that the text may gain, each with the file
        and the field it was read from, its denominator and its label. No sentence of the paper
    python scripts/ws_addendum_reduce.py index
        the two indexes ws-dataset/v1, of the records of the addendum and of the set of the
        suppressor, each with the list of the files and of the hashes of every archive, and the
        commands that pack them, which change no file of the tree
    python scripts/ws_addendum_reduce.py check
        both indexes against the files on this host: a file that an index does not hold, a line
        without its file, and a file that is in no archive by rule

A row of version 1 that this tool forms for a comparison is held to the value that the
reduction of record states, and a difference stops the step with both values (rule 56). No
command of this tool uploads anything. ASCII only.
"""

import argparse
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import addendum as ad  # noqa: E402
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import reduction as rd  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
import ws_addendum as tool  # noqa: E402
import ws_records as rec  # noqa: E402
import ws_reduce as red  # noqa: E402

REDUCTION_DIR = f"{tool.ADDENDUM}/reduction"
DATASET_DIR = f"{tool.ADDENDUM}/dataset"
METRICS_FILE, FINDINGS_FILE, NOTES_RECORD, INDEXES_RECORD = "metrics.json", "findings.json", "notes.json", "indexes.json"
NOTES_DIR, PACK_DIR = "manuscript", "dataset"
INDEX_FILES = {"records": "records.index.jsonl", "set": "set.index.jsonl"}
# An index that is committed is held to the limit of the remote before its first commit (rule 54): above this size
# it stays on the host and in its archive, and the tree holds its hash.
REMOTE_LIMIT = 50_000_000
# The unit of the addendum reads the set that the unit of version 1 beside it reads: the readers of the conditions of
# an episode know that unit by its name.
UNIT_AS = {ad.UNITS["I-18"]: "framework-100"}
COUNTS = ("detected", "target_present", "alerts", "target_absent")


class ReduceError(ValueError):
    """The reduction cannot be formed as asked. The message says why, with the rule."""


def dump(value):
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")
    return path


class Places:
    """Where a call reads and writes: the tree, the results, the runs and the sets, and a directory of its own where
    --into names one."""

    def __init__(self, root=ROOT, results=None, runs=None, data=None, into=None):
        self.root = Path(root)
        self.results = Path(results) if results else self.root / cp.RESULTS_ROOT
        self.runs = Path(runs) if runs else self.root / tool.RUNS
        self.data = Path(data) if data else self.root / tool.DATA_ROOT
        self.into = Path(into) if into else None
        self.stage = self.results / tool.STAGE

    def tree_out(self, name):
        return (self.into / "tree" / name) if self.into else self.root / REDUCTION_DIR / name

    def notes_out(self):
        return (self.into / NOTES_DIR) if self.into else self.stage / NOTES_DIR

    def pack_out(self):
        return (self.into / PACK_DIR) if self.into else self.stage / PACK_DIR

    def index_out(self, name):
        return (self.into / "tree" / name) if self.into else self.root / DATASET_DIR / name

    def as_arguments(self):
        return {"results": self.results, "runs": self.runs, "data": self.data}


class BothRows:
    """The rows of the dataset of version 1 and those of the unit of the addendum, found by one call."""

    def __init__(self, *held):
        self.held = held
        self.rows = [row for one in held for row in one.rows]
        self.problems = [text for one in held for text in one.problems]

    def find(self, **wanted):
        return [row for one in self.held for row in one.find(**wanted)]


class Conditions(rec.Conditions):
    """The conditions of an episode, with the unit of the addendum read as the unit of version 1 beside it."""

    def of(self, unit):
        return super().of(UNIT_AS.get(unit, unit))


class Context:
    """One run of the tool: the frozen record, the declared study, the two sets of rows and the resampling."""

    def __init__(self, places, count=None, rows=True):
        self.places, root = places, places.root
        try:
            self.record = tool.frozen_record(root)
            self.study = tool.load_study(root)
        except tool.AddendumError as error:
            raise ReduceError(f"the addendum is reduced behind its frozen record: {error}") from None
        self.lists = rec.load(root / self.record["lists"]["path"])
        held = self.study["filter"]["version_1"]
        self.site = rec.Site(root, places.results, places.runs, places.data)
        self.site.lists = dict(self.site.lists, units=[unit for unit in self.site.lists["units"]
                                                       if unit["id"] in (held["unit"], held["deepsig_unit"])])
        self.addendum = rec.Site(root, places.results, places.runs, places.data)
        self.addendum.lists = dict(self.lists, units=[unit for unit in self.lists["units"]
                                                      if unit["id"] == ad.UNITS["I-18"]])
        self.addendum.stage = places.stage
        self.addendum.units = {unit["id"]: unit for unit in self.lists["units"]}
        self.sampling = dict(self.record["decision"]["resampling_of_the_protocol"])
        if count:
            self.sampling["count"] = int(count)
        self.allowed = int(self.lists["tolerances"]["tie_windows"])
        self.conditions = Conditions(self.site)
        self.problems = []
        self.rows = BothRows(rec.Rows(self.site), rec.Rows(self.addendum)) if rows else BothRows()
        self.row_of = {row.file: row for row in self.rows.rows}
        self.problems += self.rows.problems

    def read(self):
        return dict(sorted({**self.site.read, **self.addendum.read}.items()))

    def unit_dir(self, unit):
        try:
            return self.addendum.unit_dir(unit)
        except rec.RecordError:
            return None


# ---------------------------------------------------------------- the rows of the trained filter
def seed_of(item):
    return f"seed-{item['seed']}"


def cell_of(study, name):
    held = study["filter"]
    return f"f9-{held['short']}-framework-o3-{ad.tf_short(name, held)}"


def parity_of(ctx):
    """The record of the parity of the unit of the trained filter, or None where its run has not formed it."""
    directory = ctx.unit_dir(ad.UNITS["I-18"])
    path = None if directory is None else directory / tool.PARITY_FILE
    if path is None or not path.is_file():
        return None
    return ctx.addendum.opened(path)


def filter_rows(ctx):
    """The rows of every filter at the thresholds of the paper, at a point of its own and at the carried threshold.

    A filter of version 1 is read from the dataset of version 1 and an entry of the trained
    filter from the unit of the addendum, by one call of the readers of I-17. A row at a point
    of its own names the frozen threshold of its filter and the frozen artifact of that point,
    or it is refused; an entry whose pass is not of record has no row at a point of its own.
    """
    study, frozen = ctx.study["filter"], ctx.record["filter"]
    paper, own = study["artifacts"]["version_1"], study["artifacts"]["own_point"]
    parity = parity_of(ctx)
    made = {"version_1": {}, "own_point": {}, "carried": {}, "refused": [], "deepsig": None}
    names = [(name, study["version_1"]["unit"]) for name in study["version_1"]["filters"]] \
        + [(name, ad.UNITS["I-18"]) for name in frozen["entries"]]
    for name, unit in names:
        common = dict(unit=unit, adapter="cnn", label=name, support="pilot_support")
        found = red.both_groups(ctx, arm=paper["arm"], trained_on=paper["trained_on"], **common)
        for item in found["held_out"] + found["validation"]:
            held = frozen["thresholds_of_the_paper"].get(seed_of(item))
            if held is None or float(item["threshold"]) != float(held["logit"]) or item["id"] != held["artifact"]:
                raise ReduceError(f"the row of {name} for {seed_of(item)} at the thresholds of the paper names the "
                                  f"threshold {item['threshold']!r} of {item['id']}, and the record of the addendum "
                                  f"froze {None if held is None else held['logit']!r} of "
                                  f"{None if held is None else held['artifact']}: nothing is thresholded behind the freeze")
        made["version_1"][name] = found
        if unit == ad.UNITS["I-18"]:
            problem = "the parity of the unit was not formed: python scripts/ws_addendum.py run" if parity is None \
                else parity["entries"].get(name, {"problem": "the record of the parity holds no entry of it"})["problem"]
            if problem:
                made["refused"].append({"entry": name, "points": ["own_point", "carried"], "reason": problem})
                continue
        carried = frozen["carried"].get(name) or frozen["carried_of_version_1"].get(name) or {}

        def own_threshold(row, name=name):
            return ad.frozen_threshold(ctx.record, name, f"seed-{row.get('seed')}")[0]

        def carried_threshold(row, carried=carried, name=name):
            seed = f"seed-{row.get('seed')}"
            if seed not in carried:
                raise ReduceError(f"the record of the addendum froze no carried threshold of {name} for {seed}")
            return carried[seed]["logit"]

        try:
            at_own = red.both_groups(ctx, threshold_of=own_threshold, arm=own["arm"], trained_on=own["trained_on"], **common)
            at_carried = red.both_groups(ctx, threshold_of=carried_threshold, arm=own["arm"], trained_on=own["trained_on"],
                                         **common)
        except ad.AddendumRecordError as error:
            raise ReduceError(str(error)) from None
        for item in at_own["held_out"] + at_own["validation"]:
            _, point = ad.frozen_threshold(ctx.record, name, seed_of(item))
            refusal = ad.threshold_refusal({"channel_filter": name, "seed": seed_of(item), "point": "own_point",
                                            "threshold": item["threshold"], "id": item["id"]}, ctx.record)
            if refusal or point["artifact"]["id"] != item["id"]:
                raise ReduceError(refusal or f"the row of {name} for {seed_of(item)} is that of {item['id']}, and its "
                                             f"point was frozen for {point['artifact']['id']}")
        made["own_point"][name], made["carried"][name] = at_own, at_carried
    made["deepsig"] = red.both_groups(ctx, unit=study["version_1"]["deepsig_unit"], adapter="cnn", label=None,
                                      arm=paper["arm"], trained_on=paper["trained_on"], support="pilot_support")
    return made


def held_to_record(ctx, rows):
    """The rows of version 1 that this step formed, against the reduction of record (rule 56).

    Returns what was compared. A count that differs is named with both values and stops the step.
    """
    study = ctx.study["filter"]
    path = ctx.places.root / study["version_1"]["reduction"]
    try:
        of_record = ctx.site.opened(path)["blocks"]["framework"]["cnn"]
    except (rec.RecordError, KeyError) as error:
        raise ReduceError(f"the reduction of record, {study['version_1']['reduction']}, is not read: {error}") from None
    compared, apart = [], []
    mine = {f"{short}.o3": rows["version_1"][name] for name, short in study["version_1"]["filters"].items()}
    mine["deepsig.o3"] = rows["deepsig"]
    for key, found in sorted(mine.items()):
        for group in ("held_out", "validation"):
            theirs = {item["seed"]: item for item in (of_record.get(key) or {}).get(group) or []}
            for item in found[group]:
                held = theirs.get(item["seed"])
                formed = [item[name] for name in COUNTS]
                stated = None if held is None else [held[name] for name in COUNTS]
                compared.append({"row": key, "group": group, "seed": item["seed"], "formed": formed, "of_record": stated})
                if stated is not None and formed != stated:
                    apart.append(f"{key} on {group}, seed {item['seed']}: formed {formed}, of record {stated}")
            if found[group] and not theirs:
                ctx.problems.append(f"the reduction of record holds no row {key} on {group}: the row that this step formed "
                                    "stands beside nothing")
    if apart:
        raise ReduceError("a row of version 1 that this step formed has another value than the reduction of record states "
                          f"({study['version_1']['reduction']}, as detected, target present, alerts, target absent): "
                          + "; ".join(apart[:6]) + (f"; and {len(apart) - 6} more" if len(apart) > 6 else "")
                          + ". The step stops (rule 56)")
    return {"compared": len(compared), "with_a_row_of_record": sum(item["of_record"] is not None for item in compared),
            "differ": 0, "reduction": study["version_1"]["reduction"], "rows": compared}


def mirror_rows(ctx):
    """The mirror rows of F13 and F14 under each entry, formed as the reduction of version 1 forms those of the three
    filters: stated at the thresholds of version 1 and compared by nothing."""
    mirror, unit = ctx.study["filter"]["mirror"], ad.UNITS["I-18"]
    made = {"linear": {}, "statistics": {}}
    for name in ctx.record["filter"]["entries"]:
        for arm in ("o2", "o3"):
            for key, statistic in mirror["statistics"].items():
                made["statistics"][f"{name}.{key}.{arm}"] = red.both_groups(
                    ctx, unit=unit, adapter="statistics", label=name, arm=arm, statistic=statistic)
            for tag in mirror["linear"]:
                wanted = dict(unit=unit, adapter="linear", label=name, arm=arm, window=tag, trained_on=red.STAGES[arm])
                made["linear"][f"{name}.{tag}.{arm}"] = red.both_groups(ctx, threshold_of=lambda row: row.common(), **wanted) \
                    if any(row.common() is not None for row in ctx.rows.find(**wanted)) else red.both_groups(ctx, **wanted)
    return made


def noise_levels(site, plan_path):
    """The noise level of every realization of one capture, by the key that a replay line carries: read from the
    channel plan of the capture and the manifest of each entry that it names. A level that is not read is None."""
    plan = rec.load_or_none(plan_path)
    made = {}
    for source in (plan or {}).get("sources") or []:
        try:
            path = Path(source["h"]["path"])
            path = path if path.is_absolute() else site.place(path)
            # The key that a record carries for an identifier: the leading 64 bits of its SHA-256, as 16 hex digits.
            key = hashlib.sha256(source["realization_id"].encode("ascii")).hexdigest()[:16]
            made[key] = (rec.load_or_none(path.parent / "manifest.json") or {}).get("noise", {}).get("snr_db")
        except (KeyError, TypeError, AttributeError):
            continue
    return made


def radio_of(ctx, site, unit, names, source_site, source_unit):
    """The radio side under some filters, by group and by noise level, from the lines of their replays and from the
    comparison that each capture record holds against the stored channel.

    Returns ({filter: {group: {level: facts}}}, {filter: {group: {level: {estimate: facts}}}},
    the captures that were read by group).
    """
    import trained_filter as job_tool

    cell = ctx.study["filter"]["cell"]
    try:
        records = site.job(unit) / cell / "records"
        sources = source_site.job(source_unit) / cell / "records"
    except rec.RecordError as error:
        ctx.problems.append(f"the radio side of {unit} is not read: {error}")
        return {}, {}, {}
    radio, error_of, read = {}, {}, {}
    for directory in sorted(path for path in records.iterdir() if (path / "capture.json").is_file()) \
            if records.is_dir() else []:
        capture = site.opened(directory / "capture.json")
        group = capture.get("role")
        levels = noise_levels(site, sources / directory.name / "channel-plan.json")
        read.setdefault(group, []).append({"capture": directory.name, "levels_read": sum(
            value is not None for value in levels.values()), "realizations": len(levels)})
        for name in names:
            if (directory / "replay" / name / "replay.jsonl").is_file():
                site.note(directory / "replay" / name / "replay.jsonl")
                job_tool.add_lines(radio.setdefault(name, {}).setdefault(group, {}),
                                   job_tool.replay_lines(directory / "replay" / name, levels.get))
            for pair in capture.get("pairs") or []:
                if pair.get("id") not in (f"{name}-o2", f"{name}-o3"):
                    continue
                estimate = pair["id"].rsplit("-", 1)[1]
                for level, facts in ((pair.get("fidelity") or {}).get("by") or {}).items():
                    held = error_of.setdefault(name, {}).setdefault(group, {}).setdefault(level, {}).setdefault(
                        estimate, {"elements": 0, "error_sum": 0.0, "captures": 0})
                    if facts.get("error") is not None:
                        held["elements"] += facts["elements"]
                        held["error_sum"] += facts["error"] * facts["elements"]
                        held["captures"] += 1
    for groups in radio.values():
        for by in groups.values():
            for held in by.values():
                held["post_eq_sinr_db_mean"] = held.pop("sinr_sum") / held["sinr_count"] if held["sinr_count"] else None
    for groups in error_of.values():
        for by in groups.values():
            for estimates in by.values():
                for held in estimates.values():
                    mean = held.pop("error_sum") / held["elements"] if held["elements"] else None
                    held["error"] = mean
                    held["error_db"] = None if not mean or mean <= 0 else 10.0 * math.log10(mean)
                    held["of"] = ("the error of the estimate as a share of the power of the stored channel, the mean "
                                  "over the captures of the group weighted by their elements")
    return radio, error_of, read


def filter_block(ctx):
    study, frozen = ctx.study["filter"], ctx.record["filter"]
    rows = filter_rows(ctx)
    checked = held_to_record(ctx, rows)
    v1, tukey = study["version_1"], ad.UNITS["I-18"]
    radio, error_of, captures = radio_of(ctx, ctx.addendum, tukey, list(frozen["entries"]), ctx.site, v1["deepsig_unit"])
    theirs, their_error, their_captures = radio_of(ctx, ctx.site, v1["unit"], list(v1["filters"]), ctx.site,
                                                   v1["deepsig_unit"])
    parity = parity_of(ctx)
    return {"cell": study["cell"], "default": study["default"],
            "entries": {name: {key: entry[key] for key in ("recipe", "fit", "model", "gain", "host", "epochs", "steps",
                                                           "converged", "record_sha256")}
                        for name, entry in frozen["entries"].items()},
            "version_1_filters": dict(v1["filters"]), "artifacts": study["artifacts"],
            "allowed_alerts": {name: {seed: point["threshold"]["allowed"] for seed, point in sorted(points.items())}
                               for name, points in sorted({**frozen["points_of_version_1"], **frozen["points"]}.items())},
            "version_1": rows["version_1"], "own_point": rows["own_point"], "carried": rows["carried"],
            "deepsig": rows["deepsig"], "refused": rows["refused"], "mirror": mirror_rows(ctx),
            "radio": {**theirs, **radio}, "estimate_against_stored_channel": {**their_error, **error_of},
            "captures": {"addendum": captures, "version_1": their_captures},
            "radio_states": "the transport blocks that came back, by their payload, and the SINR behind the equalizer. "
                            "No count of code blocks is formed: the two flags of the outer receiver of the pin cannot fail",
            "timed_pair": frozen["timed_pair"], "validation_of_i18": frozen["validation"],
            "parity": None if parity is None else {name: {"of_record": item["of_record"], "problem": item["problem"],
                                                          "entry": item["entry"], "windows": item["windows"]}
                                                   for name, item in parity["entries"].items()},
            "held_to_the_reduction_of_record": checked}


# ---------------------------------------------------------------- the comparisons of the trained filter
def spread_of_fits(ctx, block, point, recipe):
    """The spread of two fits of one recipe at one point: (the spread or None, how many fits have a row)."""
    fits = sorted((entry["fit"], name) for name, entry in block["entries"].items() if entry["recipe"] == recipe
                  and (block[point].get(name) or {}).get("held_out"))
    if len(fits) < 2:
        return None, len(fits)
    first, second = (sorted(block[point][name]["held_out"], key=lambda item: item["seed"]) for _, name in fits[:2])
    return ad.fits_spread(first, second), len(fits)


def filter_findings(ctx, block):
    """Every frozen comparison of the trained filter, exactly as frozen, each with its intervals and its decision."""
    study = ctx.study["filter"]
    by_cell = {cell_of(ctx.study, name): name for name in list(study["version_1"]["filters"]) + list(block["entries"])}
    cnn_spread = rec.at(rec.load_or_none(ctx.places.root / study["version_1"]["reduction"]) or {},
                        f"blocks.cnn.{study['short']}.spread_of_a_fit.detected_share")
    made = []
    for comparison in ctx.record["comparisons"]:
        if comparison["family"] != "F9":
            continue
        point = comparison["point"]
        found = {key: comparison[key] for key in ("id", "kind", "family", "row", "control", "varies", "point", "entry")}
        found.update(label=tool.LABEL, effect=None, group=ad.GROUP)
        mine_name, control_name = by_cell.get(comparison["row"]), by_cell.get(comparison["control"])
        mine = (block[point].get(mine_name) or {}).get("held_out") if mine_name else None
        theirs = block["deepsig"]["held_out"] if comparison["kind"] == 1 else \
            (block[point].get(control_name) or {}).get("held_out") if control_name else None
        refused = next((item["reason"] for item in block["refused"] if item["entry"] in (mine_name, control_name)
                        and point in item["points"]), None)
        if refused or not mine or not theirs:
            made.append(dict(found, decision="not formed", why=refused or (
                f"the unit holds no row of {comparison['row'] if not mine else comparison['control']} on held-out windows "
                f"at {point}")))
            continue
        mixed = ad.mixed_points({"id": comparison["row"], "point": point},
                                {"id": comparison["control"], "point": "version_1" if comparison["kind"] == 1 else point})
        if mixed:
            made.append(dict(found, decision="not formed", why=mixed))
            continue
        pairs = red.compare_rows(ctx, mine, theirs)
        decided = red.decide(ctx, pairs, ["cnn"], cnn_spread)
        recipes = sorted({block["entries"][name]["recipe"] for name in (mine_name, control_name) if name in block["entries"]})
        spreads = [spread_of_fits(ctx, block, point, recipe) for recipe in recipes]
        spread = None if not spreads or any(value is None for value, _ in spreads) else max(value for value, _ in spreads)
        fits = {recipe: count for recipe, (_, count) in zip(recipes, spreads)}
        differences = [pair["detected"]["difference"] for pair in pairs]
        if "filter" in comparison["fitted"] and None not in differences:
            decided = ad.claim_with_fits(decided, differences, spread, fits)
        alerts = [pair["alerts"]["difference"] for pair in pairs]
        made.append(dict(found, pairs=pairs, decision=decided["decision"], why=decided.get("why"), decided=decided,
                         spread_of_a_fit_of_the_cnn=cnn_spread, spread_of_two_fits=spread, fits=fits,
                         effect={"detected_share": rd.middle(differences), "alert_share": rd.middle(alerts),
                                 "detected_share_by_seed": differences, "alert_share_by_seed": alerts}))
    return made


# ---------------------------------------------------------------- the rows of F15
def suppressor_block(ctx):
    """The rows of F15 on the held-out entries as the unit left them, held again to their checkers."""
    frozen = ctx.record["suppressor"]
    directory = ctx.unit_dir(ad.UNITS["I-19"])
    path = None if directory is None else directory / "job" / tool.ROWS_FILE
    made = {"cell": frozen["cell"], "set": frozen["set"]["id"], "checkpoint_sha256": frozen["checkpoint"]["sha256"],
            "points": {condition: {arm: {key: item.get(key) for key in ("state", "pfa", "reason")}
                                   for arm, item in arms.items()}
                       for condition, arms in frozen["points"]["conditions"].items()},
            "validation_rows": frozen["validation_rows"], "pair_of_record": frozen["pair_of_record"],
            "rows": [], "pairs": [], "not_paired": [], "floor": None, "time_per_interval": None, "probe": frozen_probe(ctx),
            "map": None}
    if path is None or not path.is_file():
        ctx.problems.append(f"the unit {ad.UNITS['I-19']} left no rows on this host: python scripts/ws_addendum.py run")
        return made
    unit = ctx.addendum.opened(path)
    if unit.get("sha256") != ad.sha256_of({key: value for key, value in unit.items() if key != "sha256"}) \
            or unit["addendum_seal"] != ctx.record["seal"]["sha256"] \
            or unit["points_record_sha256"] != frozen["points"]["sha256"]:
        raise ReduceError(f"{ctx.addendum.shown(path)} is not the record of the unit behind this freeze: its hash, the "
                          "seal of the addendum that it names or the frozen points that it names are another")
    try:
        rows = {row["id"]: ad.check_row(row, frozen["cell"]) for row in unit["rows"]}
        for pair in unit["pairs"]:
            ad.check_pair(rows[pair["first"]], rows[pair["second"]])
    except (ad.AddendumRecordError, sp.SuppressorError, KeyError) as error:
        raise ReduceError(f"a row of {sp.FAMILY} of the unit is refused: {error}") from None
    made.update(rows=unit["rows"], pairs=unit["pairs"], not_paired=unit["not_paired"], floor=unit["floor"],
                time_per_interval=unit["time_per_interval"], entries=unit["entries"], cadence=unit["cadence"],
                map=map_block(ctx, directory, frozen))
    return made


def frozen_probe(ctx):
    """The probe of the map as the freeze bound it, or None: a diagnostic of validation entries."""
    bound = ctx.record.get("probe")
    if not bound:
        return None
    return {"group": bound["group"], "record": bound["record"], "sha256": bound["sha256"], "runs": bound["runs"],
            "separation": bound.get("separation"), "separation_with_intervals": bound.get("separation_with_intervals"),
            "not_varied": bound.get("not_varied"), "region": bound.get("region")}


def map_block(ctx, directory, frozen):
    """The map behind the network on the held-out entries, as the unit left it, with the separation that the lines
    of each run form: the area under the curve before the network and behind it, by the resampling of the protocol.

    None where the unit left no record of the map, with a problem: the expectations that are
    read from it are then not measured. The lines stay in the record of the unit.
    """
    path = directory / "job" / tool.MAP_FILE
    if not path.is_file():
        ctx.problems.append(f"the unit {ad.UNITS['I-19']} left no record of the map behind the network on this host: "
                            "python scripts/ws_addendum.py run")
        return None
    found = ctx.addendum.opened(path)
    try:
        ad.check_map(found, frozen["checkpoint"]["sha256"])
    except ad.AddendumRecordError as error:
        raise ReduceError(f"{ctx.addendum.shown(path)} is refused: {error}") from None
    if found["addendum_seal"] != ctx.record["seal"]["sha256"] or found["points_record_sha256"] != frozen["points"]["sha256"]:
        raise ReduceError(f"{ctx.addendum.shown(path)} is not the record of the map behind this freeze")
    runs = {}
    for name, run in sorted(found["runs"].items()):
        held = {key: run.get(key) for key in ("state", "reason", "flags", "intervals", "readings",
                                              "skipped_by_the_application", "detector", "strongest_cell", "network")}
        if run["state"] == "ran":
            held["separation"] = {
                condition: ad.map_separation([line for line in run["lines"] if line["condition"] == condition],
                                             ctx.sampling)
                for condition in sorted({line["condition"] for line in run["lines"]})}
        runs[name] = held
    return {"group": found["group"], "record": ctx.addendum.shown(path), "sha256": found["sha256"],
            "region": found["region"], "blank_below_db": found["blank_below_db"], "runs": runs,
            "of_the_validation_probe": found.get("of_the_validation_probe"),
            "what": "readings of the map and a statistic of it that asks nothing of a detector: no arm, no row of "
                    f"{sp.FAMILY} and no detection"}


def suppressor_findings(ctx, block):
    by_rows = {(pair["first"], pair["second"]): pair for pair in block["pairs"]}
    made = []
    for comparison in ctx.record["comparisons"]:
        if comparison["family"] != sp.FAMILY:
            continue
        pair = by_rows.get((comparison["row"], comparison["control"]))
        if comparison["state"] == "blocked" or pair is None:
            refused = [item["reason"] for item in block["not_paired"] if item["first"] == comparison["row"]]
            made.append({"id": comparison["id"], "kind": comparison["kind"], "family": comparison["family"],
                         "row": comparison["row"], "control": comparison["control"], "varies": comparison["varies"],
                         "point": comparison["point"], "entry": None, "effect": None, "label": tool.LABEL,
                         "group": ad.GROUP,
                         "decision": "blocked" if comparison["state"] == "blocked" else "not formed",
                         "why": comparison["reason"] or (refused[0] if refused else
                                                         "the unit left no pair of these rows on held-out entries")})
            continue
        found = ad.pair_finding(comparison, pair, ctx.sampling)
        made.append(dict(found, entry=None, group=ad.GROUP,
                         effect={"detected_share": found["detected"]["difference"],
                                 "alert_share": found["alerts"]["difference"]}))
    return made


# ---------------------------------------------------------------- the reduction
def reduce(ctx):
    """metrics and findings of the addendum, as two records. Nothing of a clock or a host is in them."""
    block = filter_block(ctx)
    suppressor = suppressor_block(ctx)
    metrics = {"schema": ad.METRICS_SCHEMA, "index": ad.INDEX, "selector": ad.SELECTOR, "label": tool.LABEL,
               "group": ad.GROUP, "graded": False, "protocol_seal": ctx.record["protocol_seal"],
               "addendum_seal": ctx.record["seal"]["sha256"], "resampling": ctx.sampling,
               "filter": block, "suppressor": suppressor}
    comparisons = filter_findings(ctx, block) + suppressor_findings(ctx, suppressor)
    order = {item["id"]: number for number, item in enumerate(ctx.record["comparisons"])}
    comparisons.sort(key=lambda item: order[item["id"]])
    if [item["id"] for item in comparisons] != [item["id"] for item in ctx.record["comparisons"]]:
        raise ReduceError("the comparisons that were stated are not those that the record of the addendum froze")
    expectations = ad.expectations_of(ctx.study, metrics, comparisons)
    question = ad.carried_forward(ctx.study, metrics, expectations)
    metrics.update(problems=sorted(set(ctx.problems)), read=ctx.read())
    counts = {}
    for item in comparisons:
        counts[item["decision"]] = counts.get(item["decision"], 0) + 1
    findings = {"schema": ad.FINDINGS_SCHEMA, "index": ad.INDEX, "selector": ad.SELECTOR, "label": tool.LABEL,
                "group": ad.GROUP, "graded": False, "protocol_seal": ctx.record["protocol_seal"],
                "addendum_seal": ctx.record["seal"]["sha256"], "metrics_sha256": red.text_sha256(dump(metrics)),
                "decision": ctx.record["decision"], "comparisons": comparisons, "decisions": dict(sorted(counts.items())),
                "expectations": expectations,
                "verdicts": {item["id"]: item["verdict"] for item in expectations}, "question": question,
                "blocked": ctx.record["blocked"],
                "states": "every frozen comparison, null and adverse beside the others. None of them is a claim that a "
                          "learned stage is better or worse than a classical one: each is a stage of another party, "
                          "run as released"}
    return metrics, findings


def cmd_reduce(ctx, args, say):
    metrics, findings = reduce(ctx)
    for name, value in ((METRICS_FILE, metrics), (FINDINGS_FILE, findings)):
        write_text(ctx.places.tree_out(name), dump(value))
    say(f"ws_addendum_reduce: wrote {ctx.addendum.shown(ctx.places.tree_out(METRICS_FILE))} and {FINDINGS_FILE}: "
        f"{len(findings['comparisons'])} comparisons ("
        + ", ".join(f"{count} {name}" for name, count in findings["decisions"].items()) + "), "
        + ", ".join(f"{item['id']} {item['verdict']}" for item in findings["expectations"]))
    for text in metrics["problems"]:
        say(f"  NOTE: {cp.printable(text, 400)}")
    return 0


# ---------------------------------------------------------------- the notes for the manuscript
def spread_text(stats, name, of):
    if not stats:
        return "no row"
    values = sorted(item[name] for item in stats)
    total = stats[0][of]
    return (f"{values[(len(values) - 1) // 2]} of {total}" if values[0] == values[-1] else
            f"{values[(len(values) - 1) // 2]} of {total} ({values[0]} to {values[-1]})")


def numbers_of(metrics, findings):
    """Every number that the text may gain: its key, its value, its denominator, its label and where it was read."""
    made = []

    def put(key, value, of, file, field, group=ad.GROUP, note=None):
        made.append({"key": key, "value": value, "of": of, "label": tool.LABEL, "group": group, "file": file,
                     "field": field, "note": note})

    block = metrics["filter"]
    tree = f"{REDUCTION_DIR}/{METRICS_FILE}"
    for point in ("version_1", "own_point", "carried"):
        for name, groups in sorted(block[point].items()):
            for item in groups["held_out"]:
                seed = seed_of(item)
                where = f"filter.{point}.{name}.held_out[{seed}]"
                put(f"filter.{name}.{point}.{seed}.detected", item["detected"], item["target_present"], item["file"],
                    f"{where}.detected")
                put(f"filter.{name}.{point}.{seed}.alerts", item["alerts"], item["target_absent"], item["file"],
                    f"{where}.alerts")
                put(f"filter.{name}.{point}.{seed}.auc", item["area_under_curve"], None, item["file"],
                    f"{where}.area_under_curve")
    for name, groups in sorted(block["radio"].items()):
        for level, held in sorted((groups.get("held_out") or {}).items()):
            put(f"filter.{name}.radio.{level}.decoded", held["decoded"], held["grids"], tree,
                f"filter.radio.{name}.held_out.{level}.decoded")
            put(f"filter.{name}.radio.{level}.sinr_db", held["post_eq_sinr_db_mean"], held["sinr_count"], tree,
                f"filter.radio.{name}.held_out.{level}.post_eq_sinr_db_mean")
    for name, groups in sorted(block["estimate_against_stored_channel"].items()):
        for level, estimates in sorted((groups.get("held_out") or {}).items()):
            for estimate, held in sorted(estimates.items()):
                put(f"filter.{name}.error_db.{estimate}.{level}", held["error_db"], held["elements"], tree,
                    f"filter.estimate_against_stored_channel.{name}.held_out.{level}.{estimate}.error_db")
    pair = block["timed_pair"]
    if pair.get("status") == "executed":
        for mode, row in sorted(pair["modes"].items()):
            for key in ("control_median_us", "entry_median_us", "added_median_us"):
                put(f"filter.timed.{mode}.{key}", row[key], min(row["samples"]), tool.RECORD_FILE,
                    f"filter.timed_pair.modes.{mode}.{key}", group="build acceptance of I-18",
                    note="one session, no slot timing of the Framework, against no deadline")
    for row in metrics["suppressor"]["rows"]:
        if row["state"] != "decided":
            continue
        present, absent = row["detection"]["target_present"], row["detection"]["target_absent"]
        put(f"suppressor.{row['id']}.detected", present["detected"], present["of"], tree, f"suppressor.rows[{row['id']}]")
        put(f"suppressor.{row['id']}.alerts", absent["alerts"], absent["of"], tree, f"suppressor.rows[{row['id']}]")
    for name, run in sorted(((metrics["suppressor"].get("map") or {}).get("runs") or {}).items()):
        if run["state"] != "ran":
            continue
        where, note = f"suppressor.map.runs.{name}", "a reading of the map behind the network: no row and no detection"
        for reading, count in sorted(run["readings"].items()):
            put(f"suppressor.map.{name}.{reading}", count, run["intervals"], tree, f"{where}.readings.{reading}", note=note)
        for condition, part in sorted(run["separation"].items()):
            for key in ("before_the_network", "behind_the_network"):
                put(f"suppressor.map.{name}.{condition}.auc.{key}", part[key]["area_under_curve"],
                    part[key]["target_present"] + part[key]["target_absent"], tree,
                    f"{where}.separation.{condition}.{key}.area_under_curve",
                    note="a statistic of the map with no detector: no detection")
            put(f"suppressor.map.{name}.{condition}.auc.behind_minus_before", part["behind_minus_before"]["difference"],
                part["behind_minus_before"]["entries"], tree,
                f"{where}.separation.{condition}.behind_minus_before.difference", note=f"decision: {part['decision']}")
    for item in findings["comparisons"]:
        if item.get("effect"):
            put(f"comparison.{item['id']}.detected_share", item["effect"]["detected_share"], None,
                f"{REDUCTION_DIR}/{FINDINGS_FILE}", f"comparisons[{item['id']}].effect.detected_share",
                note=f"decision: {item['decision']}")
    return made


def table(head, lines):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(cell) for cell in line) + " |"
                                                                        for line in lines]


def shown(value, places=4):
    if value is None:
        return "-"
    return f"{value:.{places}f}" if isinstance(value, float) else str(value)


def interval_text(found):
    if not found or found.get("difference") is None:
        return "-"
    interval = found.get("interval")
    return f"{found['difference']:+.4f}" + ("" if not interval else f" [{interval[0]:+.4f}, {interval[1]:+.4f}]")


def area_text(found):
    if not found or found.get("area_under_curve") is None:
        return "-"
    interval = found.get("interval")
    return f"{found['area_under_curve']:.4f}" + ("" if not interval else f" [{interval[0]:.4f}, {interval[1]:.4f}]")


def notes_text(metrics, findings):
    """The notes as one page: tables of what the reduction formed, and no sentence of the paper."""
    block, suppressor = metrics["filter"], metrics["suppressor"]
    lines = ["# Notes for the manuscript: what the addendum gives the text", "",
             f"Formed by `scripts/ws_addendum_reduce.py` from the two units of the addendum, behind the frozen record "
             f"`{tool.RECORD_FILE}` with the seal `{metrics['addendum_seal'][:16]}`, which stands behind the seal "
             f"`{metrics['protocol_seal'][:16]}` of protocol W version 1. Every row is of the group `{ad.GROUP}` and "
             f"carries the label `{tool.LABEL}`: it is stated, and it grades no claim of version 1. A value in brackets "
             "is the least and the most over the three seeds of the frozen chain, and the value before it their median. "
             "`numbers.json` beside this page holds every number with the file and the field it was read from.", "",
             "## The trained channel filter: the frozen chain on the filtered estimate", "",
             "The thresholds of the paper are those of the rows of the second receiver in version 1; a point of its own "
             "is the threshold that was frozen on the validation negatives of the same filter; the carried threshold is "
             "that of the same frozen artifact on the other receiver.", ""]
    rows = []
    names = list(block["version_1_filters"]) + list(block["entries"])
    for name in names:
        for point in ("version_1", "own_point", "carried"):
            held = (block[point].get(name) or {})
            if not held.get("held_out"):
                continue
            areas = sorted(item["area_under_curve"] for item in held["held_out"] if item["area_under_curve"] is not None)
            rows.append([name, point, spread_text(held["held_out"], "detected", "target_present"),
                         spread_text(held["held_out"], "alerts", "target_absent"),
                         "-" if not areas else f"{areas[(len(areas) - 1) // 2]:.4f} ({areas[0]:.4f} to {areas[-1]:.4f})",
                         spread_text(held["validation"], "detected", "target_present"),
                         spread_text(held["validation"], "alerts", "target_absent")])
    held = block["deepsig"]
    if held["held_out"]:
        rows.append(["DeepSig-OCUDU (version 1)", "version_1", spread_text(held["held_out"], "detected", "target_present"),
                     spread_text(held["held_out"], "alerts", "target_absent"), "-",
                     spread_text(held["validation"], "detected", "target_present"),
                     spread_text(held["validation"], "alerts", "target_absent")])
    lines += table(["Filter", "Point", "Detected, held out", "Alerts, held out", "Area under the curve",
                    "Detected, validation", "Alerts, validation"], rows)
    for item in block["refused"]:
        lines += ["", f"**No row of `{item['entry']}` at {' or '.join(item['points'])}:** {item['reason']}"]
    lines += ["", "## The trained channel filter: the radio side on held-out captures, by noise level", "",
              block["radio_states"] + ".", ""]
    rows = []
    for name in names:
        for level, found in sorted((block["radio"].get(name, {}).get("held_out") or {}).items()):
            errors = (block["estimate_against_stored_channel"].get(name, {}).get("held_out") or {}).get(level) or {}
            rows.append([name, level, f"{found['decoded']} of {found['grids']}", shown(found["post_eq_sinr_db_mean"], 2),
                         shown((errors.get("o3") or {}).get("error_db"), 2), shown((errors.get("o2") or {}).get("error_db"), 2)])
    lines += table(["Filter", "Level", "Transport blocks returned", "SINR behind the equalizer, dB",
                    "Error of the filtered estimate, dB", "Error of the least squares, dB"], rows) if rows else \
        ["The lines of the replays were not on this host: no row of the radio side was formed."]
    pair = block["timed_pair"]
    lines += ["", "## The trained channel filter: the service time of the pipeline of the pin", ""]
    if pair.get("status") == "executed":
        lines += ["The timed pair of I-18, one session, read from the frozen record and measured by nothing of this "
                  "step. It is the figure of a build acceptance: no slot timing of the Framework, and read against no "
                  "deadline.", ""]
        lines += table(["Mode", f"{pair['control']}, median us", f"{pair['entry']}, median us", "Added, us", "Calls"],
                       [[mode, shown(row["control_median_us"], 1), shown(row["entry_median_us"], 1),
                         shown(row["added_median_us"], 1), " and ".join(str(count) for count in row["samples"])]
                        for mode, row in sorted(pair["modes"].items())])
    else:
        lines += [f"The timed pair is a {pair.get('status')} cell: {pair.get('reason')}"]
    lines += ["", "## The learned suppressor: the rows of F15 on held-out entries", "",
              "Each row at the operating point of its validation row: nothing was searched on a held-out entry. The "
              "validation counts of record stand beside each.", ""]
    rows = []
    for row in suppressor["rows"]:
        before = suppressor["validation_rows"].get(row["id"]) or {}
        if row["state"] != "decided":
            rows.append([row["id"], "blocked", "-", "-", "-", cp.printable(row["reason"], 160)])
            continue
        present, absent = row["detection"]["target_present"], row["detection"]["target_absent"]
        was = before.get("detection") or {}
        rows.append([row["id"], row["role"], f"{present['detected']} of {present['of']}",
                     f"{absent['alerts']} of {absent['of']}",
                     "-" if not was else f"{was['target_present']['detected']} of {was['target_present']['of']}, "
                                         f"{was['target_absent']['alerts']} of {was['target_absent']['of']} alerts",
                     str((row["operating_point"] or {}).get("pfa") or row["made_of"].get("point") or "")])
    lines += table(["Row", "Role", "Detected", "Alerts", "Validation, of record", "Point"], rows) if rows else \
        ["The unit left no row on this host."]
    probe = suppressor["probe"]
    lines += ["", "## The learned suppressor: what the detector of the pin evaluates", ""]
    if probe is None:
        lines += ["The probe of the map behind the network was not bound by the freeze: why the chain with the checkpoint "
                  "reports nothing is not established, and no cause is stated."]
    else:
        lines += [f"A diagnostic on {probe['group']} entries, run before the freeze: no arm, no row and no result.", ""]
        rows = []
        for name, run in sorted(probe["runs"].items()):
            if run["state"] != "ran":
                rows.append([name, "blocked", "-", "-", cp.printable(run["reason"], 200)])
                continue
            detector = run["detector"]
            band = detector.get("evaluated_path_m")
            rows.append([name, ", ".join(f"{count} {reading}" for reading, count in sorted(run["readings"].items()) if count),
                         "none" if band is None else f"{band[0]:.1f} to {band[1]:.1f} m of "
                         f"{detector['map_path_m'][0]:.0f} to {detector['map_path_m'][1]:.0f} m",
                         f"{run['strongest_cell']['evaluated']} of {run['strongest_cell']['of']}", ""])
        lines += table(["Run", "Readings of the decided intervals", "Path lengths that the detector evaluates",
                        "Strongest cell evaluated", "Blocked"], rows)
        lines += ["", "Not varied by the probe: " + "; ".join(probe.get("not_varied") or []) + "."]
    held = suppressor.get("map")
    lines += ["", "## The learned suppressor: the map behind the network on held-out entries", ""]
    if held is None:
        lines += ["The unit left no record of the map on this host: what the detector evaluates and what the network "
                  "leaves of a mover are stated on validation entries alone, by the probe."]
    else:
        lines += [f"The readings of the probe on the {held['group']} traces of the unit, behind the freeze, by the same "
                  "launches and rules: " + held["what"] + ".", ""]
        rows = []
        for name, run in sorted(held["runs"].items()):
            if run["state"] != "ran":
                rows.append([name, "blocked", "-", "-", cp.printable(run["reason"], 200)])
                continue
            band, reach = run["detector"].get("evaluated_path_m"), run["strongest_cell"]["path_m"]
            rows.append([name, ", ".join(f"{count} {reading}" for reading, count in sorted(run["readings"].items()) if count)
                         + f" of {run['intervals']}",
                         "none" if band is None else f"{band[0]:.1f} to {band[1]:.1f} m",
                         "-" if not reach else f"{reach[0]:.1f} to {reach[2]:.1f} m (median {reach[1]:.1f}); "
                         f"{run['strongest_cell']['evaluated']} of {run['strongest_cell']['of']} evaluated", ""])
        lines += table(["Run", "Readings of the decided intervals", "Path lengths that the detector evaluates",
                        "Strongest cell outside zero Doppler", "Blocked"], rows)
        lines += ["", "The peak of the search region over the floor of the map, with no detector: the area under the "
                  "curve between the intervals with a target and those without one, with the interval of the "
                  "resampling of the protocol over entries. It is a statistic of the map and no detection.", ""]
        rows = []
        before = (probe or {}).get("separation_with_intervals") or {}
        for group, runs in ((held["group"], {name: run.get("separation") for name, run in held["runs"].items()}),
                            ("validation, before the freeze", {name: item["separation"] for name, item in before.items()})):
            for name, found in sorted(runs.items()):
                for condition, part in sorted((found or {}).items()):
                    rows.append([group, name, condition, area_text(part["before_the_network"]),
                                 area_text(part["behind_the_network"]), interval_text(part["behind_minus_before"]),
                                 part["decision"], part["behind_minus_before"]["entries"]])
        lines += table(["Group", "Run", "Condition", "Area before the network", "Area behind the network",
                        "Behind minus before", "Decision", "Entries"], rows)
    lines += ["", "## Every frozen comparison", "",
              "The difference is the row minus its control, as a share, the median over the seeds of the frozen chain "
              "for a filter and the paired difference over entries for the released chain, with its interval.", ""]
    rows = []
    for item in findings["comparisons"]:
        effect = item.get("effect") or {}
        first = (item.get("pairs") or [None])[0]
        interval = interval_text(item.get("detected")) if item.get("detected") else (
            "-" if first is None else interval_text(first["detected"]) + " (first seed)")
        rows.append([item["id"], item["row"], item["control"], item["point"], shown(effect.get("detected_share")),
                     shown(effect.get("alert_share")), interval, item["decision"], cp.printable(item.get("why") or "", 200)])
    lines += table(["Comparison", "Row", "Control", "Point", "Detected share", "Alert share", "Interval", "Decision",
                    "Why"], rows)
    lines += ["", "## What the validation rows led to expect, against the held-out rows", "",
              "The criterion of each was declared before the freeze.", ""]
    lines += table(["Expectation", "Verdict", "Statement", "What was measured"],
                   [[item["id"], item["verdict"], item["statement"], cp.printable(item["why"], 700)]
                    for item in findings["expectations"]])
    question = findings["question"]
    carried = question["carried"]["channel_filter"]
    lines += ["", "## The question that is handed to the longer study", "", question["statement"] + ".", ""]
    lines += table(["Axis", "Starting point", "Read from", "Verdict of that expectation"],
                   [[item["axis"], item["what"], item["from"], item["verdict"]] for item in question["starting_points"]])
    lines += ["",
              "Axes: " + ", ".join(question["axes"]) + f". Carried: the channel filter {carried['control']} as the control "
              f"and {carried['trained']} as the trained one ({carried['by']}); "
              f"{question['carried']['suppressor']['by']}. Left to: {question['left_to']}.", "",
              "Not said: " + question["not_said"] + ".", ""]
    return "\n".join(lines)


def cmd_notes(ctx, args, say):
    places = ctx.places
    try:
        metrics, findings = rec.load(places.tree_out(METRICS_FILE)), rec.load(places.tree_out(FINDINGS_FILE))
    except rec.RecordError as error:
        raise ReduceError(f"the notes are formed from the reduction: {error}. Run: python "
                          "scripts/ws_addendum_reduce.py reduce") from None
    if findings["metrics_sha256"] != red.text_sha256(dump(metrics)) \
            or metrics["addendum_seal"] != ctx.record["seal"]["sha256"]:
        raise ReduceError("the findings are not those of the metrics beside them, or the reduction is of another freeze")
    texts = {"notes.md": notes_text(metrics, findings), "numbers.json": dump(numbers_of(metrics, findings))}
    out = places.notes_out()
    for name, text in texts.items():
        write_text(out / name, text)
    record = {"schema": ad.NOTES_SCHEMA, "index": ad.INDEX, "label": tool.LABEL,
              "addendum_seal": metrics["addendum_seal"], "metrics_sha256": findings["metrics_sha256"],
              "files": {name: red.text_sha256(text) for name, text in sorted(texts.items())},
              "numbers": len(json.loads(texts["numbers.json"])),
              "states": "no sentence of the paper: the paper is written outside the repository"}
    write_text(places.tree_out(NOTES_RECORD), dump(record))
    write_text(out / "manifest.json", dump(dict(record, utc=tool.utc_now(), host=platform.node())))
    say(f"ws_addendum_reduce: wrote the notes for the manuscript to {ctx.addendum.shown(out)}: notes.md and "
        f"numbers.json with {record['numbers']} numbers, each with its file, its field, its denominator and its label")
    return 0


# ---------------------------------------------------------------- the two indexes and their archives
def never_of(ctx):
    """What is in no archive: the suffixes of the declared study, and the checkpoint of the suppressor by its hash."""
    return list(ctx.study["archives"]["never"]) + [ctx.record["suppressor"]["checkpoint"]["sha256"]]


def suffixes_of(never):
    return tuple(item for item in never if not ad.HEX.match(str(item)))


def files_below(root, directory, never):
    """Every file below a directory with its size, by its path below the tree: no link is followed, and a file that
    is in no archive by its suffix is left out."""
    made = {}
    for where, folders, names in os.walk(directory, followlinks=False):
        folders[:] = sorted(name for name in folders if not os.path.islink(os.path.join(where, name)))
        for name in sorted(names):
            path = Path(where) / name
            if path.is_symlink() or name.endswith(suffixes_of(never)):
                continue
            made[tool.shown(path, root)] = path.stat().st_size
    return made


def own_prefixes(ctx):
    """Where this tool writes its own lists and indexes, below two of the declared directories: they are files of no
    index, since an index does not hold itself."""
    root = ctx.places.root
    return (tool.shown(ctx.places.pack_out(), root) + "/", tool.shown(ctx.places.index_out("x").parent, root) + "/")


def roots_of(ctx):
    """The directories of the records of the addendum on this host, each with the base name of its archive."""
    made, places = [], ctx.places
    for item in ctx.study["archives"]["roots"]:
        for head, here in ((cp.RESULTS_ROOT, places.results), (tool.RUNS, places.runs)):
            if item["path"] == head or item["path"].startswith(head + "/"):
                pattern = here / item["path"][len(head):].lstrip("/")
                break
        else:
            pattern = places.root / item["path"]
        found = sorted(path for path in pattern.parent.glob(pattern.name) if path.is_dir())
        made.append((item, found))
    return made


def archive_of_record(item, name):
    """The archive of one file of the records: that of its root, and for the stage of the addendum that of its unit."""
    parts = Path(name).parts
    if "units" in parts and parts.index("units") + 1 < len(parts) - 1 and item["archive"] == "addendum-units":
        return f"addendum-unit-{parts[parts.index('units') + 1]}"
    return item["archive"]


def records_index(ctx, say=lambda text: None):
    """The index of the records of the addendum: a ws-dataset/v1 line for every file below a declared directory."""
    never, root, lines = never_of(ctx), ctx.places.root, []
    campaign = [line for path in sorted(ctx.places.stage.glob(f"hosts/*/{cp.CAMPAIGN_FILE}")) for line in cp.read_lines(path)]
    commit = next((line["commit"] for line in reversed(campaign) if line["outcome"] == "executed"), None)
    by_unit = {unit["id"]: unit for unit in ctx.lists["units"]}
    for item, found in roots_of(ctx):
        if not found:
            say(f"  {item['archive']}: {item['path']} is not on this host, and the index holds no line of it")
        for directory in found:
            for name, size in files_below(root, directory, never).items():
                if name.startswith(own_prefixes(ctx)):
                    continue
                parts = Path(name).parts
                unit = parts[parts.index("units") + 1] if "units" in parts and item["archive"] == "addendum-units" \
                    and parts.index("units") + 1 < len(parts) - 1 else None
                keys, relative = {}, None
                if unit in by_unit and "job" in parts:
                    relative = Path(*parts[parts.index("job") + 1:]).as_posix()
                    keys = next((declared["keys"] for declared in by_unit[unit].get("records") or []
                                 if fnmatch.fnmatch(relative, declared["glob"])), {})
                group = next((role for part in Path(relative or name).parts for role in ("held_out", "validation", "training")
                              if part == role or part.startswith(role + "-") or part.startswith(role + ".")), None)
                lines.append({"schema": cp.DATASET_SCHEMA, "unit": unit, "file": name, "set": keys.get("set"),
                              "group": group, "cell": keys.get("cell"), "source": keys.get("source"),
                              "stage": keys.get("stage"), "receiver": keys.get("receiver"), "pattern": keys.get("pattern"),
                              "kind": keys.get("kind") or item["archive"], "commit": commit, "bytes": size,
                              "sha256": cp.file_sha256(root / name) if not Path(name).is_absolute() else cp.file_sha256(name),
                              "label": tool.LABEL, "archive_of": archive_of_record(item, name)})
    return sorted(lines, key=lambda line: line["file"])


def set_index(ctx):
    """The index of the set of the suppressor, whole, from its manifest: the hashes are those that its trace recorded."""
    name = ctx.record["suppressor"]["set"]["id"]
    directory = ctx.places.data / name
    manifest = rec.load(directory / "manifest.json")
    if rec.file_sha256(directory / "manifest.json") != ctx.record["suppressor"]["set"]["manifest_sha256"]:
        raise ReduceError(f"the manifest of {name} on this host is not the one that the addendum froze")
    shown_ = tool.shown(directory, ctx.places.root)
    lines = [{"schema": cp.DATASET_SCHEMA, "unit": None, "file": f"{shown_}/manifest.json", "set": name, "group": None,
              "cell": manifest.get("cell"), "source": "srs", "stage": None, "receiver": None, "pattern": None,
              "kind": "manifest of the set", "commit": None, "bytes": (directory / "manifest.json").stat().st_size,
              "sha256": rec.file_sha256(directory / "manifest.json"), "label": tool.LABEL, "trajectory": None,
              "archive_of": f"set-{name}-manifest"}]
    for row in manifest["episodes"]:
        base = {"schema": cp.DATASET_SCHEMA, "unit": None, "set": name, "group": row["group"], "cell": manifest.get("cell"),
                "source": "srs", "stage": "o0_reference", "receiver": None, "pattern": None, "commit": None,
                "label": tool.LABEL, "trajectory": row["trajectory"],
                "archive_of": f"set-{name}-{row['group']}-{row['trajectory']}"}
        entry = directory / row["directory"] / "manifest.json"
        lines.append(dict(base, file=f"{shown_}/{row['directory']}/manifest.json", kind="manifest of an entry",
                          bytes=entry.stat().st_size if entry.is_file() else 0, sha256=row["manifest_sha256"]))
        for file, held in sorted(row["files"].items()):
            if file == "manifest.json":
                continue
            lines.append(dict(base, file=f"{shown_}/{row['directory']}/{file}", kind="file of an entry",
                              bytes=held["bytes"], sha256=held["sha256"]))
    return sorted(lines, key=lambda line: line["file"])


def archives_of(ctx, lines):
    """The archives of an index, none above the size that the owner states: {archive: [lines]}, and every line with
    the name of its archive."""
    try:
        made = ad.archive_names(lines, ctx.study["archives"]["limit_bytes"], lambda line: line["archive_of"])
    except ad.AddendumRecordError as error:
        raise ReduceError(str(error)) from None
    for name, held in made.items():
        for line in held:
            line["archive"] = name
            line.pop("archive_of", None)
    return dict(sorted(made.items()))


def pack_text(ctx, indexes):
    """The commands that pack the archives, as a shell script: tar by file lists, and the lists of hashes. It reads
    the tree and writes below the directory that its first argument names."""
    out = ctx.addendum.shown(ctx.places.pack_out())
    lines = ["#!/usr/bin/env bash",
             "# The archives of the addendum: python scripts/ws_addendum_reduce.py index wrote the lists that this reads.",
             "# It changes no file of the tree and uploads nothing: what is published, under which name and licence and",
             "# when, is the owner's to decide.",
             "#   bash " + out + "/pack.sh /path/to/a/packing/directory",
             "set -euo pipefail", 'P=${1:?name a directory for the archives}', 'mkdir -p "$P"', f'L="{out}"']
    for kind, archives in indexes.items():
        lines.append(f"# {kind}: {len(archives)} archive(s)")
        for name in archives:
            lines.append(f'tar -cf "$P/{name}.tar" --files-from="$L/{name}.files" && cp "$L/{name}.sha256" "$P/" '
                         f'&& echo "{name} packed"')
        lines.append(f'cp "$L/{INDEX_FILES[kind]}" "$P/"')
    lines += ['( cd "$P" && sha256sum *.tar *.jsonl > MANIFEST.sha256 && du -ch *.tar | tail -1 )', ""]
    return "\n".join(lines)


def cmd_index(ctx, args, say):
    places, out = ctx.places, ctx.places.pack_out()
    made, record = {}, {"schema": ad.ARCHIVES_SCHEMA, "index": ad.INDEX, "label": tool.LABEL,
                        "addendum_seal": ctx.record["seal"]["sha256"],
                        "limit_bytes": ctx.study["archives"]["limit_bytes"], "remote_limit_bytes": REMOTE_LIMIT,
                        "never": never_of(ctx), "indexes": {}}
    for kind, lines in (("records", records_index(ctx, say)), ("set", set_index(ctx))):
        problems = [text for text in ad.archive_problems(lines, {line["file"]: line["bytes"] for line in lines},
                                                         never_of(ctx)) if "is in no archive" in text]
        if problems:
            raise ReduceError(f"the index of the {kind} is refused: {problems[0]}")
        archives = archives_of(ctx, lines)
        text = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)
        write_text(out / INDEX_FILES[kind], text)
        for name, held in archives.items():
            write_text(out / f"{name}.files", "".join(line["file"] + "\n" for line in held))
            write_text(out / f"{name}.sha256", "".join(f"{line['sha256']}  {line['file']}\n" for line in held))
        committed = len(text.encode("ascii")) <= REMOTE_LIMIT
        if committed:
            write_text(places.index_out(INDEX_FILES[kind]), text)
        elif places.index_out(INDEX_FILES[kind]).exists():
            places.index_out(INDEX_FILES[kind]).unlink()
        made[kind] = archives
        record["indexes"][kind] = {
            "file": INDEX_FILES[kind], "sha256": red.text_sha256(text), "lines": len(lines),
            "bytes": sum(line["bytes"] for line in lines), "index_bytes": len(text.encode("ascii")),
            "in_the_tree": committed,
            "archives": {name: {"files": len(held), "bytes": sum(line["bytes"] for line in held)}
                         for name, held in archives.items()}}
        largest = max((item["bytes"] for item in record["indexes"][kind]["archives"].values()), default=0)
        say(f"ws_addendum_reduce: {kind}: {len(lines)} files, {record['indexes'][kind]['bytes'] / 1e9:.2f} GB, in "
            f"{len(archives)} archive(s), the largest {largest / 1e9:.2f} GB; "
            + (f"the index is in the tree, {DATASET_DIR}/{INDEX_FILES[kind]}" if committed else
               f"the index holds {len(text) / 1e6:.0f} MB, more than the {REMOTE_LIMIT / 1e6:.0f} MB that the remote takes "
               "without a pointer: it stays on this host and in its archive, and the tree holds its hash (rule 54)"))
    write_text(out / "pack.sh", pack_text(ctx, made))
    write_text(places.index_out(INDEXES_RECORD), dump(record))
    say(f"ws_addendum_reduce: wrote {ctx.addendum.shown(places.index_out(INDEXES_RECORD))} and the lists of every archive "
        f"below {ctx.addendum.shown(out)}. The commands that pack them: bash {ctx.addendum.shown(out)}/pack.sh DIRECTORY. "
        "Nothing was packed or uploaded")
    return 0


def index_lines(ctx, kind):
    path = ctx.places.pack_out() / INDEX_FILES[kind]
    if not path.is_file():
        raise ReduceError(f"{ctx.addendum.shown(path)} is not there: python scripts/ws_addendum_reduce.py index")
    return [json.loads(text) for text in path.read_text(encoding="ascii").splitlines() if text.strip()]


def check_indexes(ctx):
    """Both indexes against the files on this host. Returns {kind: {"lines", "bytes", "problems"}}."""
    never, root, made = never_of(ctx), ctx.places.root, {}
    record = rec.load(ctx.places.index_out(INDEXES_RECORD))
    for kind in INDEX_FILES:
        lines = index_lines(ctx, kind)
        text = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)
        problems = []
        if red.text_sha256(text) != record["indexes"][kind]["sha256"]:
            problems.append(f"the index of the {kind} on this host is not the one whose hash the tree holds")
        files = {}
        if kind == "records":
            for _, found in roots_of(ctx):
                for directory in found:
                    files.update(files_below(root, directory, never))
            files = {name: size for name, size in files.items() if not name.startswith(own_prefixes(ctx))}
        else:
            directory = ctx.places.data / ctx.record["suppressor"]["set"]["id"]
            files = files_below(root, directory, never) if directory.is_dir() else {}
        problems += ad.archive_problems(lines, files, never)
        over = [name for name, item in record["indexes"][kind]["archives"].items()
                if item["bytes"] > record["limit_bytes"]]
        problems += [f"the archive {name} passes the size of one archive" for name in over]
        made[kind] = {"lines": len(lines), "bytes": sum(line["bytes"] for line in lines),
                      "archives": len(record["indexes"][kind]["archives"]), "problems": problems}
    return made


def cmd_check(ctx, args, say):
    found = check_indexes(ctx)
    for kind, item in found.items():
        say(f"ws_addendum_reduce: {kind}: {item['lines']} lines, {item['bytes'] / 1e9:.2f} GB, {item['archives']} "
            f"archive(s): " + ("held against the files on this host" if not item["problems"] else
                              f"{len(item['problems'])} problem(s): " + "; ".join(item["problems"][:5])))
    return 1 if any(item["problems"] for item in found.values()) else 0


def cmd_plan(ctx, args, say):
    record, places = ctx.record, ctx.places
    say(f"  the frozen record: {tool.RECORD_FILE} with the seal {record['seal']['sha256'][:16]}, behind "
        f"{record['protocol_seal'][:16]} of version 1; {len(record['comparisons'])} comparisons, "
        f"{len(ctx.study['expectations'])} expectations")
    for index, unit in ad.UNITS.items():
        directory = ctx.unit_dir(unit)
        say(f"  unit {unit} of {index}: " + ("not on this host" if directory is None else ctx.addendum.shown(directory)))
    for name in (ctx.study["filter"]["version_1"]["unit"], ctx.study["filter"]["version_1"]["deepsig_unit"]):
        try:
            say(f"  unit {name} of version 1: {ctx.site.shown(ctx.site.unit_dir(name))}")
        except rec.RecordError as error:
            say(f"  unit {name} of version 1: {error}")
    say(f"  writes: {tool.shown(places.tree_out(METRICS_FILE), places.root)}, {FINDINGS_FILE}, the notes below "
        f"{tool.shown(places.notes_out(), places.root)}, the indexes below {tool.shown(places.pack_out(), places.root)}")
    say("ws_addendum_reduce: the plan resolves; nothing was read of a row, launched or written")
    return 0


COMMANDS = {"plan": cmd_plan, "reduce": cmd_reduce, "notes": cmd_notes, "index": cmd_index, "check": cmd_check}


def main(argv=None, root=ROOT, say=print):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", help="the results root where it is not that of the tree")
    parser.add_argument("--runs", help="the directory of the kept jobs where it is not that of the tree")
    parser.add_argument("--data", help="the directory of the sets where it is not that of the tree")
    parser.add_argument("--into", help="write below this directory and nothing into the tree")
    parser.add_argument("--count", type=int, help="resamples, where a check asks for fewer than the protocol")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        commands.add_parser(name)
    args = parser.parse_args(argv)
    try:
        ctx = Context(Places(root, args.results, args.runs, args.data, args.into), args.count,
                      rows=args.command == "reduce")
        return COMMANDS[args.command](ctx, args, say)
    except (ReduceError, tool.AddendumError, ad.AddendumRecordError, rec.RecordError, rd.ReductionError,
            cp.CampaignError, OSError) as error:
        print(f"ws_addendum_reduce: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
