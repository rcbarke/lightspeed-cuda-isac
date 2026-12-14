#!/usr/bin/env python3
"""The reduction of protocol W, the findings, the figures and the claim map (workshop step I-17, selector study_metrics).

    python scripts/ws_reduce.py plan                  what the step holds in the tree, and nothing of a record
    python scripts/ws_reduce.py probe                 every reader on the records of this host: shapes, and no count
    python scripts/ws_reduce.py slot --write          the reduction, by the hash of its files, into its slot of the protocol
    python scripts/ws_reduce.py reduce --write        metrics.json, findings.json, verdicts.json, binding.json, outcomes.jsonl
    python scripts/ws_reduce.py draw --write          the five tables and Figure 2 by their recipes, with figures.json
    python scripts/ws_reduce.py notes --write         the notes for the manuscript: one directory that leaves the checkout
    python scripts/ws_reduce.py claims --write        the claim map, bound, and its hash in the protocol
    python scripts/ws_reduce.py all --write           reduce, draw, notes and claims, in that order
    python scripts/ws_reduce.py evidence --write      all of it again in a clean checkout, compared byte for byte
    python scripts/ws_reduce.py status                what of the step is written, and what is owed
    python scripts/ws_reduce.py publication           the record of the upload of the dataset against the index of the tree;
                                                      with --address URL --write it is written for the owner

The plan is docs/dev/DEVELOPMENT_INFOCOM_WS.md, the requirement docs/interfaces/WS_MANUSCRIPT.md
and the page of this tool docs/interfaces/WS_REDUCTION.md. The tool launches nothing: no
receiver, no sensor and no GPU client. It reads the dataset by its index and the timed
sessions by the record of the campaign, and it changes no file that the freeze holds by hash.

The order is held by the tool. The ledger of the manuscript, with the value of every number of
the draft, is a file of the tree that a commit holds before the first count on a held-out
entry is formed: reduce refuses a ledger that Git does not hold as it is. The reduction is
named in its slot of the protocol by the hash of its files before a number is reduced: reduce
refuses where the slot holds another hash. What is reduced twice is the same byte for byte:
no file that evidence compares holds a time, a host or a commit.

A reader that does not find a record or a field says the file and the field, and the entry
that it serves ends without a verdict and with that reason. The rest of the ledger is still
reduced, so that one run names everything that a host does not hold.

This is a tool of the study and no shared tool of the demonstration. Standard library only,
and matplotlib for the vector file of the figure. ASCII only.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import reduction as rd  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.evaluation.reduction import ReductionError  # noqa: E402
import ws_records as rec  # noqa: E402
from ws_records import RecordError  # noqa: E402

RECIPES = "figures/infocom_ws/recipes.py"
# The files of the reduction: their hashes, hashed together, name it in its slot of the protocol.
CODE = ("scripts/ws_reduce.py", "scripts/ws_records.py", "src/ocudu_cuda_isac/evaluation/reduction.py", RECIPES)
SLOT_PATH = CODE[0]
NOTES_DIR = "manuscript"
REDUCTION_DIR = "reduction"
COMPARED = (rd.METRICS_FILE, rd.FINDINGS_FILE, rd.VERDICTS_FILE, rd.BINDING_FILE, rd.FIGURES_FILE)
SEEDS = 3
DRAFT = 3       # the status of a run whose claim map stays a draft: every record is written, and the gate is not closed
TAGS = ("p1", "p2", "p4", "p8", "p8s1")
STATISTICS = {"energy": "template_energy", "nearest": "template_energy_nearest", "delay": "template_delay"}
SOURCES = ("pusch_dmrs", "srs", "pucch_dmrs", "ssb", "pdcch_dmrs", "csi_rs", "prs", "pdsch_dmrs")
FURTHER = ("pucch_dmrs", "ssb", "pdcch_dmrs", "csi_rs", "prs", "pdsch_dmrs")
POLICY_WORDS = {"mps": "MPS", "prio": "Priority", "pct": "50\\%", "slice": "Slice", "mig": "MIG"}
SPARK_ROWS = (("mps", "T1"), ("mps", "F1"), ("mps", "T4"), ("mps", "F4"), ("prio", "T1"), ("prio", "F4"), ("pct", "T1"),
              ("pct", "F4"), ("slice", "T1"), ("slice", "F4"))
STATION_ROWS = (("mps", "T1"), ("mps", "F1"), ("mps", "F4"), ("slice", "T1"), ("slice", "F4"), ("mig", "T1"), ("mig", "F1"),
                ("mig", "F4"))
COLUMNS = ("s20", "g20", "g100")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def dump(value):
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def record_text(value):
    """A record of the study that an earlier step wrote, the protocol and the claim map, as that step formats it: with
    its keys in their order, so that filling a slot changes the lines of the slot and no other."""
    return json.dumps(value, indent=2, ensure_ascii=True) + "\n"


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def code_sha256(root):
    """The hash that names the reduction: of the hashes of its files, by their names."""
    return sha256_of({name: rec.file_sha256(Path(root) / name) for name in CODE})


def git(root, *words):
    """One question to Git in a checkout: (status, what it printed). A tree without Git answers with a status.

    The large file store is not asked to fill a checkout: a clean checkout holds the pointer of
    the index, and the rebuild puts the index of the tree in its place after it has compared
    the hash that the pointer names.
    """
    try:
        made = subprocess.run(["git", "-C", str(root), *words], capture_output=True, text=True, timeout=600,
                              env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"))
    except (OSError, subprocess.SubprocessError) as error:
        return 1, f"{type(error).__name__}: {error}"
    return made.returncode, (made.stdout or made.stderr).strip()


# What a reader may meet in a record that is not what the source of its writer promised. It ends the block or the
# entry that the reader serves, with its reason, and the rest of the ledger is still reduced.
FAULTS = (RecordError, ReductionError, KeyError, TypeError, ValueError, IndexError, AttributeError, ZeroDivisionError,
          OSError)


def fault(error):
    """A fault of a reader in one line: what it is and, where it is no refusal of a record, the line that met it."""
    said = f"{type(error).__name__}: {error}"
    if isinstance(error, (RecordError, ReductionError)):
        return said
    frames = traceback.extract_tb(error.__traceback__)
    mine = [frame for frame in frames if Path(frame.filename).name in ("ws_reduce.py", "ws_records.py", "reduction.py")]
    last = (mine or frames or [None])[-1]
    return said if last is None else f"{said} (at {Path(last.filename).name}:{last.lineno}, in {last.name})"


# ---------------------------------------------------------------- what a run of the tool works with
class Context:
    """One run of the tool: the tree, the places of its records, the ledger, and what it read."""

    def __init__(self, args, say, root=ROOT):
        self.say, self.root = say, Path(root)
        self.site = rec.Site(self.root, getattr(args, "results", None), getattr(args, "runs", None),
                             getattr(args, "data", None))
        self.manuscript = self.root / rd.MANUSCRIPT_DIR
        self.into = Path(args.into) if getattr(args, "into", None) else None
        self.ledger = rec.load(self.manuscript / rd.LEDGER_FILE)
        self.ledger_facts = rd.check_ledger(self.ledger)
        self.plan = rec.load(self.manuscript / rd.PLAN_FILE)
        self.plan_facts = rd.check_plan(self.plan)
        self.published = rec.load(self.manuscript / rd.PUBLISHED_FILE)
        self.published_facts = rd.check_published(self.published, self.ledger)
        self.sampling = dict(self.site.protocol["resampling"])
        if getattr(args, "count", None):
            self.sampling["count"] = int(args.count)
        self.allowed = int(self.site.lists["tolerances"]["tie_windows"])
        self.blocks, self.block_files, self.problems = {}, {}, []
        self._rows = self._conditions = None

    # where an output of the tree is written: the manuscript directory, or the directory that --into names
    def tree_out(self, name):
        return (self.into / "tree" / name) if self.into else self.manuscript / name

    def notes_out(self):
        return (self.into / NOTES_DIR) if self.into else self.site.stage / NOTES_DIR

    def reduction_out(self):
        return (self.into / REDUCTION_DIR) if self.into else self.site.stage / REDUCTION_DIR

    @property
    def rows(self):
        if self._rows is None:
            # Every file of scores is read once, here. A reader rests on the rows that it finds, and on no other.
            followed, self.site.used = self.site.used, None
            try:
                self._rows = rec.Rows(self.site)
            finally:
                self.site.used = followed
            self.problems += self._rows.problems
        return self._rows

    @property
    def conditions(self):
        if self._conditions is None:
            self._conditions = rec.Conditions(self.site)
        return self._conditions

    def block(self, name, make):
        """A block of metrics that several entries read, formed once. A block that fails says so to each of them."""
        if name not in self.blocks:
            followed, self.site.used = self.site.used, set()
            try:
                self.blocks[name] = make(self)
            except FAULTS as error:
                self.blocks[name] = {"problem": fault(error)}
                self.problems.append(f"the block {name}: {fault(error)}")
            finally:
                self.block_files[name], self.site.used = self.site.used, followed
        if self.site.used is not None:      # whoever reads the block rests on the files that it was formed from
            self.site.used |= self.block_files[name]
        found = self.blocks[name]
        if "problem" in found:
            raise RecordError(found["problem"])
        return found


def seeds_of(rows):
    """Rows by the seed of their artifact, in the order of the seeds."""
    return sorted(rows, key=lambda row: (row.get("seed") or 0, str(row.id)))


def stat(ctx, row, threshold=None, with_interval=None):
    """What is said of one row at one threshold, with its intervals where it is a row of held-out entries."""
    conditions = ctx.conditions.of(row.unit)
    made = dict(row.metrics(threshold, conditions, ctx.allowed))
    made.update(id=row.id, seed=row.get("seed"), group=row.group, file=row.file, graded=row.graded)
    wanted = row.group == "held_out" if with_interval is None else with_interval
    if wanted:
        tallies = row.tallies(threshold)
        made["interval_detected"] = rd.share_interval(tallies, ctx.sampling, "detected")
        made["interval_alerts"] = rd.share_interval(tallies, ctx.sampling, "alerts")
    return made


def over_seeds(stats, name):
    """A quantity of some rows of one arm over their seeds: its median, least and most, and every value."""
    values = [item[name] for item in stats]
    return dict(rd.spread_of_values(values), values=values)


def one_group(ctx, group, threshold_of=None, **wanted):
    """The rows of one selection in one group, each with what is said of it, in the order of their seeds."""
    rows = seeds_of(ctx.rows.find(group=group, **wanted))
    return [stat(ctx, row, None if threshold_of is None else threshold_of(row)) for row in rows]


def both_groups(ctx, threshold_of=None, **wanted):
    return {group: one_group(ctx, group, threshold_of, **wanted) for group in ("held_out", "validation")}


def found_count(held, validation, name="detected", middle=True):
    """A number of the ledger from the rows of an arm: the median over the seeds, or the range of them."""
    def of(stats):
        if not stats:
            return None
        spread = over_seeds(stats, name)
        return spread["median"] if middle else [spread["least"], spread["most"]]
    return {"value": of(held), "validation": of(validation),
            "of": held[0]["target_present" if name == "detected" else "target_absent"] if held else None,
            "reason": None if held else "the collection holds no row of this arm on held-out entries"}


# ---------------------------------------------------------------- blocks of sensing quality
STAGES = {"o0": "o0_reference", "o1": "o1_grid", "o2": "o2_pilot_ls", "o3": "o3_executed"}


def cnn_rows(ctx, short, trained, arm, label=None, support="pilot_support"):
    unit = "framework-100" if label else f"pusch-{short}"
    return both_groups(ctx, unit=unit, adapter="cnn", label=label, arm=arm, trained_on=STAGES[trained], support=support)


def block_cnn(ctx):
    """The matrix of the CNN at both cells: trained on a stage, tested on an arm, three seeds, both groups."""
    made = {}
    for short in rec.CELLS:
        cell = {}
        for trained in STAGES:
            for arm in ("o0", "o1", "o2", "o3"):
                found = cnn_rows(ctx, short, trained, arm)
                if found["held_out"] or found["validation"]:
                    cell[f"{trained}.{arm}"] = found
        deployed = both_groups(ctx, unit=f"pusch-{short}", adapter="cnn", label=None, arm="o3-deployed",
                               support="every_subcarrier")
        if deployed["held_out"] or deployed["validation"]:
            cell["deployed"] = deployed
        if not cell:
            raise RecordError(f"the collection holds no row of the decide step cnn of pusch-{short}")
        # The spread of a fit of this chain: two fits of one seed on tensors that are equal by hash, o1 and o2.
        spreads = []
        for arm in ("o2", "o3"):
            first, second = cell.get(f"o1.{arm}", {}).get("held_out"), cell.get(f"o2.{arm}", {}).get("held_out")
            for one, two in zip(first or [], second or []):
                if one["seed"] == two["seed"] and one["target_present"]:
                    spreads.append(abs(one["detected"] - two["detected"]) / one["target_present"])
        cell["spread_of_a_fit"] = {"detected_share": max(spreads) if spreads else None, "pairs": len(spreads),
                                   "what": "the largest difference of the detected share between the fits on o1_grid and "
                                           "on o2_pilot_ls of one seed, whose tensors are equal by hash, on the arms o2 "
                                           "and o3 of the held-out entries"}
        made[short] = cell
    return made


def block_linear(ctx):
    """The delay-Doppler head at both cells: every window entry on the stage it was fitted on, at both targets."""
    made = {}
    for short in rec.CELLS:
        cell = {}
        for tag in TAGS:
            for arm in ("o1", "o2", "o3"):
                wanted = dict(unit=f"controls-{short}", adapter="linear", label=None, arm=arm, window=tag,
                              trained_on=STAGES[arm])
                rule = both_groups(ctx, **wanted)
                common = both_groups(ctx, threshold_of=lambda row: row.common(), **wanted) \
                    if any(row.common() is not None for row in ctx.rows.find(**wanted)) else None
                if rule["held_out"] or rule["validation"]:
                    cell[f"{tag}.{arm}"] = {"rule_2": rule, "common": common}
        # The window of record across its stages: fitted on one stage and read on another, for the nine pairs.
        for trained in ("o1", "o2", "o3"):
            for arm in ("o1", "o2", "o3"):
                if trained != arm:
                    found = both_groups(ctx, unit=f"controls-{short}", adapter="linear", label=None, arm=arm, window="p8",
                                        trained_on=STAGES[trained])
                    if found["held_out"] or found["validation"]:
                        cell[f"p8.{trained}-on-{arm}"] = {"rule_2": found, "common": None}
        if not cell:
            raise RecordError(f"the collection holds no row of the decide step linear of controls-{short}")
        made[short] = cell
    return made


def block_statistics(ctx):
    """The three statistics of the template control at both cells, on each of their arms."""
    made = {}
    for short in rec.CELLS:
        cell = {}
        for name, statistic in STATISTICS.items():
            for arm in ("o2", "o3", "o3-deployed"):
                found = both_groups(ctx, unit=f"controls-{short}", adapter="statistics", label=None, arm=arm,
                                    statistic=statistic)
                if found["held_out"] or found["validation"]:
                    cell[f"{name}.{arm}"] = found
        if not cell:
            raise RecordError(f"the collection holds no row of the decide step statistics of controls-{short}")
        made[short] = cell
    return made


def block_sources(ctx):
    """The frozen head of each source at both cells: PUSCH on the window of record, SRS at 8 occasions, six others."""
    made = {}
    for short in rec.CELLS:
        cell = {"pusch_dmrs": both_groups(ctx, unit=f"controls-{short}", adapter="linear", label=None, arm="o2",
                                          window="p8", trained_on=STAGES["o2"]),
                # The row of the draft, 454 and 506 of 512 with 17 alerts, is the head of 8 occasions of the sweep
                # of I-08.5 at the common target, the alert allowance of the other rows of Table II. At the target of
                # its entry the same head detects 447 and 499 with 5 alerts: another row, said beside it in the notes.
                "srs": both_groups(ctx, unit=f"baseline-{short}", adapter="linear_srs", window="i8", target="common")}
        for source in FURTHER:
            cell[source] = both_groups(ctx, unit=f"sources-{short}", adapter="linear_sources", source=source)
        made[short] = cell
    return made


def block_srs(ctx):
    """Family F4 at both cells: this project's chain and the released chain at each interval, from the baseline units."""
    made = {}
    for short, cell in rec.CELLS.items():
        unit = f"baseline-{short}"
        records = rec.baseline_records(ctx.site, unit, cell)
        conditions = ctx.conditions.of(unit)
        found = {"project": {}, "sdk": {}, "blocked": {}, "controls": {}}
        for tag in ("i4", "i8", "i16", "i32"):
            for target in ("entry", "common"):
                rows = both_groups(ctx, unit=unit, adapter="linear_srs", window=tag, target=target)
                if rows["held_out"] or rows["validation"]:
                    found["project"][f"{tag}.{target}"] = rows
        for group, (record, directory) in records.items():
            where = f"{unit} {group}"
            arms = rec.need(record, "arms", where)
            for name, arm in arms.items():
                if arm.get("state") == "decided":
                    found["sdk"].setdefault(f"i32.{name}", {})[group] = {
                        "detection": arm.get("detection"), "by_condition": arm.get("by_condition"), "pfa": arm.get("pfa")}
                else:
                    found["blocked"].setdefault(name, {})[group] = arm.get("reason")
            for tag, entry in (record.get("intervals") or {}).items():
                if entry.get("state") != "decided":
                    found["blocked"].setdefault(tag, {})[group] = entry.get("reason")
                    continue
                for target, item in (entry.get("targets") or {}).items():
                    if item is None:
                        found["blocked"].setdefault(f"{tag}.{target}", {})[group] = "the search of the kept job did not " \
                                                                                    "meet this target"
                        continue
                    lines = rec.decision_lines(ctx.site, directory, rec.need(item, "decisions.file", where))
                    tallies, partner = {}, {}
                    for line in lines:
                        tally = tallies.setdefault(line["episode_id"], [0, 0, 0, 0])
                        tally[1 if line["label"] else 3] += 1
                        if line.get("eligible") and line.get("alert"):
                            tally[0 if line["label"] else 2] += 1
                            if not line["label"]:
                                partner[(line["episode_id"], line.get("first_occasion"))] = True
                    detected_with_partner = sum(1 for line in lines if line["label"] and line.get("eligible")
                                                and line.get("alert")
                                                and partner.get((line["episode_id"], line.get("first_occasion"))))
                    found["sdk"].setdefault(f"{tag}.{target}", {})[group] = {
                        "detection": item.get("detection"), "by_condition": item.get("by_condition"),
                        "pfa": item.get("pfa"), "tallies": tallies,
                        "detected_whose_absent_partner_alerts": detected_with_partner}
            for name, control in (record.get("controls") or {}).items():
                found["controls"].setdefault(name, {})[group] = {"state": control.get("state"),
                                                                 "detection": control.get("detection")}
            found.setdefault("dropped", {})[group] = rec.at(record, "time_of_arrival.from_the_other_backend")
        found["conditions"] = sorted({str(item["snr_db"]) for item in (conditions or {}).values()})
        made[short] = found
    return made


def block_context(ctx):
    """Family F12 at both cells: both arms on three seeds, the second fit of one seed and the reference row, by pattern."""
    made = {}
    for short in rec.CELLS:
        unit, cell = f"context-{short}", {"patterns": {}, "scopes": {}}
        rows = ctx.rows.find(unit=unit, adapter="context")
        if not rows:
            raise RecordError(f"the collection holds no row of the decide step context of {unit}")
        models = {}
        for row in rows:
            role, conditioning = row.get("role"), row.get("conditioning")
            name = "reference" if conditioning is None else conditioning
            key = (name, row.get("seed"), "again" if role == "spread" else "first")
            models.setdefault(key, {}).setdefault(row.group, {})[row.arm] = row
        cell["models"] = sorted({f"{name}:{seed}:{which}" for name, seed, which in models})
        for (name, seed, which), by_group in sorted(models.items(), key=lambda item: str(item[0])):
            for group, by_pattern in by_group.items():
                for pattern, row in by_pattern.items():
                    cell["patterns"].setdefault(pattern, {}).setdefault(group, {}).setdefault(name, []).append(
                        dict(stat(ctx, row), which=which))
                for scope, patterns in (("seen", rec.SEEN), ("held", rec.HELD_OUT_PATTERNS)):
                    held = [by_pattern[pattern] for pattern in patterns if pattern in by_pattern]
                    if len(held) != len(patterns):
                        continue
                    # The patterns of a scope together: the windows of each pattern side by side, the episodes of one
                    # pattern kept apart from those of another only in the count and never in the resampling.
                    scores = [value for row in held for value in row.scores]
                    labels = [value for row in held for value in row.labels]
                    pairs = [value for row in held for value in row.pairs]
                    found = rd.row_metrics(scores, labels, pairs, held[0].threshold, ctx.allowed)
                    tallies = rd.episode_tallies(scores, labels, pairs, held[0].threshold)
                    found.update(seed=seed, which=which, id=held[0].id, group=group, tallies=tallies,
                                 interval_detected=rd.share_interval(tallies, ctx.sampling, "detected")
                                 if group == "held_out" else None)
                    cell["scopes"].setdefault(scope, {}).setdefault(group, {}).setdefault(name, []).append(found)
        made[short] = cell
    return made


def arm_stats(found, which="first"):
    return sorted((item for item in found or [] if item.get("which") == which), key=lambda item: item["seed"] or 0)


# ---------------------------------------------------------------- blocks of execution
def _repetitions(values):
    known = [value for value in values if value is not None]
    return {"value": rd.middle(known), "by_repetition": values, "least": min(known) if known else None,
            "most": max(known) if known else None}


def _summed(settings_by_rep):
    """Every setting of a timed unit over its repetitions: {(column, policy, setting): what it measured}."""
    grouped = {}
    for number, found in sorted(settings_by_rep.items()):
        for item in found["settings"]:
            grouped.setdefault((item["column"], item["policy"], item["setting"]), []).append(item)
    made = {}
    for key, items in sorted(grouped.items()):
        executed = [item for item in items if item["status"] == "executed"]
        entry = {"column": key[0], "policy": key[1], "setting": key[2], "host": items[0]["host"],
                 "state": items[0].get("state"), "cell": items[0]["cell"], "receiver_kind": items[0]["receiver_kind"],
                 "repetitions": len(items), "executed": len(executed),
                 "status": "executed" if executed else items[0]["status"], "reason": items[0].get("reason"),
                 "ids": sorted({str(item["id"]) for item in items})}
        if executed:
            def pick(path):
                return [rec.at(item, path) for item in executed]
            control = executed[0].get("control_arm") or "tap_off"
            entry.update(
                control_arm=control,
                receiver_p99_us=_repetitions(pick("receiver.concurrent.p99_us")),
                receiver_median_us=_repetitions(pick("receiver.concurrent.median_us")),
                receiver_longest_us=_repetitions(pick("receiver.concurrent.longest_us")),
                receiver_samples=pick("receiver.concurrent.samples"),
                control_p99_us=_repetitions(pick(f"receiver.{control}.p99_us")),
                control_median_us=_repetitions(pick(f"receiver.{control}.median_us")),
                capture_only_p99_us=_repetitions(pick("receiver.capture_only.p99_us")),
                sensor_p99_us=_repetitions(pick("sensor.cusense_boundary.p99_us")),
                sensor_median_us=_repetitions(pick("sensor.cusense_boundary.median_us")),
                sensor_longest_us=_repetitions(pick("sensor.cusense_boundary.longest_us")),
                sensor_samples=pick("sensor.cusense_boundary.samples"),
                on_device_p99_us=_repetitions(pick("sensor.on_device.p99_us")),
                on_device_median_us=_repetitions(pick("sensor.on_device.median_us")),
                on_device_samples=pick("sensor.on_device.samples"),
                submission_p99_us=_repetitions(pick("sensor.submission.p99_us")),
                submission_median_us=_repetitions(pick("sensor.submission.median_us")),
                submission_samples=pick("sensor.submission.samples"),
                overlap_percent=_repetitions([None if value is None else 100.0 * value
                                              for value in pick("overlap.fraction")]),
                overlap_counts=[[rec.at(item, "overlap.overlapping"), rec.at(item, "overlap.submissions")]
                                for item in executed],
                released=[item.get("released") for item in executed])
            ratios = []
            for item in executed:
                mine, alone = rec.at(item, "receiver.concurrent.p99_us"), rec.at(item, f"receiver.{control}.p99_us")
                ratios.append(None if not mine or not alone else mine / alone)
            entry["ratio_p99"] = _repetitions(ratios)
        made[".".join(key)] = entry
    return made


def deadline_shares(ctx, unit):
    """The samples of the readers of the levels below a timed unit, against each level of its receiver and cell.

    Every endpoint that names a deadline is stated at d_slot, at d_period and at the derived
    level of its host, state, receiver and cell. A reader that finds no sample at a cell says so.
    """
    levels = ctx.site.levels
    declared = {"radio_allowance": {"allowance": levels["radio_allowance"]["us"]},
                "sensing_deadline": {name: item["us"] for name, item in levels["sensing_deadlines"].items()}}
    made = {}
    for number, found in rec.time_marks(ctx.site, unit).items():
        for key, samples in found.items():
            receiver, cell, level = key.split(":")
            entry = made.setdefault(key, {"receiver": receiver, "cell": cell, "level": level, "by_repetition": {}})
            item = {"samples": len(samples)}
            if samples:
                ordered = sorted(samples)
                item["median_us"], item["longest_us"] = ordered[(len(ordered) - 1) // 2], ordered[-1]
                item["p99_us"] = cp.nearest_rank(samples, 0.99) if len(samples) >= cp.least_count(0.99) else None
                item["declared"] = {name: rd.share_within(samples, value) for name, value in declared[level].items()}
            else:
                item["said"] = "the reader of this level finds no sample at this cell: nothing is stated against a deadline"
            entry["by_repetition"][str(number)] = item
    hosts = (ctx.site.derived or {}).get("hosts") or {}
    for key, entry in made.items():
        receiver, cell, level = key.split(":")
        derived = {name: rec.at(cells, f"{cell}.{level}.us") for name, cells in hosts.items()
                   if name.endswith(":" + receiver)}
        entry["derived_us"] = {name: value for name, value in sorted(derived.items()) if value is not None}
    return dict(sorted(made.items()))


def block_spark(ctx):
    """The sharing settings of the Spark over three repetitions: the staged harness and the gNB of record."""
    staged, gnb = rec.spark_settings(ctx.site, "spark-staged-20"), rec.spark_settings(ctx.site, "spark-gnb")
    settings = _summed(staged)
    settings.update(_summed(gnb))
    census = {}
    for number, found in gnb.items():
        for item in (found.get("census") or {}).get("cells") or []:
            for row in item.get("rows") or []:
                census.setdefault(item.get("cell"), {}).setdefault(row.get("source"), []).append(
                    row.get("occasions_per_second") if row.get("state") == "placed" else None)
    return {"settings": settings, "census": census,
            "deadlines": {unit: deadline_shares(ctx, unit) for unit in ("spark-staged-20", "spark-gnb")},
            "repetitions": {"spark-staged-20": sorted(staged), "spark-gnb": sorted(gnb)},
            "workload": {"staged_harness": "eight validation pairs of the demonstration set, as the accepted driver of "
                                           "I-05 replays them",
                         "du_gnb": "the declared grant set of the gNB of record, as the accepted driver of I-11 replays it"}}


def block_station(ctx):
    """The sharing settings of the station in both of its states over three repetitions."""
    settings, repetitions, states = {}, {}, {}
    for unit in ("station-mig_off", "station-mig_on"):
        found = rec.station_settings(ctx.site, unit)
        settings.update(_summed(found))
        repetitions[unit] = sorted(found)
        states[unit] = sorted({item.get("state") for item in found.values()})
    return {"settings": settings, "repetitions": repetitions, "states": states,
            "deadlines": {unit: deadline_shares(ctx, unit) for unit in ("station-mig_off", "station-mig_on")},
            "workload": {"staged_harness": "eight validation pairs of the demonstration set, as the accepted driver of "
                                           "I-05 replays them",
                         "du_gnb": "the declared grant set of the gNB of record, as the accepted driver of I-11 replays it"}}


def block_runtime(ctx):
    """Family F5: the native core and the reference on the captures of the run, over three repetitions."""
    made = {}
    for short, cell in rec.CELLS.items():
        captures, parity, problems = [], {"same": 0, "of": 0, "differ": [], "captures": 0}, []
        for number, (record, directory) in rec.runtime_records(ctx.site, "spark-runtime", cell).items():
            problems += list(record.get("problems") or [])
            for item in rec.need(record, "captures", f"runtime.json of repetition {number} at {cell}"):
                entry = {"repetition": number, "capture": item.get("capture"), "role": item.get("role"),
                         "offered": item.get("offered")}
                for runtime in ("native", "reference"):
                    found = item.get(runtime) or {}
                    entry[runtime] = {"windows": found.get("windows"),
                                      "processing_p50_us": rec.at(found, "cusense_boundary.p50_us"),
                                      "processing_p99_us": rec.at(found, "cusense_boundary.p99_us"),
                                      "post_window_p50_us": rec.at(found, "post_window.p50_us"),
                                      "first_sample_p50_us": rec.at(found, "end_to_end.p50_us"),
                                      "first_sample_p99_us": rec.at(found, "end_to_end.p99_us"),
                                      "acquisition_p50_us": rec.at(found, "acquisition.p50_us"),
                                      "problem": found.get("problem")}
                captures.append(entry)
                if number == min(ctx.site.attempts("spark-runtime")):
                    native = rec.runtime_decisions(directory, item.get("capture"), "native")
                    reference = rec.runtime_decisions(directory, item.get("capture"), "reference")
                    if native and reference:
                        shared = sorted(set(native) & set(reference))
                        parity["captures"] += 1
                        parity["of"] += len(shared)
                        for name in shared:
                            if native[name][0] == reference[name][0]:
                                parity["same"] += 1
                            elif len(parity["differ"]) < 8:
                                one, two = native[name][1], reference[name][1]
                                parity["differ"].append({"window": name, "native_logit": one, "reference_logit": two,
                                                         "difference": None if one is None or two is None
                                                         else abs(one - two)})

        def spread(runtime, name):
            return rd.spread_of_values([entry[runtime][name] for entry in captures])
        made[short] = {"captures": captures, "problems": problems, "parity": parity,
                       "native": {name: spread("native", name) for name in ("processing_p50_us", "processing_p99_us",
                                                                            "first_sample_p50_us")},
                       "reference": {name: spread("reference", name) for name in ("processing_p50_us", "processing_p99_us",
                                                                                  "first_sample_p50_us")},
                       "pooled": "the median over the captures of every repetition of the median of a capture, and of its "
                                 "99th percentile: the record states each capture alone"}
    return made


def block_fidelity(ctx):
    """The stages against the stored channel, and how much of it moves, from the fidelity records of the controls units."""
    made = {}
    for short, cell in rec.CELLS.items():
        record = rec.fidelity_record(ctx.site, f"controls-{short}", cell)
        by = rec.need(record, "by", f"stage_fidelity.json of controls-{short}")
        whole = by.get("all") or by.get("every") or next(iter(by.values()))
        made[short] = {"by": by, "whole": whole, "motion": record.get("motion"), "groups_named": record.get("group"),
                       "pooled": "the record pools every group that was replayed, and its field group names the open ones"}
    return made


def block_bitwise(ctx):
    """The least squares of the ingress grid against the record of the observer, from the replay records."""
    made = {}
    for short, cell in rec.CELLS.items():
        record = rec.replay_record(ctx.site, f"pusch-{short}", cell)
        found = rec.need(record, "control.found", f"replay.json of pusch-{short}")
        made[short] = {"found": found, "decodes": record.get("decodes"), "service_us": record.get("service_us"),
                       "grid_over_comb": rec.at(record, "exports.grid_over_comb"), "captures": len(record.get("captures") or [])}
    return made


def block_framework(ctx):
    """The rows of the second receiver beside those of DeepSig-OCUDU, by channel filter, and its unit record."""
    record = rec.framework_record(ctx.site, "framework-100", "ota_100mhz")
    made = {"record": {key: record.get(key) for key in ("filters", "arms", "label")},
            "opportunities": {}, "cnn": {}, "linear": {}, "statistics": {},
            "beside": rec.numbers_named(record, {"normalization", "scale", "elements", "error_db", "records", "decoded",
                                                 "within_tolerance"})}
    for item in record.get("captures") or []:
        made["opportunities"][item.get("role")] = made["opportunities"].get(item.get("role"), 0) + (item.get("opportunities") or 0)
    for arm in ("o2", "o3"):
        made["cnn"][f"deepsig.{arm}"] = cnn_rows(ctx, "100", arm, arm)
        for label, word in rec.FILTERS.items():
            made["cnn"][f"{word}.{arm}"] = cnn_rows(ctx, "100", arm, arm, label)
            for name, statistic in STATISTICS.items():
                made["statistics"][f"{word}.{name}.{arm}"] = both_groups(
                    ctx, unit="framework-100", adapter="statistics", label=label, arm=arm, statistic=statistic)
            for tag in TAGS:
                wanted = dict(unit="framework-100", adapter="linear", label=label, arm=arm, window=tag,
                              trained_on=STAGES[arm])
                made["linear"][f"{word}.{tag}.{arm}"] = both_groups(ctx, threshold_of=lambda row: row.common(), **wanted) \
                    if any(row.common() is not None for row in ctx.rows.find(**wanted)) else both_groups(ctx, **wanted)
    return made


BLOCKS = {"cnn": block_cnn, "linear": block_linear, "statistics": block_statistics, "sources": block_sources,
          "srs": block_srs, "context": block_context, "spark": block_spark, "station": block_station,
          "runtime": block_runtime, "fidelity": block_fidelity, "bitwise": block_bitwise, "framework": block_framework}


def block(ctx, name):
    return ctx.block(name, BLOCKS[name])


# ---------------------------------------------------------------- the readers of the ledger
class Found:
    """What the reader of one entry formed: its numbers, what it says, and what it read."""

    def __init__(self):
        self.numbers, self.said, self.change, self.runs = {}, [], [], []
        self.verdict = self.reason = None

    def put(self, key, value=None, validation=None, **more):
        self.numbers[key] = dict(more, value=value, validation=validation)

    def take(self, key, found):
        self.numbers[key] = found


def _tree_value(ctx, where):
    record = rec.load(ctx.root / where["file"])
    found = rec.at(record, where["path"], RecordError)
    if found is RecordError:
        raise RecordError(f"{where['file']} holds no field {where['path']}")
    return found, where["file"]


def _common(ctx):
    return rec.load(ctx.root / "configs/episodes/ws_common.json"), "configs/episodes/ws_common.json"


def _matrix(ctx):
    return rec.load(ctx.root / "experiments/infocom_ws/matrix/matrix.json"), "experiments/infocom_ws/matrix/matrix.json"


def _context(ctx):
    return rec.load(ctx.root / "experiments/infocom_ws/allocation/context.json"), \
        "experiments/infocom_ws/allocation/context.json"


def _lock(ctx, name):
    lock = rec.load(ctx.root / "ext/lock.json")
    for item in lock["dependencies"]:
        if item["name"] == name:
            return item, "ext/lock.json"
    raise RecordError(f"ext/lock.json names no dependency {name}")


def _computed(ctx, name):
    """A constant of the draft that a file of the tree gives through a step of arithmetic: (value, the file)."""
    if name == "stages":
        from ocudu_cuda_isac.evaluation import domain_matrix as dm
        return len(dm.STAGES), "src/ocudu_cuda_isac/evaluation/domain_matrix.py"
    if name == "sources":
        found = {cell["run"]["axes"]["source"] for cell in ctx.site.cells if cell["family"] == "F3"}
        return len(found), "experiments/infocom_ws/cells.jsonl"
    if name == "cell_profiles":
        return len(ctx.site.protocol["cell_profiles"]), "experiments/infocom_ws/protocol.json"
    if name == "repository_address":
        for line in (ctx.root / "README.md").read_text(encoding="utf-8").splitlines()[:12]:
            if "**Repository:**" in line:
                return "https://github.com/rcbarke/{repository}", ctx.site.note_line(ctx.root / "README.md", "repository",
                                                                                     line)
        raise RecordError("README.md names no repository in its head")
    if name in ("target_sigma_cells",) or name.startswith("cnn_"):
        matrix, file = _matrix(ctx)
        model = matrix["budget"]["cusense_like"]["model"]
        if name == "cnn_parameters_million":
            page = "docs/interfaces/CUSENSE_FRONTEND.md"
            text = (ctx.root / page).read_text(encoding="utf-8")
            if "2,384,933" not in text:
                raise RecordError(f"{page} no longer states the count of the parameters of the CNN")
            return 2.384933, page
        return {"target_sigma_cells": matrix["budget"]["cusense_like"]["loss"]["sigma_cells"],
                "cnn_stem_channels": model["stem_channels"], "cnn_stem_kernel": model["stem_kernel"],
                "cnn_block_1": model["block_channels"][0], "cnn_block_2": model["block_channels"][1],
                "cnn_block_3": model["block_channels"][2], "cnn_dropout_1": model["dropout"][0],
                "cnn_dropout_2": model["dropout"][1]}[name], file
    if name in ("map_rows", "map_cols", "room_x", "room_y", "room_z", "trajectories", "speed_min", "speed_max",
                "clutter_states", "snr_levels"):
        common, file = _common(ctx)
        speeds = [item["speed_m_s"] for item in common["trajectories"]]
        return {"map_rows": common["position_grid"]["rows"], "map_cols": common["position_grid"]["cols"],
                "room_x": common["scene"]["size_m"][0], "room_y": common["scene"]["size_m"][1],
                "room_z": common["scene"]["size_m"][2], "trajectories": len(common["trajectories"]),
                "speed_min": min(speeds), "speed_max": max(speeds), "clutter_states": len(common["clutter"]),
                "snr_levels": "/".join(f"{value:g}" for value in common["noise"]["levels_snr_db"])}[name], file
    if name == "context_scalars":
        from ocudu_cuda_isac.sensing import conditioning
        study, _ = _context(ctx)
        return len(conditioning.MASK_SCALARS) + len(conditioning.TIME_SCALARS) + study["episode"]["burst_slots"] \
            + len(conditioning.STATE_FLAGS), "src/ocudu_cuda_isac/sensing/conditioning.py"
    if name in ("context_seeds", "inner_last_20", "inner_last_100", "seen_patterns", "subcarriers_20", "subcarriers_100"):
        study, file = _context(ctx)
        ranges = study["ranges"]
        return {"context_seeds": len(study["seeds"]),
                "inner_last_20": ranges["demo_20mhz"]["inner"]["first_block"] + ranges["demo_20mhz"]["inner"]["blocks"] - 1,
                "inner_last_100": ranges["ota_100mhz"]["inner"]["first_block"] + ranges["ota_100mhz"]["inner"]["blocks"] - 1,
                "seen_patterns": sum(1 for item in study["patterns"].values() if not item["held_out"]),
                "subcarriers_20": 12 * study["cells"]["demo_20mhz"]["blocks"],
                "subcarriers_100": 12 * study["cells"]["ota_100mhz"]["blocks"]}[name], file
    if name == "slot_ms":
        return ws.slot_us(ctx.site.levels["numerology"]["subcarrier_spacing_khz"]) / 1000.0, "experiments/infocom_ws/levels.json"
    if name in ("carrier_ghz", "array_elements"):
        file = "configs/cells/demo_20mhz.json" if name == "carrier_ghz" else "configs/grants/demo_51prb_4rx.json"
        record = rec.load(ctx.root / file)
        if name == "carrier_ghz":
            return rec.need(record, "carrier.carrier_hz", file) / 1e9, file
        ports = record["rx_ports"]
        return (len(ports) if isinstance(ports, list) else int(ports)), file
    if name == "sionna_rt_version":
        item, file = _lock(ctx, "sionna-rt")
        return str(item["source_ref"]).lstrip("v"), file
    if name == "receiver_commit":
        item, file = _lock(ctx, "ocudu")
        return item["commit"][:8], file
    raise RecordError(f"no constant of the tree is named {name}")


def read_constants(ctx, entry, found):
    """A constant of a configuration, of a set or of a frozen artifact, read from the file of the tree that holds it."""
    files = set()
    for number in entry["numbers"]:
        where = number.get("where") or {}
        try:
            value, file = _computed(ctx, where["compute"]) if "compute" in where else _tree_value(ctx, where)
        except (RecordError, KeyError, TypeError, IndexError, OSError) as error:
            found.put(number["key"], reason=f"{type(error).__name__}: {error}")
            continue
        if Path(file).name == ws.PROTOCOL_FILE:
            ctx.site.note_protocol()
        elif "#" not in file:               # a line of a page is remembered by the reader that found it
            ctx.site.note(ctx.root / file)
        files.add(file)
        found.put(number["key"], value, source=file)
    found.said.append("read from " + ", ".join(sorted(files)) if files else "no file of the tree gave these constants")


def read_retained(ctx, entry, found):
    found.verdict = "confirmed"
    found.reason = "retained: it measures nothing, and the reduction changes no symbol of it"


def read_rests_on(ctx, entry, found):
    """A sentence without a number: it stands with the entry that it rests on, which its note names.

    The tool reads no prose. The verdict of the sentence is that of the rows it rests on, taken
    once every entry has one: rests_on() below.
    """
    found.reason = f"a sentence without a number: {entry.get('note') or 'it names no entry that it rests on'}"


def rests_on(ledger, entries, bound):
    """Give every sentence that rests on another entry the verdict, the files and the runs of that entry."""
    by_id = {item["id"]: item for item in entries}
    for entry in ledger["entries"]:
        if entry["reader"] != "rests_on":
            continue
        target = (entry.get("note") or "").replace("rests on", "").strip()
        mine, held = by_id[entry["id"]], by_id.get(target)
        if held is None or held["verdict"] is None:
            mine["verdict"] = None
            mine["reason"] = f"the sentence rests on the entry {target or 'that its note does not name'}, which has no verdict"
            continue
        mine["verdict"], mine["inputs"] = held["verdict"], list(held["inputs"])
        mine["reason"] = (f"a sentence without a number: it rests on the rows of {target}, whose verdict is "
                          f"{held['verdict']}. The tool reads no prose: the sentence is read again against those rows, "
                          f"which the notes state under {target}")
        bound[entry["id"]] = {"runs": list(bound[target]["runs"]), "inputs": dict(bound[target]["inputs"])}


def read_evaluation_state(ctx, entry, found):
    summary = ctx.site.summary
    cells = summary.get("cells") or {}
    found.verdict = "corrected" if summary.get("complete") else None
    found.reason = "the collection ran: the sentence that the frozen held-out evaluation has not run is replaced" \
        if summary.get("complete") else "the summary of the campaign does not say that the collection is complete"
    found.said.append(f"protocol W version {ctx.site.protocol['version']} is frozen under the seal "
                      f"{ctx.site.seal()[:16]}, tag {ctx.site.protocol['seal']['tag']}; the collection is "
                      f"{'complete' if summary.get('complete') else 'not complete'}: {cells.get('complete')} of "
                      f"{cells.get('planned')} planned cells, {cells.get('blocked')} blocked and {cells.get('withdrawn')} "
                      "withdrawn; the held-out entries were read once")
    found.change.append("Replace 'The frozen held-out evaluation has not run.' by a sentence that names the frozen protocol, "
                        "its tag and the dataset. In the abstract, 'Preliminary validation demonstrates' becomes a "
                        "statement on held-out trajectories.")
    ctx.site.note(ctx.site.records_dir / "campaign_summary.json")


def read_split(ctx, entry, found):
    """The windows of each group at a cell, as the summary of the campaign holds them."""
    records = rec.at(ctx.site.summary, "units.pusch-20.records") or {}
    step = next((value for key, value in records.items() if "stage_matrix" in key), None)
    if not step:
        raise RecordError("the summary of the campaign holds no record of the stage of pusch-20")
    windows = {group: item["complete"] for group, item in step["windows"].items()}
    found.put("B5.training_windows", windows.get("training"))
    found.put("B5.validation_windows", windows.get("validation"))
    found.put("B5.validation_negatives", None if windows.get("validation") is None else windows["validation"] // 2)
    found.put("B5.seen_negatives", None if windows.get("validation") is None else 4 * (windows["validation"] // 2))
    family = next(item for item in ctx.site.protocol["families"] if item["id"] == "F13")
    common = family.get("common_target") or {}
    found.put("B5.common_alerts", common.get("alerts"))
    found.put("B5.common_of", common.get("of"))
    common_file, _ = _common(ctx)
    groups = {}
    for item in common_file["trajectories"]:
        groups[item["group"]] = groups.get(item["group"], 0) + 1
    held = windows.get("held_out")
    found.said.append(f"trajectories by group: {groups}; windows of one period at a cell: {windows}; on held-out entries "
                      f"{held} windows, {None if held is None else held // 2} of a class")
    found.change.append(f"The paragraph gains the held-out group: {held} windows per bandwidth, "
                        f"{None if held is None else held // 2} of a class, and {None if held is None else 4 * (held // 2)} "
                        "of a class over four patterns. 'These are development-validation results, including "
                        "threshold-selection negatives' becomes: thresholds are frozen on validation negatives and every "
                        "count is of held-out trajectories.")
    ctx.site.note(ctx.site.records_dir / "campaign_summary.json")


def _pages(ctx, accepted):
    """Which of the figures of a build acceptance its pages state as the draft prints them: (found, not found)."""
    text = ""
    for page in accepted.get("pages") or []:
        path = ctx.root / page
        text += path.read_text(encoding="utf-8")
        ctx.site.note(path)
    stated = [figure for figure in accepted.get("figures") or [] if figure in text]
    return stated, [figure for figure in accepted.get("figures") or [] if figure not in stated]


# The steps of a build acceptance whose gate left no kept job, with the run of record that the plan document names for
# each. The ledger names such a step by its index, and the reduction binds its run where this host holds it.
RUNS_OF_RECORD = {"i03": "i03-spark-ecf8-20261210T125139Z", "i10": "i10-spark-ecf8-20261212T024328Z",
                  "i12": "i12-ai-ran-foundry-20261212T191044Z"}


def _bind_runs(ctx, accepted, found):
    """The runs of a build acceptance, by the hash of the record that each left on this host."""
    for name in accepted.get("runs") or []:
        if name in ctx.site.lists["kept"]:
            job = ctx.site.lists["kept"][name]
            path = ctx.site.kept(name) / job["record"]
            label = f"{job['index']}, {Path(job['directory']).name}"
        else:
            name = RUNS_OF_RECORD.get(name, name)
            path = ctx.site.runs / name / "summary.txt"
            label = name
        if path.is_file():
            ctx.site.note(path)
            found.runs.append(label)
        else:
            found.said.append(f"the run {label} is not on this host ({ctx.site.shown(path)}): the figure stays that of "
                              "its page")


def read_acceptance(ctx, entry, found):
    """The figure of a build acceptance: bound to its run, read against the page that states it, and kept."""
    accepted = entry.get("accepted") or {}
    stated, missing = _pages(ctx, accepted)
    _bind_runs(ctx, accepted, found)
    found.verdict = "kept"
    found.reason = "a figure of a build acceptance, which no unit of the lists measures again: " \
                   + (f"its page states {', '.join(stated)}" if stated else "its page states none of its figures as printed") \
                   + (f"; not stated there as the draft prints it: {', '.join(missing)}" if missing else "")
    for number in entry["numbers"]:
        found.put(number["key"], verdict="kept", reason="a figure of a build acceptance, bound to its run")
    found.said.append("pages: " + ", ".join(accepted.get("pages") or []) + "; runs: "
                      + ", ".join(RUNS_OF_RECORD.get(name, name) for name in accepted.get("runs") or []))


def read_service(ctx, entry, found):
    """The replay of four receive ports: kept from the job of I-06, with the service time of the collection beside it."""
    read_acceptance(ctx, entry, found)
    try:
        held = block(ctx, "bitwise")
    except RecordError as error:
        found.said.append(f"beside: the replay records of the collection were not read ({error})")
        return
    for short in rec.CELLS:
        service = held[short].get("service_us") or {}
        said = "; ".join(f"{backend} mean {item.get('mean_us'):.1f} us over {item.get('count')} decodes"
                         for backend, item in sorted(service.items()) if isinstance(item, dict)
                         and isinstance(item.get("mean_us"), (int, float)))
        found.said.append(f"beside, the collection at {rec.CELLS[short]}: {said or 'no service time in the record'}; "
                          f"decodes {held[short].get('decodes')}")
    found.change.append("The owner chooses: keep the figures of the job of I-06 with their 24,171 decodes, or print the "
                        "means of the collection above with their counts.")


def read_table_1(ctx, entry, found):
    cnn = block(ctx, "cnn")
    table = {}
    for short in rec.CELLS:
        for trained in ("o0", "o2", "o3"):
            for arm in ("o0", "o2", "o3"):
                rows = cnn[short].get(f"{trained}.{arm}") or {"held_out": [], "validation": []}
                item = found_count(rows["held_out"], rows["validation"])
                by_area = any(stat_["reported_by"] != "count" for stat_ in rows["held_out"])
                item.update(auc=over_seeds(rows["held_out"], "area_under_curve") if rows["held_out"] else None,
                            alerts=over_seeds(rows["held_out"], "alerts") if rows["held_out"] else None,
                            validation_alerts=over_seeds(rows["validation"], "alerts") if rows["validation"] else None,
                            reported_by="area_under_curve" if by_area else "count",
                            detected=over_seeds(rows["held_out"], "detected") if rows["held_out"] else None,
                            interval=[stat_.get("interval_detected") for stat_ in rows["held_out"]])
                found.take(f"T1.{short}.{trained}.{arm}", item)
                table[f"{short}.{trained}.{arm}"] = item
    alerts = {arm: [item["alerts"]["median"] for key, item in table.items() if key.endswith("." + arm) and item["alerts"]]
              for arm in ("o0", "o2", "o3")}
    found.put("T1.alerts.o0", rd.spread_of_values(alerts["o0"])["median"] if alerts["o0"] else None, rebased=False,
              reason="measured, where the draft states a constant")
    spread = rd.spread_of_values(alerts["o2"] + alerts["o3"])
    found.put("T1.alerts.o2o3", [spread["least"], spread["most"]] if spread["count"] else None, rebased=False,
              reason="measured, where the draft states a constant")
    held = next((item["of"] for item in table.values() if item["of"]), None)
    by_area = sorted(key for key, item in table.items() if item["reported_by"] == "area_under_curve")
    tested_o0 = bool(by_area) and all(key.endswith(".o0") for key in by_area)
    found.change.append(f"Every cell is of {held} positives on held-out trajectories; the alerts are measured and printed "
                        "beside the detections."
                        + (" The column of the test stage O0 is stated by its area under the curve, since its count rests on "
                           "ties." if tested_o0 else " These cells are stated by their area under the curve, since their "
                           f"count rests on ties: {', '.join(by_area)}." if by_area else
                           " No cell rests on a tie at its threshold: every cell is a count."))
    ctx.blocks["table_1"] = table


def read_derived_t1(ctx, entry, found):
    block(ctx, "cnn")       # the cells of Table I are of this block: the entry rests on its files
    table = ctx.blocks.get("table_1")
    if not table:
        read_table_1(ctx, {"numbers": []}, Found())
        table = ctx.blocks["table_1"]
    for key, name in (("Q3.o3_on_o3_20", "20.o3.o3"), ("Q3.o3_on_o2_20", "20.o3.o2"), ("Q3.o2_on_o3_20", "20.o2.o3")):
        found.take(key, table[name])
    one, two, three = (table[name]["value"] for name in ("20.o3.o3", "20.o3.o2", "20.o2.o3"))
    of = table["20.o3.o3"]["of"]
    if None not in (one, two, three):
        found.said.append(f"at 20 MHz on held-out entries the model trained on O3 detects {one} of {of} on O3 and {two} on "
                          f"O2; the model trained on O2 detects {three} on O3")
        found.change.append(f"'falls from 1,119 to 346 on O2' becomes 'falls from {one:,} to {two:,} of {of:,} on O2', and "
                            f"'retain 1,134 detections on O3' becomes 'retain {three:,}'.")


def read_table_2(ctx, entry, found):
    sources = block(ctx, "sources")
    for name in SOURCES:
        for short in rec.CELLS:
            rows = sources[short][name]
            item = found_count(rows["held_out"], rows["validation"])
            found.take(f"T2.{name}.tp{short}", item)
            found.take(f"T2.{name}.fa{short}", found_count(rows["held_out"], rows["validation"], "alerts"))
    study, file = _context(ctx)
    ctx.site.note(ctx.root / file)
    for short, cell in rec.CELLS.items():
        span = study["cells"][cell]["blocks"] * 12 * ctx.site.levels["numerology"]["subcarrier_spacing_khz"] / 1000.0
        for name in ("pusch_dmrs", "pdsch_dmrs"):
            found.put(f"T2.{name}.span{short}", span, rebased=False, source=file)
    stated, _ = _pages(ctx, {"pages": ["docs/interfaces/FURTHER_SOURCES.md", "docs/interfaces/CHANNEL_SOURCES.md"],
                             "figures": ["17.28", "97.92", "0.36", "7.20", "8.64"]})
    for name in SOURCES:
        for short in rec.CELLS:
            key = f"T2.{name}.span{short}"
            if key not in found.numbers:
                found.put(key, verdict="kept", reason="the occupied span of a source, as the pages of I-07 and I-09 state "
                          f"it ({', '.join(stated) or 'none of the spans'} found there)")
    by_count = {}
    for name in SOURCES:
        of = next((found.numbers[f"T2.{name}.tp{short}"].get("of") for short in rec.CELLS
                   if found.numbers[f"T2.{name}.tp{short}"].get("of")), None)
        by_count.setdefault(of, []).append(name)
    counted = "; ".join(f"{of} for {', '.join(names)}" for of, names in by_count.items() if of is not None)
    for short in rec.CELLS:
        rows = (block(ctx, "srs")[short]["project"].get("i8.entry") or {}).get("held_out") or []
        found.said.append(f"{rec.CELLS[short]}: the SRS row is the head of 8 occasions at the common target, as the draft "
                          "states it"
                          + "".join(f"; at the target of its entry the same head detects {item['detected']} of "
                                    f"{item['target_present']} held-out windows with {item['alerts']} alerts of "
                                    f"{item['target_absent']}" for item in rows[:1]))
    found.change.append("TP is of the held-out positives of each row, and FA of as many negatives, measured at the threshold "
                        f"that validation froze: {counted or 'no row of a source was read'}. The column n of the table "
                        "holds them.")


def _linear_cell(linear, short, tag, arm, target="common"):
    held = linear[short].get(f"{tag}.{arm}") or {}
    return held.get(target) or held.get("rule_2") or {"held_out": [], "validation": []}


def read_table_3a(ctx, entry, found):
    linear = block(ctx, "linear")
    controls = rec.load(ctx.root / "experiments/infocom_ws/matrix/controls.json")
    ctx.site.note(ctx.root / "experiments/infocom_ws/matrix/controls.json")
    study, _ = _context(ctx)
    slots, symbols = study["episode"]["burst_slots"], 2
    scs = ctx.site.levels["numerology"]["subcarrier_spacing_khz"]
    slot_ms, period_ms = ws.slot_us(scs) / 1000.0, ctx.site.levels["numerology"]["tdd_period_slots"] * ws.slot_us(scs) / 1000.0
    useful_ms, cp_ms = 1.0 / scs, (144.0 / 2048.0) / scs
    for tag in TAGS:
        window = controls["windows"][tag]
        every = window["slots"] == "every"
        found.put(f"T3A.{tag}.samples", window["periods"] * (slots * symbols if every else 1), rebased=False)
        inside = ((slots - 1) * slot_ms + 9 * (useful_ms + cp_ms) + useful_ms) if every else useful_ms
        found.put(f"T3A.{tag}.t_ms", (window["periods"] - 1) * period_ms + inside, rebased=False,
                  said="from the numerology: the first sample of the first reference symbol to the last of the last one")
        alerts, per_class = [], None
        for short in rec.CELLS:
            for arm in ("o2", "o3"):
                rows = _linear_cell(linear, short, tag, arm)
                item = found_count(rows["held_out"], rows["validation"])
                item["alerts"] = rows["held_out"][0]["alerts"] if rows["held_out"] else None
                item["interval"] = rows["held_out"][0].get("interval_detected") if rows["held_out"] else None
                found.take(f"T3A.{tag}.{arm}.{short}", item)
                if rows["held_out"]:
                    alerts.append(rows["held_out"][0]["alerts"])
                    per_class = rows["held_out"][0]["target_present"]
        found.put(f"T3A.{tag}.n", per_class, validation=None if per_class is None else 2 * per_class)
        found.put(f"T3A.{tag}.f", [min(alerts), max(alerts)] if alerts else None, rebased=False,
                  reason="measured alerts at the threshold that the common target froze on validation, where the draft "
                         "states the allowed alerts")
    found.change.append("n is the held-out windows of a class, half of the draft, and the column of the allowed alerts "
                        "becomes the measured alerts of each row at its frozen threshold.")


def read_long_window(ctx, entry, found):
    """The nine pairs of stages on the window of record, and the two dwell entries of Table III(A)."""
    linear = block(ctx, "linear")
    saturated, pairs = 0, 0
    for short in rec.CELLS:
        for trained in ("o1", "o2", "o3"):
            for arm in ("o1", "o2", "o3"):
                key = f"p8.{arm}" if trained == arm else f"p8.{trained}-on-{arm}"
                rows = (linear[short].get(key) or {}).get("rule_2", {}).get("held_out") or []
                if rows:
                    pairs += 1
                    saturated += rows[0]["detected"] == rows[0]["target_present"]
    found.verdict = "confirmed" if pairs and saturated == pairs else "corrected" if pairs else None
    found.reason = f"on held-out entries {saturated} of {pairs} pairs of stages on the window of record detect every target"
    found.said.append(found.reason)


def read_table_3b(ctx, entry, found):
    statistics, cnn = block(ctx, "statistics"), block(ctx, "cnn")
    table = entry["id"] == "T3B"
    alerts, per_class = [], None
    for name in STATISTICS:
        for short in rec.CELLS:
            rows = statistics[short].get(f"{name}.o3") or {"held_out": [], "validation": []}
            if table:
                found.take(f"T3B.{name}.tp{short}", found_count(rows["held_out"], rows["validation"]))
                alerts += [item["alerts"] for item in rows["held_out"]]
                per_class = rows["held_out"][0]["target_present"] if rows["held_out"] else per_class
            else:
                held = rows["held_out"][0]["area_under_curve"] if rows["held_out"] else None
                before = rows["validation"][0]["area_under_curve"] if rows["validation"] else None
                found.put(f"Q10.{name}.auc{short}", held, before)
    if not table:
        controls = rec.load(ctx.root / "experiments/infocom_ws/matrix/controls.json")
        found.put("Q10.delay_bound_ns", controls["control"]["delay_bound_ns"], rebased=False)
        return
    for short in rec.CELLS:
        rows = cnn[short].get("o3.o3") or {"held_out": [], "validation": []}
        found.take(f"T3B.cnn.tp{short}", found_count(rows["held_out"], rows["validation"], middle=False))
        alerts += [item["alerts"] for item in rows["held_out"]]
    from ocudu_cuda_isac.evaluation import stage_controls as sc
    states = len(_common(ctx)[0]["clutter"])
    for name, statistic in STATISTICS.items():
        found.put(f"T3B.{name}.templates", states if sc.TEMPLATE_SETS[statistic] == "per_clutter_state" else 1, rebased=False)
    found.put("T3B.cnn.templates", 1, rebased=False)
    found.put("T3B.n", per_class, validation=None if per_class is None else 2 * per_class)
    found.put("T3B.alerts", [min(alerts), max(alerts)] if alerts else None, rebased=False,
              reason="measured, where the draft states a constant")


def read_noise_levels(ctx, entry, found):
    """On how many diagonal arms of the CNN every alert lies at the lowest noise level."""
    cnn = block(ctx, "cnn")
    made = {}
    for group in ("held_out", "validation"):
        arms = at_lowest = 0
        negatives, rates = None, []
        for short in rec.CELLS:
            for stage in ("o1", "o2", "o3"):
                for item in (cnn[short].get(f"{stage}.{stage}") or {}).get(group) or []:
                    levels = (item.get("by_condition") or {}).get("snr_db") or {}
                    known = sorted((float(name), tally) for name, tally in levels.items() if name not in ("unknown", "None"))
                    if not known:
                        continue
                    arms += 1
                    lowest = known[0][1]
                    negatives = lowest[3]
                    rates.append(100.0 * lowest[2] / lowest[3] if lowest[3] else None)
                    at_lowest += item["alerts"] > 0 and lowest[2] == item["alerts"]
        made[group] = {"arms": arms, "all_at_lowest": at_lowest, "negatives": negatives,
                       "rate": rd.spread_of_values(rates)}
    held, before = made["held_out"], made["validation"]
    if not held["arms"]:
        raise RecordError("no row of the CNN holds its decisions by noise level: " + str(ctx.conditions.said))
    found.put("Q11.arms_all_at_10db", held["all_at_lowest"], before["all_at_lowest"], of=held["arms"])
    found.put("Q11.arms", held["arms"], before["arms"])
    found.put("Q11.negatives_10db", held["negatives"], before["negatives"])
    found.put("Q11.rate_10db_percent", held["rate"]["most"], before["rate"]["most"],
              said="the largest alert rate of an arm at the lowest noise level")
    for word, group in (("held-out", held), ("validation", before)):
        rate = group["rate"]
        found.said.append(
            f"{word}: on {group['all_at_lowest']} of {group['arms']} arms every alert lies among the {group['negatives']} "
            "negatives of the lowest noise level; the alert rate of an arm there is "
            + ("not formed" if rate["median"] is None else
               f"{rate['least']:.2f} to {rate['most']:.2f} percent, {rate['median']:.2f} in the median"))


DIAGONAL = (("o0", "o0", "pilot_support"), ("o1", "o1", "pilot_support"), ("o2", "o2", "pilot_support"),
            ("o3", "o3", "pilot_support"), ("o3", "o3-deployed", "every_subcarrier"))


def read_position(ctx, entry, found):
    # The range of the draft, 24 to 39 percent, is over the 15 diagonal models of a cell on the page of I-06.5: a
    # model of each stage O0 to O3 scored on its own stage, and the model of the deployed support of O3, three seeds
    # each. Its lower end is of the stage O0.
    made, arms = {}, set()
    for group in ("held_out", "validation"):
        shares = []
        for short in rec.CELLS:
            for trained, arm, support in DIAGONAL:
                for row in ctx.rows.find(unit=f"pusch-{short}", adapter="cnn", label=None, arm=arm, group=group,
                                         trained_on=STAGES[trained], support=support):
                    errors = [error for error, label in zip(row.extra.get("errors_m") or [], row.labels)
                              if label == 1 and error is not None]
                    if errors:
                        shares.append(100.0 * sum(1 for error in errors if error <= 1.0) / len(errors))
                        arms.add(arm)
        made[group] = rd.spread_of_values(shares)
    if not made["held_out"]["count"]:
        raise RecordError("no file of scores of the decide step cnn holds the errors of the position")
    found.put("Q12.within_1m_percent", [made["held_out"]["least"], made["held_out"]["most"]],
              [made["validation"]["least"], made["validation"]["most"]] if made["validation"]["count"] else None)
    found.put("Q12.fixed_centre_percent", verdict="kept",
              reason="the predictor of a fixed centre is a figure of the accepted run of I-06.5")
    for word, group in (("held-out", made["held_out"]), ("validation", made["validation"])):
        if group["count"]:
            found.said.append(f"{word}: the share of the positions within 1 m over the {group['count']} diagonal models "
                              f"of both cells, the arms {', '.join(sorted(arms))} with their seeds, is "
                              f"{group['least']:.2f} to {group['most']:.2f} percent, {group['median']:.2f} in the median")


def _sdk_counts(item):
    present, absent = rec.at(item, "detection.target_present") or {}, rec.at(item, "detection.target_absent") or {}
    return present.get("detected"), present.get("eligible"), absent.get("alerts"), absent.get("eligible")


def read_srs_pair(ctx, entry, found):
    srs = block(ctx, "srs")
    if entry["id"] == "Q14":
        for short in rec.CELLS:
            rows = srs[short]["project"].get("i32.entry") or {"held_out": [], "validation": []}
            found.take(f"Q14.project.{short}", found_count(rows["held_out"], rows["validation"]))
            sdk = srs[short]["sdk"].get("i32.at_point") or {}
            held, before = _sdk_counts(sdk.get("held_out") or {}), _sdk_counts(sdk.get("validation") or {})
            found.put(f"Q14.sdk.{short}", held[0], before[0], of=held[1], alerts=held[2], absent=held[3],
                      reason=None if held[0] is not None else "the arm at_point holds no count on held-out entries")
            mine = "; ".join(f"{item['detected']} of {item['target_present']} detected and {item['alerts']} of "
                             f"{item['target_absent']} alerts" for item in rows["held_out"]) or "no row on held-out entries"
            found.said.append(f"{rec.CELLS[short]}: the released chain at 32 occasions, held-out: {held[0]} of {held[1]} "
                              f"detected and {held[2]} of {held[3]} alerts; this project's chain: {mine}")
        return
    rows = srs["20"]["project"].get("i16.entry") or {"held_out": [], "validation": []}
    sdk = srs["20"]["sdk"].get("i16.entry") or {}

    def lowest(by):
        levels = (by or {}).get("snr_db") or {}
        known = sorted((float(name), tally) for name, tally in levels.items() if name not in ("unknown", "None"))
        return known[0][1] if known else None
    mine = {group: lowest(rows[group][0].get("by_condition")) if rows[group] else None for group in rows}
    theirs = {group: lowest((sdk.get(group) or {}).get("by_condition")) for group in ("held_out", "validation")}
    found.put("Q15.project.20.10db", None if not mine["held_out"] else mine["held_out"][0],
              None if not mine["validation"] else mine["validation"][0],
              of=None if not mine["held_out"] else mine["held_out"][1])
    found.put("Q15.sdk.20.10db", None if not theirs["held_out"] else theirs["held_out"][0],
              None if not theirs["validation"] else theirs["validation"][0],
              of=None if not theirs["held_out"] else theirs["held_out"][1])
    common_rows = srs["20"]["project"].get("i16.common") or {"held_out": [], "validation": []}
    common_sdk = srs["20"]["sdk"].get("i16.common") or {}

    def more(group):
        project = common_rows[group][0]["detected"] if common_rows[group] else None
        released = _sdk_counts(common_sdk.get(group) or {})[0]
        return None if project is None or released is None else project - released
    found.put("Q15.more_at_common.20", more("held_out"), more("validation"))


def read_srs_configurations(ctx, entry, found):
    """The configurations of the released chain: what decided, and what its own command refused, with its message."""
    srs = block(ctx, "srs")
    for short in rec.CELLS:
        cell = rec.CELLS[short]
        for name, by in sorted(srs[short]["blocked"].items()):
            reason = by.get("held_out") or by.get("validation")
            found.said.append(f"{cell}: {name} is blocked: {str(reason)[:300]}")
        for name, by in sorted(srs[short]["sdk"].items()):
            held = _sdk_counts(by.get("held_out") or {})
            both = (by.get("held_out") or {}).get("detected_whose_absent_partner_alerts")
            found.said.append(f"{cell}: {name} decided on held-out entries: {held[0]} of {held[1]} detected, {held[2]} of "
                              f"{held[3]} alerts"
                              + ("" if both is None else f", with {both} detected windows whose target-absent partner "
                                                         "alerts as well"))
        for name, by in sorted(srs[short]["controls"].items()):
            held = _sdk_counts(by.get("held_out") or {})
            found.said.append(f"{cell}: the control {name} of the timing correction: {held[0]} of {held[1]} detected, "
                              f"{held[2]} of {held[3]} alerts")
    blocked = sorted({name for short in rec.CELLS for name in srs[short]["blocked"]})
    found.verdict = "confirmed" if {"i4", "i8"} <= set(blocked) else "corrected"
    found.reason = "the configurations that the released chain refused in the collection: " + ", ".join(blocked)
    found.change.append("The open item 'Add Aerial SDK cell config ablations' is closed by one sentence on the released "
                        "chain at both cells: the arm at its operating point at 160 ms, the interval of 80 ms at both of "
                        "its targets, and the intervals of 20 and 40 ms and the arm as shipped, which its own command "
                        "refused. The alerts at the target of the entry are not formed by the collection, which ran no "
                        "stage that places an alert: they stay those of the accepted run of I-08.5.")


def read_bitwise(ctx, entry, found):
    held = block(ctx, "bitwise")
    for short in rec.CELLS:
        item = held[short]["found"]
        found.put(f"Q1.elements_million_{short}", item.get("bit_identical", 0) / 1e6, rebased=False,
                  of=item.get("elements"), opportunities=item.get("opportunities"),
                  said="over every group that was replayed: the count grows with the held-out entries")
        found.said.append(f"{rec.CELLS[short]}: {item.get('bit_identical')} of {item.get('elements')} elements bit-identical "
                          f"on {item.get('opportunities')} opportunities; validity differs on {item.get('validity_differs')}")
    ratio = [held[short].get("grid_over_comb") for short in rec.CELLS if held[short].get("grid_over_comb")]
    found.put("Q1.grid_over_comb", ratio[0] if ratio else None, rebased=False,
              reason=None if ratio else "the replay record states no ratio of the bytes")


def read_fidelity(ctx, entry, found):
    held = block(ctx, "fidelity")
    if entry["id"] == "Q2":
        # The fitted gain and its phase are those of the best complex factor of a stage onto the reference, for either
        # stage, as the page of I-06.5 states them: a gain of 0.010 to 0.012 dB with a phase under 0.004 degrees. The
        # distance between the factors of the two stages is another and smaller quantity, and is said beside them.
        gains, factors, phases = [], [], []
        for short in rec.CELLS:
            whole = held[short]["whole"]
            two, three = whole.get("o2_pilot_ls") or {}, whole.get("o3_executed") or {}
            if two.get("error_db") is None or three.get("error_db") is None:
                raise RecordError(f"stage_fidelity.json of controls-{short} states no error of both stages")
            gains.append(two["error_db"] - three["error_db"])
            for stage in (two, three):
                factors.append(stage["factor"]["db"])
                phases.append(abs(stage["factor"]["phase_deg"]))
            found.said.append(f"{rec.CELLS[short]}: error {two['error_db']:.2f} dB on O2 and {three['error_db']:.2f} dB on O3 "
                              f"over {whole.get('opportunities')} opportunities of every group that was replayed")
            found.said.append(f"{rec.CELLS[short]}: the best complex factor onto the reference is "
                              f"{two['factor']['db']:+.3f} dB at {two['factor']['phase_deg']:+.4f} degrees for O2 and "
                              f"{three['factor']['db']:+.3f} dB at {three['factor']['phase_deg']:+.4f} degrees for O3; the "
                              f"two factors lie {abs(two['factor']['db'] - three['factor']['db']):.3f} dB apart")
        found.put("Q2.error_gain_db", [min(gains), max(gains)], rebased=False)
        found.put("Q2.gain_db", [min(factors), max(factors)], rebased=False)
        found.put("Q2.phase_deg", max(phases), rebased=False)
        return
    inside, across = [], []
    for short in rec.CELLS:
        motion = rec.at(held[short], "motion.target_present") or {}
        inside.append(rec.at(motion, "inside_one_period.median_db"))
        across.append(rec.at(motion, "across_the_periods_of_an_entry.median_db"))
        found.said.append(f"{rec.CELLS[short]}: the median share that moves is "
                          + " and ".join("not formed " + where if value is None else f"{value:.2f} dB {where}"
                                         for value, where in ((inside[-1], "inside one period"),
                                                              (across[-1], "across the periods of an entry"))))
    found.put("Q8.one_period_db", [min(inside), max(inside)] if None not in inside else None, rebased=False)
    found.put("Q8.eight_periods_db", [min(across), max(across)] if None not in across else None, rebased=False)


def read_census(ctx, entry, found):
    spark = block(ctx, "spark")
    census = spark["census"].get("demo_20mhz") or next(iter(spark["census"].values()), {})
    if not census:
        raise RecordError("no repetition of spark-gnb holds the census scheduled-sources/v1")
    for key, source in (("Q6.pusch_per_s", "pusch_dmrs"), ("Q6.csi_rs_per_s", "csi_rs")):
        values = [value for value in census.get(source) or [] if value is not None]
        found.put(key, rd.middle(values), by_repetition=census.get(source))
    absent = sorted(source for source, values in census.items() if all(value is None for value in values))
    found.said.append("not placed by the scheduler in any repetition: " + (", ".join(absent) or "none"))


def _reference(ctx, short):
    patterns = block(ctx, "context")[short]["patterns"]
    made = {}
    for pattern, by_group in patterns.items():
        for group, by_model in by_group.items():
            made.setdefault(pattern, {})[group] = arm_stats(by_model.get("reference"))
    return made


def _rate(stats, name="alerts", over="target_absent"):
    return [100.0 * item[name] / item[over] if item[over] else None for item in stats]


def read_context_reference(ctx, entry, found):
    """The frozen CNN of one allocation under the patterns: Figure 2(a) and (b), and the sentences that rest on them."""
    figure = {}
    for short in rec.CELLS:
        for pattern, by_group in _reference(ctx, short).items():
            held, before = by_group.get("held_out") or [], by_group.get("validation") or []
            figure[f"{pattern}.{short}"] = {
                "pattern": pattern, "cell": short, "held_out_pattern": pattern in rec.HELD_OUT_PATTERNS,
                "false_alert_percent": rd.spread_of_values(_rate(held)), "by_seed_false_alert_percent": _rate(held),
                "validation_false_alert_percent": rd.spread_of_values(_rate(before)),
                "area_under_curve": [item["area_under_curve"] for item in held],
                "validation_area_under_curve": [item["area_under_curve"] for item in before],
                "detected_percent": rd.spread_of_values(_rate(held, "detected", "target_present")),
                "negatives": held[0]["target_absent"] if held else None, "seeds": [item["seed"] for item in held]}
    ctx.blocks["figure_2ab"] = figure

    def fa(pattern, short, group="held_out"):
        name = "false_alert_percent" if group == "held_out" else "validation_false_alert_percent"
        return (figure.get(f"{pattern}.{short}") or {}).get(name) or {"median": None, "least": None, "most": None}

    def span(values):
        known = [value for value in values if value is not None]
        return [min(known), max(known)] if known else None

    def areas(patterns, short, group="held_out"):
        name = "area_under_curve" if group == "held_out" else "validation_area_under_curve"
        return [value for pattern in patterns for value in (figure.get(f"{pattern}.{short}") or {}).get(name) or []]
    if entry["id"] == "A2":
        found.put("A2.full_fa100_percent", fa("full", "100")["median"], fa("full", "100", "validation")["median"])
        found.put("A2.inner_fa100_percent", fa("inner", "100")["median"], fa("inner", "100", "validation")["median"])
    elif entry["id"] == "G2A":
        negatives = None
        for pattern in rec.SEEN:
            for short in rec.CELLS:
                found.put(f"G2A.{pattern}.{short}", fa(pattern, short)["median"], fa(pattern, short, "validation")["median"],
                          least=fa(pattern, short)["least"], most=fa(pattern, short)["most"])
                negatives = (figure.get(f"{pattern}.{short}") or {}).get("negatives") or negatives
        found.put("G2A.n", negatives, validation=None if negatives is None else 2 * negatives)
    elif entry["id"] == "G2B":
        found.verdict = "rebased" if figure else None
        found.reason = "the area under the curve of each seed under each pattern is in the data of the figure"
    elif entry["id"] == "L3":
        alt = ("full_inner", "full_skip2")
        found.put("L3.auc_alt_skip", span(areas(alt, "20") + areas(alt, "100")),
                  span(areas(alt, "20", "validation") + areas(alt, "100", "validation")))
        for short in rec.CELLS:
            held = [value for pattern in alt for value in (figure.get(f"{pattern}.{short}") or {}).get(
                "by_seed_false_alert_percent") or []]
            before = [fa(pattern, short, "validation")[name] for pattern in alt for name in ("least", "most")]
            found.put(f"L3.fa{short}_percent", span(held), span(before))
        inner = [value for short in rec.CELLS
                 for value in (figure.get(f"inner.{short}") or {}).get("by_seed_false_alert_percent") or []]
        before = [fa("inner", short, "validation")[name] for short in rec.CELLS for name in ("least", "most")]
        found.put("L3.inner_fa_percent", span(inner), span(before))
        held, kept = sorted(areas(("inner",), "100")), sorted(areas(("inner",), "100", "validation"))
        for index in range(SEEDS):
            found.put(f"L3.inner_auc100.{index + 1}", held[index] if index < len(held) else None,
                      kept[index] if index < len(kept) else None)
        found.put("L3.inner_auc20", span(areas(("inner",), "20")), span(areas(("inner",), "20", "validation")))


def _scope(ctx, short, scope, group, name):
    return arm_stats(((block(ctx, "context")[short]["scopes"].get(scope) or {}).get(group) or {}).get(name))


def _range(stats, name):
    values = [item[name] for item in stats]
    return [min(values), max(values)] if values else None


def read_context_arms(ctx, entry, found):
    context = block(ctx, "context")
    names = {"cnn": "reference", "gru_none": "none", "gru_ctx": "mask_time_state"}
    if entry["id"] == "T4":
        table, held_of = {}, None
        for model, name in names.items():
            for short in rec.CELLS:
                for scope in ("seen", "held"):
                    held, before = _scope(ctx, short, scope, "held_out", name), _scope(ctx, short, scope, "validation", name)
                    item = {"tp": _range(held, "detected"), "fa": _range(held, "alerts"),
                            "auc": _range(held, "area_under_curve"), "of": held[0]["target_present"] if held else None,
                            "validation": {"tp": _range(before, "detected"), "fa": _range(before, "alerts"),
                                           "auc": _range(before, "area_under_curve"),
                                           "of": before[0]["target_present"] if before else None}}
                    table[f"{model}.{short}.{scope}"] = item
                    if scope == "seen":
                        held_of = item["of"] or held_of
                        for part in ("tp", "fa", "auc"):
                            found.put(f"T4.{model}.{short}.{part}", item[part], item["validation"][part], of=item["of"])
        found.put("T4.n", held_of, validation=None if held_of is None else 2 * held_of)
        ctx.blocks["table_4"] = table
        found.change.append("Table IV becomes two blocks under one number: the four seen patterns and the four held-out "
                            f"patterns, each of {held_of} windows of a class on held-out trajectories, with the measured "
                            "alerts in place of the constant 46.")
        return
    if entry["id"] == "L4":
        for short in rec.CELLS:
            patterns = context[short]["patterns"].get("inner") or {}
            def areas(group):
                return [item["area_under_curve"] for name in ("none", "mask_time_state")
                        for item in arm_stats((patterns.get(group) or {}).get(name))]
            held, before = areas("held_out"), areas("validation")
            found.put(f"L4.inner_auc{short}", [min(held), max(held)] if held else None,
                      [min(before), max(before)] if before else None)
        held, before = _scope(ctx, "100", "seen", "held_out", "mask_time_state"), \
            _scope(ctx, "100", "seen", "validation", "mask_time_state")
        best = max(held, key=lambda item: item["detected"]) if held else None
        kept = max(before, key=lambda item: item["detected"]) if before else None
        found.put("L4.cond100.tp", None if best is None else best["detected"], None if kept is None else kept["detected"],
                  of=None if best is None else best["target_present"])
        found.put("L4.cond100.fa", None if best is None else best["alerts"], None if kept is None else kept["alerts"])
        return
    if entry["id"] == "L5":
        for short in rec.CELLS:
            def deltas(group, scope="seen"):
                ctx_, none = _scope(ctx, short, scope, group, "mask_time_state"), _scope(ctx, short, scope, group, "none")
                return [100.0 * (one["detected"] / one["target_present"] - two["detected"] / two["target_present"])
                        for one, two in zip(ctx_, none) if one["seed"] == two["seed"]]
            held, before, unseen = deltas("held_out"), deltas("validation"), deltas("held_out", "held")
            for index in range(SEEDS):
                found.put(f"L5.delta{short}.{index + 1}", held[index] if index < len(held) else None,
                          before[index] if index < len(before) else None,
                          held_out_patterns=unseen[index] if index < len(unseen) else None)
            found.said.append(f"{rec.CELLS[short]}: points by seed under the seen patterns {held} and under the held-out "
                              f"patterns {unseen} on held-out entries; on validation {before}")
        return
    for short in rec.CELLS:                                               # L6, the second fit of one seed
        def pair(group):
            again = [item for item in ((context[short]["scopes"].get("seen") or {}).get(group) or {}).get(
                "mask_time_state") or [] if item["which"] == "again"]
            first = [item for item in _scope(ctx, short, "seen", group, "mask_time_state")
                     if again and item["seed"] == again[0]["seed"]]
            return (first[0], again[0]) if first and again else (None, None)
        (one, two), (kept_one, kept_two) = pair("held_out"), pair("validation")

        def points(a, b):
            return None if a is None else 100.0 * abs(a["detected"] - b["detected"]) / a["target_present"]
        if short == "20":
            found.put("L6.first.20", None if one is None else one["detected"], None if kept_one is None else kept_one["detected"],
                      of=None if one is None else one["target_present"])
            found.put("L6.second.20", None if two is None else two["detected"], None if kept_two is None else kept_two["detected"])
            found.put("L6.points.20", points(one, two), points(kept_one, kept_two))
        else:
            found.put("L6.detections.100", None if one is None else abs(one["detected"] - two["detected"]),
                      None if kept_one is None else abs(kept_one["detected"] - kept_two["detected"]))
            found.put("L6.points.100", points(one, two), points(kept_one, kept_two))


def read_decodes(ctx, entry, found):
    total, said = 0, []
    for short in rec.CELLS:
        records = rec.at(ctx.site.summary, f"units.context-{short}.records") or {}
        step = next((value for key, value in records.items() if "context_matrix" in key), None)
        if not step:
            raise RecordError(f"the summary of the campaign holds no record of the stage of context-{short}")
        total += step["decodes"]["decoded"]
        said.append(f"{rec.CELLS[short]}: {step['decodes']['decoded']} of {step['decodes']['planned']}")
    found.put("L2.decodes", total, rebased=False)
    found.said.append("decodes under all eight patterns with the held-out entries, " + "; ".join(said)
                      + ". The figure of the draft is that of the job of I-14 under the four seen patterns")
    found.change.append(f"'354,816 successful CPU/GPU decodes' becomes '{total:,}'.")
    ctx.site.note(ctx.site.records_dir / "campaign_summary.json")


def read_unseen(ctx, entry, found):
    context = block(ctx, "context")
    held = sorted({pattern for short in rec.CELLS for pattern, by in context[short]["patterns"].items()
                   if pattern in rec.HELD_OUT_PATTERNS and by.get("held_out")})
    found.verdict = "corrected" if len(held) == len(rec.HELD_OUT_PATTERNS) else None
    found.reason = f"the held-out patterns {', '.join(held)} are measured on held-out entries; the individual ablations " \
                   "of the mask, the time and the state stay unmeasured"
    found.change.append("'Individual mask/time/state ablations and four unseen patterns remain unmeasured' becomes "
                        "'Individual mask/time/state ablations remain unmeasured', with the sentence on the held-out "
                        "patterns from the second block of Table IV.")


def read_runtime(ctx, entry, found):
    runtime = block(ctx, "runtime")
    for short in rec.CELLS:
        native = runtime[short]["native"]
        found.put(f"X4.native_p50_us.{short}", native["processing_p50_us"]["median"],
                  least=native["processing_p50_us"]["least"], most=native["processing_p50_us"]["most"])
        found.put(f"X4.native_p99_us.{short}", native["processing_p99_us"]["median"],
                  least=native["processing_p99_us"]["least"], most=native["processing_p99_us"]["most"])
        first = native["first_sample_p50_us"]["median"]
        found.put(f"X4.first_sample_ms.{short}", None if first is None else first / 1000.0)
        parity = runtime[short]["parity"]
        found.put(f"X4.parity.{short}", parity["same"] if parity["of"] else None, of=parity["of"],
                  reason=None if parity["of"] else "no window is held by the decisions of both runtimes")
        reference = runtime[short]["reference"]
        found.said.append(
            f"{rec.CELLS[short]}: over {len(runtime[short]['captures'])} captures of three repetitions the native core "
            f"takes {native['processing_p50_us']['least']} to {native['processing_p50_us']['most']} us in the median of a "
            f"capture and the reference {reference['processing_p50_us']['least']} to "
            f"{reference['processing_p50_us']['most']} us; the 99th percentile of a capture of the native core is "
            f"{native['processing_p99_us']['least']} to {native['processing_p99_us']['most']} us, and the value above is "
            f"the median over the captures; the two runtimes agree on {parity['same']} of {parity['of']} windows of the "
            "first repetition" + (f", and differ on {parity['differ']}" if parity["differ"] else ""))


def _timed(found, key, item, name, scale=1.0):
    held = (item or {}).get(name)
    if not item or item.get("status") != "executed" or not held or held["value"] is None:
        found.put(key, reason="no repetition of the collection holds this setting" if not item else
                  f"the setting is {item.get('status')}: {str(item.get('reason'))[:160]}")
        return
    found.put(key, held["value"] * scale, by_repetition=[None if value is None else value * scale
                                                         for value in held["by_repetition"]],
              least=held["least"] * scale, most=held["most"] * scale)


def read_spark(ctx, entry, found):
    settings = block(ctx, "spark")["settings"]
    if entry["id"] == "T5A":
        for number in entry["numbers"]:
            _, column, policy, load, what = number["key"].split(".")
            item = settings.get(f"{column}.{policy}.{load}")
            _timed(found, number["key"], item, {"rx": "receiver_p99_us", "sn": "sensor_p99_us", "ov": "overlap_percent"}[what])
        offered = sorted(key for key, item in settings.items() if item["status"] == "executed"
                         and not any(number["key"].startswith(f"T5A.{key}.") for number in entry["numbers"]))
        if offered:
            found.said.append("settings that the collection holds and the draft does not: " + ", ".join(offered))
        found.change.append("Each cell is the median of three repetitions; the caption says three repetitions in place "
                            "of single-launch validation, and names the workload: eight validation pairs of the "
                            "demonstration set on the staged harness and the declared grant set on the gNB.")
    elif entry["id"] == "X6":
        _timed(found, "X6.staged_mps_f4_percent", settings.get("s20.mps.F4"), "overlap_percent")
        _timed(found, "X6.gnb100_mps_f1_percent", settings.get("g100.mps.F1"), "overlap_percent")
        alone = [key for key in ("s20.mps.F1", "s20.mps.T4") if (settings.get(key) or {}).get("overlap_percent", {}).get("most")]
        found.said.append("an earlier phase or four submissions alone give no overlap on the staged harness in every "
                          "repetition" if not alone else f"overlap that is not zero in a repetition of: {', '.join(alone)}")
    else:                                                               # X8
        item = settings.get("s20.slice.F4") or {}
        released = [(run or {}).get("concurrent") or {} for run in item.get("released") or []]
        skipped = [run.get("skipped") for run in released]
        found.put("X8.skipped", rd.middle(skipped), by_repetition=skipped,
                  of=released[0].get("offered") if released else None)
        total = decoded = 0
        for key, setting in settings.items():
            if setting["column"] == "s20" and setting["status"] == "executed":
                first = (setting.get("released") or [None])[0] or {}
                for arm in first.values():
                    total += arm.get("released") or 0
                    decoded += arm.get("decoded") or 0
        found.put("X8.released", total or None, said="over every arm with a receiver of every setting, first repetition")
        found.put("X8.decoded", decoded or None)


def _station_ratio(settings, key):
    return (settings.get(key) or {}).get("ratio_p99", {}).get("value")


def read_station(ctx, entry, found):
    settings = block(ctx, "station")["settings"]
    identifier = entry["id"]
    if identifier == "T5B":
        for number in entry["numbers"]:
            _, column, policy, load, what = number["key"].split(".")
            _timed(found, number["key"], settings.get(f"{column}.{policy}.{load}"),
                   {"ratio": "ratio_p99", "ov": "overlap_percent"}[what])
        found.change.append("Each cell is the median of three repetitions of its session, each against the receiver-only "
                            "control of the same session; the caption says three repetitions.")
    elif identifier in ("G2C", "A4", "X11"):
        # One submission is stated on the device, from its submission to the completion of its engine: the mark
        # on_device of the sensor's times, which the accepted drivers of I-05 and of I-11 print as "one submission" and
        # from which the page of I-13 holds the figures of the draft. The time to its decision, the mark submission,
        # ends behind the detector and is some tens of microseconds longer: it is stated beside, and is no figure of
        # the draft.
        figure = {}
        for policy in ("slice", "mps", "mig"):
            item = settings.get(f"g100.{policy}.F4") or {}
            figure[policy] = {name: item.get(name) for name in
                              ("on_device_median_us", "on_device_p99_us", "on_device_samples", "submission_median_us",
                               "submission_p99_us", "submission_samples", "sensor_p99_us", "status", "reason")}
            if identifier == "G2C":
                _timed(found, f"G2C.{policy}.median_us", item, "on_device_median_us")
                _timed(found, f"G2C.{policy}.p99_us", item, "on_device_p99_us")
                samples = item.get("on_device_samples") or []
                found.put(f"G2C.{policy}.n", rd.middle(samples), by_repetition=samples)
        ctx.blocks["figure_2c"] = figure
        if identifier == "A4":
            _timed(found, "A4.slice_p99_us", settings.get("g100.slice.F4"), "on_device_p99_us")
            _timed(found, "A4.mig_p99_us", settings.get("g100.mig.F4"), "on_device_p99_us")
        if identifier == "X11":
            tails = [(settings.get(f"g100.mig.{load}") or {}).get("on_device_p99_us", {}).get("value")
                     for load in ("T1", "F1", "F4")]
            found.put("X11.mig_p99_us", [min(tails), max(tails)] if None not in tails else None)
            for policy in ("mps", "slice"):
                _timed(found, f"X11.{policy}_p99_us", settings.get(f"g100.{policy}.F4"), "on_device_p99_us")
            for policy in ("mig", "mps", "slice"):
                item = settings.get(f"g100.{policy}.F4") or {}
                samples = item.get("on_device_samples") or []
                found.put(f"X11.{policy}_n", rd.middle(samples), by_repetition=samples)
                _timed(found, f"X11.{policy}_window_p99_us", item, "sensor_p99_us")
        words = {"slice": "time slicing", "mps": "MPS", "mig": "two instances"}
        for policy in ("slice", "mps", "mig"):
            held = figure[policy]
            device = [(held.get(name) or {}).get("value") for name in ("on_device_median_us", "on_device_p99_us")]
            decided = [(held.get(name) or {}).get("value") for name in ("submission_median_us", "submission_p99_us")]
            if None not in device:
                found.said.append(
                    f"{words[policy]}: one submission on the device, from its submission to the completion of its engine, "
                    f"{device[0]:.1f} us in the median and {device[1]:.1f} us at the 99th percentile"
                    + (f"; to its decision {decided[0]:.1f} and {decided[1]:.1f} us, which is no figure of the draft"
                       if None not in decided else ""))
    elif identifier == "X9":
        for key, name in (("X9.slice_g20_percent", "g20.slice.F4"), ("X9.slice_g100_percent", "g100.slice.F4")):
            ratio = _station_ratio(settings, name)
            found.put(key, None if ratio is None else 100.0 * (ratio - 1.0))
        found.put("X9.slice_s20_ratio", _station_ratio(settings, "s20.slice.F4"))
        for key, policy in (("X9.mps_within_percent", "mps"), ("X9.mig_within_percent", "mig")):
            ratios = [_station_ratio(settings, f"{column}.{policy}.{load}") for column in ("g20", "g100")
                      for load in ("T1", "F1", "F4")]
            known = [abs(ratio - 1.0) for ratio in ratios if ratio is not None]
            found.put(key, 100.0 * max(known) if known else None,
                      said="the largest distance of the scheduled 99th percentile from its control over the gNB settings")
    elif identifier == "X10":
        item = settings.get("g100.slice.F4")
        _timed(found, "X10.capture_only_p99_us", item, "capture_only_p99_us")
        _timed(found, "X10.concurrent_p99_us", item, "receiver_p99_us")


def read_station_layout(ctx, entry, found):
    study = rec.load(ctx.root / "experiments/infocom_ws/station/station.json")
    ctx.site.note(ctx.root / "experiments/infocom_ws/station/station.json")
    roles = rec.at(study, "layout.roles") or {}
    profiles = sorted({item.get("profile") for item in roles.values() if isinstance(item, dict)})
    found.put("B9.instances", len(roles) or None)
    found.put("B9.profile", profiles[0] if len(profiles) == 1 else None)
    memory = sorted({item.get("min_memory_mib") for item in roles.values() if isinstance(item, dict)})
    found.said.append(f"the declared layout: {roles}; the least memory of an instance that the study asks: {memory}")
    for key in ("B9.gb10_sm", "B9.gb300_sm", "B9.instance_sm", "B9.instance_mib"):
        found.put(key, verdict="kept", reason="a figure of the inventory of a host, as the pages of the station and of "
                  "the sharing controls state it and the sessions of the station record it")
    stated, missing = _pages(ctx, {"pages": ["docs/integration/STATION.md", "docs/interfaces/MIG_BRIDGE.md",
                                             "docs/interfaces/GPU_SHARING.md"],
                                   "figures": ["3g.126gb", "152", "48 multiprocessors", "126,976", "72 multiprocessors"]})
    found.said.append(f"stated in the pages: {', '.join(stated) or 'none'}; not stated as printed: {', '.join(missing) or 'none'}")


def read_settings(ctx, entry, found):
    spark, station = block(ctx, "spark")["settings"], block(ctx, "station")["settings"]
    by_host = {name: [item for item in settings.values() if item["status"] == "executed"]
               for name, settings in (("the Spark", spark), ("the station", station))}
    executed = by_host["the Spark"] + by_host["the station"]
    overlap = [item for item in executed if (item.get("overlap_percent") or {}).get("value")]
    blocked = [cell["id"] for cell in ctx.site.cells if cell["family"] == "F7" and cell["status"] == "blocked"]
    drawn = sum(1 for column in COLUMNS for policy, load in SPARK_ROWS if f"{column}.{policy}.{load}" in spark
                and spark[f"{column}.{policy}.{load}"]["status"] == "executed") \
        + sum(1 for column in COLUMNS for policy, load in STATION_ROWS if f"{column}.{policy}.{load}" in station
              and station[f"{column}.{policy}.{load}"]["status"] == "executed")
    if entry["id"] == "A5":
        found.put("A5.settings", len(executed), in_the_table=drawn)
    else:
        found.put("X5.settings", len(executed), in_the_table=drawn)
        found.put("X5.with_overlap", len(overlap))
        found.put("X5.blocked_static", len(blocked))
    found.said.append(f"{len(executed)} executed settings, {len(by_host['the Spark'])} on the Spark and "
                      f"{len(by_host['the station'])} on the station, of which {drawn} are cells of Table V; {len(overlap)} "
                      f"with a median overlap that is not zero; the blocked cells of the static assignment: "
                      f"{', '.join(blocked)}")


def read_no_ranking(ctx, entry, found):
    found.verdict = "corrected"
    found.reason = "the rows are of three repetitions and no longer of single launches; the sentence still ranks no policy"
    found.change.append("'the single launches do not establish a universal policy ranking' becomes 'three repetitions "
                        "do not establish a universal policy ranking'.")


def read_receivers(ctx, entry, found):
    """The frozen chain of DeepSig-OCUDU on the estimates of the second receiver, by channel filter."""
    framework = block(ctx, "framework")
    for name, rows in sorted(framework["cnn"].items()):
        held = rows["held_out"]
        if held:
            found.said.append(f"CNN, {name}: detected {_range(held, 'detected')} of {held[0]['target_present']} and alerts "
                              f"{_range(held, 'alerts')} of {held[0]['target_absent']} over the seeds, median "
                              f"{over_seeds(held, 'detected')['median']} and {over_seeds(held, 'alerts')['median']}")
    found.said.append(f"the record of the unit counts {framework['opportunities']} opportunities by group, under the labels "
                      f"{framework['record'].get('label')}: the acceptance of I-16 found that it counts twice what the "
                      "plan states, and the reduction says what the record counts")
    found.verdict = "closed" if any(rows["held_out"] for rows in framework["cnn"].values()) else None
    found.reason = "the scoring across the receivers is formed on held-out entries, by channel filter, under the label " \
                   "functional"
    found.change.append("'Cross-receiver scoring awaits an evaluation-code fix' is replaced by the result: the detections "
                        "and the alerts of the frozen CNN on the second receiver's least squares and on its filtered "
                        "estimate are those of the lines above, by channel filter, at the thresholds that were frozen on "
                        "DeepSig-OCUDU, under the label functional. The sentence states the counts and ranks no receiver.")


def read_framework(ctx, entry, found):
    read_acceptance(ctx, entry, found)
    try:
        framework = block(ctx, "framework")
    except RecordError as error:
        found.said.append(f"beside: the record of framework-100 was not read ({error})")
        return
    if framework["beside"]:
        found.said.append("beside, in the record of framework-100: " + "; ".join(f"{path} = {value}"
                                                                                for path, value in framework["beside"][:16]))
    if entry["id"] == "X13":
        try:
            by = block(ctx, "fidelity")["100"]["by"]
            level = next((value for key, value in sorted(by.items()) if key.startswith("snr_db=30")), None)
            if level:
                found.said.append(f"beside, the stages of DeepSig-OCUDU at 30 dB at ota_100mhz in the collection: "
                                  f"{rec.at(level, 'o2_pilot_ls.error_db')} dB for the pilot least squares and "
                                  f"{rec.at(level, 'o3_executed.error_db')} dB for its estimate")
        except RecordError as error:
            found.said.append(f"beside: the fidelity record was not read ({error})")


def read_blocked_reason(ctx, entry, found):
    reasons = sorted({str(cell.get("reason")) for cell in ctx.site.cells
                      if cell["status"] == "blocked" and cell["run"]["axes"].get("host") == "aerial_framework"})
    held = [reason for reason in reasons if "TensorRT" in reason]
    found.verdict = "confirmed" if held else "corrected"
    found.reason = "the reason of the blocked cells of the second receiver on the station: " + (held or reasons or ["none"])[0][:400]


def read_figure_1(ctx, entry, found):
    found.verdict = "open"
    found.reason = "drawn outside the tree by the owner; its caption names four stages, two receivers and the three " \
                   "sharing policies of the station, which the frozen protocol holds"


def read_limits(ctx, entry, found):
    found.verdict = "open"
    found.reason = "the sentences of the conclusion are the owner's"
    found.change.append("What the collection moves in the sentence on the limits: held-out trajectories and allocations, "
                        "the scoring across the receivers and repeated tails are measured, and 'development validation' "
                        "and 'single timing launches' no longer bound the evidence. What stays: one simulated room family, "
                        "a recurrent fit that does not repeat from its seed, the individual ablations of the context, and "
                        "no radio on the air.")


def read_published(ctx, entry, found):
    held = [item for item in ctx.published.get("figures") or [] if entry["id"] in (item.get("entries") or [])]
    ctx.site.note(ctx.manuscript / rd.PUBLISHED_FILE)
    if not held:
        found.reason = f"no figure of {rd.PUBLISHED_FILE} names this entry: it was not read again in its publication"
        return
    verdicts = [item.get("verdict", "confirmed") for item in held]
    found.verdict = next((name for name in ("corrected", "qualified") if name in verdicts), "confirmed")
    found.reason = "read again in its publication: " + "; ".join(f"{item['source']}, on {item['read']}" for item in held)
    for item in held:
        found.said.append(f"{item['id']}: the publication states: {item['found']}")
        if item.get("change"):
            found.change.append(item["change"])


def reference_rows(text):
    """The rows of the references of the draft in the reference ledger: {number: (reference, sentence, day read)}."""
    made = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if len(cells) >= 4 and cells[0].startswith("[") and cells[0].strip("[]").isdigit():
            made[int(cells[0].strip("[]"))] = (cells[1], cells[2], cells[3])
    return made


def read_references(ctx, entry, found):
    page = ctx.root / "docs/research/REFERENCES.md"
    text = page.read_text(encoding="utf-8")
    ctx.site.note(page)
    wanted = int(entry["numbers"][0]["draft"])
    rows = reference_rows(text)
    whole = [number for number in range(1, wanted + 1) if number in rows and all(rows[number])
             and rd.DAY.match(rows[number][2][:10])]
    thin = sorted(set(range(1, wanted + 1)) - set(whole))
    found.put("R1.references", len(whole) or None, rebased=False,
              reason=None if whole else "the reference ledger holds no row of the references of the draft")
    found.said.append(f"the reference ledger holds {len(whole)} of the {wanted} references of the draft, each with the "
                      "sentence that it supports and the day on which it was read")
    if thin:
        found.said.append("without a row, without the sentence that it supports or without the day of its reading: "
                          + ", ".join(f"[{number}]" for number in thin))


READERS = {
    "constants": read_constants, "retained": read_retained, "rests_on": read_rests_on,
    "evaluation_state": read_evaluation_state, "split": read_split, "acceptance": read_acceptance, "service": read_service,
    "table_1": read_table_1, "derived_t1": read_derived_t1, "table_2": read_table_2, "table_3a": read_table_3a,
    "long_window": read_long_window, "table_3b": read_table_3b, "noise_levels": read_noise_levels,
    "position": read_position, "srs_pair": read_srs_pair, "srs_configurations": read_srs_configurations,
    "bitwise": read_bitwise, "fidelity": read_fidelity, "census": read_census, "context_reference": read_context_reference,
    "context_arms": read_context_arms, "decodes": read_decodes, "unseen": read_unseen, "runtime": read_runtime,
    "spark": read_spark, "station": read_station, "station_layout": read_station_layout, "settings": read_settings,
    "no_ranking": read_no_ranking, "receivers": read_receivers, "framework": read_framework,
    "blocked_reason": read_blocked_reason, "figure_1": read_figure_1, "limits": read_limits, "published": read_published,
    "references": read_references,
}


# ---------------------------------------------------------------- the comparisons of the frozen protocol
FITTED = ("cnn",)            # a chain whose fit does not repeat from its seed: a difference stands beside its spread


def _framework_key(parts):
    """The arm and the channel filter that the name of a cell of the second receiver ends with: (arm, filter word)."""
    tail = parts[parts.index("framework") + 1:]
    return tail[0], (tail[1] if len(tail) > 1 else "identity")


def sensing_of(ctx, cell_id):
    """The rows that realize a planned cell of sensing quality: {"rows": by group, "chain": ..., "target": ...} or a reason."""
    parts = cell_id.split("-")
    family, short = parts[0], parts[1]
    try:
        if family in ("f1", "f2", "f10"):
            cnn = block(ctx, "cnn")[short]
            if family == "f2":
                trained = {"executed": "o3", "matched": "o2", "ideal": "o0"}[parts[2]]
                return {"rows": cnn[f"{trained}.o3"], "chain": "cnn"}
            if family == "f10":
                return {"rows": cnn["o3.o3"], "chain": "cnn", "unpaired": True}
            arm = parts[3]
            if parts[2] == "cnn":
                return {"rows": cnn[f"{arm}.{arm}"], "chain": "cnn"}
            if arm == "o0":
                return {"reason": "the oracle row of the stored channel is no file of scores"}
            return {"rows": block(ctx, "linear")[short][f"p8.{arm}"]["rule_2"], "chain": "linear"}
        if family == "f3":
            return {"rows": block(ctx, "sources")[short]["-".join(parts[2:])], "chain": "linear", "unpaired": True}
        if family == "f4":
            srs = block(ctx, "srs")[short]
            tag = parts[2] if parts[2].startswith("i") and parts[2][1:].isdigit() else "i32"
            if parts[-1] == "project":
                return {"rows": srs["project"].get(f"{tag}.entry"), "chain": "linear"}
            name = "at_point" if tag == "i32" else "entry"
            arm = parts[-1] if tag == "i32" else name
            held = srs["sdk"].get(f"{tag}.{arm}")
            if not held:
                reason = srs["blocked"].get(parts[-1] if tag == "i32" else tag) or {}
                return {"reason": "blocked by the released chain: " + str(reason.get("held_out") or reason.get("validation")
                                                                           or "no record of this arm")[:240]}
            return {"sdk": held, "chain": "sdk"}
        if family == "f9":
            if parts[2] == "deepsig":
                return {"rows": block(ctx, "cnn")["100"][f"{parts[3]}.{parts[3]}"], "chain": "cnn"}
            arm, word = _framework_key(parts)
            return {"rows": block(ctx, "framework")["cnn"][f"{word}.{arm}"], "chain": "cnn"}
        if family == "f13":
            tag = parts[2]
            if "framework" in parts:
                arm, word = _framework_key(parts)
                return {"rows": block(ctx, "framework")["linear"][f"{word}.{tag}.{arm}"], "chain": "linear"}
            return {"rows": _linear_cell(block(ctx, "linear"), short, tag, parts[3]), "chain": "linear"}
        if family == "f14":
            detector = parts[2]
            if "framework" in parts:
                arm, word = _framework_key(parts)
                if detector == "cnn":
                    return {"rows": block(ctx, "framework")["cnn"][f"{word}.{arm}"], "chain": "cnn"}
                name = {value: key for key, value in STATISTICS.items()}[detector]
                return {"rows": block(ctx, "framework")["statistics"][f"{word}.{name}.{arm}"], "chain": "statistics"}
            arm = "-".join(parts[3:])
            if detector == "cnn":
                cnn = block(ctx, "cnn")[short]
                return {"rows": cnn["deployed"] if arm == "o3-deployed" else cnn[f"{arm}.{arm}"], "chain": "cnn"}
            name = {value: key for key, value in STATISTICS.items()}[detector]
            return {"rows": block(ctx, "statistics")[short][f"{name}.{arm}"], "chain": "statistics"}
    except (KeyError, IndexError, ValueError) as error:
        return {"reason": f"no row of the collection realizes this cell ({type(error).__name__}: {error})"}
    except RecordError as error:
        return {"reason": str(error)}
    return {"reason": "no reader of the reduction realizes a cell of this family"}


def _tallies(ctx, item):
    if "tallies" in item:
        return item["tallies"]
    row = ctx.row_of.get(item["file"])
    return row.tallies(item["threshold"])


def _counts(item):
    return {"detected": item["detected"], "target_present": item["target_present"], "alerts": item["alerts"],
            "target_absent": item["target_absent"], "seed": item.get("seed"),
            "area_under_curve": item.get("area_under_curve"), "reported_by": item.get("reported_by")}


def compare_rows(ctx, mine, theirs, unpaired=False):
    """Two lists of rows, seed by seed where both hold seeds: the difference of each share with its interval."""
    if len(mine) == len(theirs):
        couples = list(zip(mine, theirs))
    elif len(theirs) == 1:
        couples = [(item, theirs[0]) for item in mine]
    elif len(mine) == 1:
        couples = [(mine[0], item) for item in theirs]
    else:
        middle_of = lambda items: sorted(items, key=lambda item: item["detected"])[(len(items) - 1) // 2]  # noqa: E731
        couples = [(middle_of(mine), middle_of(theirs))]
    made = []
    for one, two in couples:
        first, second = _tallies(ctx, one), _tallies(ctx, two)
        shared = set(first) & set(second)
        how = rd.unpaired_difference if unpaired or not shared else rd.paired_difference
        made.append({"row": _counts(one), "control": _counts(two),
                     "detected": how(first, second, ctx.sampling, "detected"),
                     "alerts": how(first, second, ctx.sampling, "alerts")})
    return made


def decide(ctx, pairs, chains, spread, descriptive=False):
    """The decision of one comparison by the rules of the protocol, with what it rests on."""
    differences = [pair["detected"]["difference"] for pair in pairs]
    intervals = [pair["detected"]["interval"] for pair in pairs]
    if not pairs or None in differences or None in intervals:
        return {"decision": "no interval", "why": "a row of the pair holds no episode with a target-present window"}
    by_area = any(pair["row"]["reported_by"] != "count" or pair["control"]["reported_by"] != "count" for pair in pairs)
    excludes = [interval[0] > 0 or interval[1] < 0 for interval in intervals]
    one_sign = len({value > 0 for value in differences}) == 1
    made = {"interval_excludes_zero": excludes, "one_sign": one_sign}
    if by_area:
        areas = [(pair["row"]["area_under_curve"], pair["control"]["area_under_curve"]) for pair in pairs]
        return dict(made, decision="stated by the area under the curve",
                    why="the count of a row of this pair rests on the reading of a tie: no count is compared",
                    areas_under_curve=areas)
    if descriptive:
        return dict(made, decision="descriptive", why="the two rows are of two sets, separately calibrated and unpaired: "
                    "the interval is of two independent resamplings, and the difference ranks nothing")
    if any(chain in FITTED for chain in chains):
        if spread is None:
            return dict(made, decision="none", spread=None,
                        why="the spread of a fit of this chain was not formed, and no difference is claimed without it")
        claimed = cp.claims_difference(differences, intervals, spread)
        return dict(made, decision="difference" if claimed["claimed"] else "none", spread=spread,
                    exceeds_spread=claimed["exceeds_spread"],
                    why="larger than the spread of a fit in every seed, its interval excludes zero in every seed, one sign"
                    if claimed["claimed"] else (claimed["why_not"] or "not larger than the spread of a fit in every seed, "
                                                "or its interval holds zero in a seed, or the seeds disagree in sign"))
    claimed = all(excludes) and one_sign
    return dict(made, decision="difference" if claimed else "none", spread=0.0,
                why="the fit of this chain is deterministic, so the rule of the spread of a fit does not apply: the "
                    "decision is that of the interval of the protocol")


def sensing_finding(ctx, comparison, scope):
    row, control = sensing_of(ctx, comparison["row"]), sensing_of(ctx, comparison["control"])
    made = {"id": comparison["id"], "family": comparison["family"], "claim": comparison["claim"], "scope": scope,
            "row": comparison["row"], "control": comparison["control"], "varies": comparison["varies"]}
    for name, found in (("row", row), ("control", control)):
        if "reason" in found:
            blocked = found["reason"].startswith("blocked by")
            return dict(made, decision="blocked" if blocked else "not formed",
                        why=f"the {name} {comparison[name]}: {found['reason']}")
    if "sdk" in row or "sdk" in control:
        return _sdk_finding(ctx, made, row, control)
    mine, theirs = (row["rows"] or {}).get("held_out") or [], (control["rows"] or {}).get("held_out") or []
    if not mine or not theirs:
        return dict(made, decision="not formed", why="a cell of the pair holds no row on held-out entries")
    unpaired = bool(row.get("unpaired") or control.get("unpaired"))
    pairs = compare_rows(ctx, mine, theirs, unpaired)
    spread = None
    if "cnn" in (row["chain"], control["chain"]):
        short = comparison["row"].split("-")[1]
        spread = rec.at(ctx.blocks.get("cnn") or {}, f"{short}.spread_of_a_fit.detected_share")
    found = decide(ctx, pairs, (row["chain"], control["chain"]), spread, unpaired)
    effect = rd.middle([pair["detected"]["difference"] for pair in pairs])
    return dict(made, pairs=pairs, effect={"detected_share": effect,
                                           "alert_share": rd.middle([pair["alerts"]["difference"] for pair in pairs])},
                denominators={"target_present": mine[0]["target_present"], "target_absent": mine[0]["target_absent"],
                              "control_target_present": theirs[0]["target_present"]}, **found)


def _sdk_finding(ctx, made, row, control):
    """A pair of the released chain and this project's chain: counts, and an interval where both hold their windows."""
    def side(found):
        if "sdk" in found:
            held = found["sdk"].get("held_out") or {}
            counts = _sdk_counts(held)
            return {"detected": counts[0], "target_present": counts[1], "alerts": counts[2], "target_absent": counts[3],
                    "tallies": held.get("tallies"),
                    "detected_whose_absent_partner_alerts": held.get("detected_whose_absent_partner_alerts")}
        rows = (found["rows"] or {}).get("held_out") or []
        if not rows:
            return None
        return dict(_counts(rows[0]), tallies=_tallies(ctx, rows[0]))
    one, two = side(row), side(control)
    if not one or not two or one["detected"] is None or two["detected"] is None:
        return dict(made, decision="not formed", why="a chain of the pair holds no count on held-out entries")
    difference = one["detected"] / one["target_present"] - two["detected"] / two["target_present"]
    ceiling = one["detected"] == one["target_present"] and two["detected"] == two["target_present"]
    interval = rd.paired_difference(one["tallies"], two["tallies"], ctx.sampling) if one["tallies"] and two["tallies"] else None
    show = lambda item: {key: value for key, value in item.items() if key != "tallies"}  # noqa: E731
    made.update(pairs=[{"row": show(one), "control": show(two), "detected": interval or {"difference": difference,
                                                                                         "interval": None}}],
                effect={"detected_share": difference},
                denominators={"target_present": one["target_present"], "target_absent": one["target_absent"]})
    if ceiling:
        return dict(made, decision="none", why="both chains are at their ceiling at this entry, and no sentence ranks them")
    if interval is None or interval["interval"] is None:
        return dict(made, decision="stated without an interval",
                    why="the record of an arm of the released chain holds its counts and not its windows")
    return dict(made, decision=rd.decision_of(interval["interval"]),
                why="the interval of the paired difference over the episodes that both chains decided")


def context_findings(ctx, comparison):
    """The pair mask_time_state against none of F12 at one cell, in every scope that the freeze declared."""
    short = comparison["row"].split("-")[1]
    context = block(ctx, "context")[short]
    made = []
    for scope in comparison["scopes"]:
        base = {"id": comparison["id"], "family": "F12", "claim": comparison["claim"], "scope": scope,
                "row": comparison["row"], "control": comparison["control"], "varies": comparison["varies"]}
        if scope in ("seen_patterns", "held_out_patterns"):
            held = (context["scopes"].get("seen" if scope == "seen_patterns" else "held") or {}).get("held_out") or {}
        else:
            held = (context["patterns"].get(scope) or {}).get("held_out") or {}
        mine, theirs = arm_stats(held.get("mask_time_state")), arm_stats(held.get("none"))
        again = arm_stats(held.get("mask_time_state"), "again")
        if not mine or not theirs:
            made.append(dict(base, decision="not formed", why="an arm holds no row in this scope on held-out entries"))
            continue
        pairs = compare_rows(ctx, mine, theirs)
        spread = None
        if again:
            first = [item for item in mine if item["seed"] == again[0]["seed"]]
            if first and first[0]["target_present"]:
                spread = abs(first[0]["detected"] - again[0]["detected"]) / first[0]["target_present"]
        found = decide(ctx, pairs, ("cnn",), spread)
        made.append(dict(base, pairs=pairs, spread_of_a_fit=spread,
                         effect={"detected_share": rd.middle([pair["detected"]["difference"] for pair in pairs]),
                                 "alert_share": rd.middle([pair["alerts"]["difference"] for pair in pairs])},
                         denominators={"target_present": mine[0]["target_present"],
                                       "target_absent": mine[0]["target_absent"]}, **found))
    return made


def _column_of(cell_id):
    parts = cell_id.split("-")
    return ("g" if "monolithic" in parts else "s") + parts[1]


def _levels_for(ctx, item):
    """The declared deadlines and the derived level of the sensor of one setting, each against its distribution."""
    if not item or item.get("status") != "executed":
        return None
    sensor = {"p99_us": item["sensor_p99_us"]["value"], "longest_us": item["sensor_longest_us"]["most"]}
    made = {name: rd.within_level(sensor, level["us"]) for name, level in ctx.site.levels["sensing_deadlines"].items()}
    receiver = "staged_harness" if item["receiver_kind"] == "staged_harness" else "gnb_of_record"
    host = {"spark": "spark-ecf8", "station": "ai-ran-foundry"}[item["host"]]
    name = f"{host}:{item.get('state') or 'full_device'}:{receiver}"
    derived = rec.at(ctx.site.derived or {}, f"hosts.{name}.{item['cell']}.sensing_deadline.us") \
        if (ctx.site.derived or {}).get("hosts", {}).get(name) else None
    made["derived"] = rd.within_level(sensor, derived) if derived is not None else \
        {"level_us": None, "said": "the freeze holds no derived level of the sensing deadline at this host, state, "
                                   "receiver and cell: its reader finds no sample there"}
    return made


def _brief(item):
    if not item or item.get("status") != "executed":
        return {"status": (item or {}).get("status", "not held by a repetition"), "reason": (item or {}).get("reason")}
    return {name: item[name] for name in ("host", "state", "column", "policy", "setting", "repetitions", "receiver_p99_us",
                                          "receiver_median_us", "control_p99_us", "ratio_p99", "sensor_p99_us",
                                          "sensor_median_us", "overlap_percent", "sensor_samples", "control_arm")}


def timed_finding(ctx, comparison):
    """One comparison of a family of execution: both settings over three repetitions, with each deadline."""
    family, row, control = comparison["family"], comparison["row"], comparison["control"]
    made = {"id": comparison["id"], "family": family, "claim": comparison["claim"], "scope": "set", "row": row,
            "control": control, "varies": comparison["varies"], "deadlines": comparison["deadlines"]}
    said = "three repetitions give a range and no interval over episodes: the effect is described, and no policy is ranked"
    if family == "F5":
        short = row.split("-")[1]
        runtime = block(ctx, "runtime")[short]
        native, reference = runtime["native"], runtime["reference"]
        one, two = reference["processing_p50_us"]["median"], native["processing_p50_us"]["median"]
        levels = {name: {runtime_: rd.within_level({"p99_us": found["processing_p99_us"]["most"]}, level["us"])
                         for runtime_, found in (("reference", reference), ("native", native))}
                  for name, level in ctx.site.levels["sensing_deadlines"].items()}
        return dict(made, effect={"reference_over_native_median": None if not one or not two else one / two,
                                  "reference": reference, "native": native}, at=levels, decision="described", why=said,
                    denominators={"captures": len(runtime["captures"])})
    host = "station" if "station" in row else "spark"
    settings = block(ctx, host)["settings"]
    column = _column_of(row)
    policies = {"mps_default": "mps", "mps_priority": "prio", "mps_thread_pct": "pct", "time_slicing": "slice",
                "mig": "mig", "mps": "mps"}

    def named(cell_id, default="mps"):
        tail = cell_id.split("-")[-1]
        return policies.get(tail, default)
    if family == "F6":
        item = settings.get(f"{column}.mps.T1")
        if not item or item["status"] != "executed":
            return dict(made, decision="not formed", why=f"no repetition holds the setting {column}.mps.T1")
        ratios = [None if not a or not b else a / b for a, b in zip(item["capture_only_p99_us"]["by_repetition"],
                                                                    item["control_p99_us"]["by_repetition"])]
        return dict(made, effect={"capture_only_over_tap_off_p99": _repetitions(ratios),
                                  "capture_only_p99_us": item["capture_only_p99_us"],
                                  "tap_off_p99_us": item["control_p99_us"]}, decision="described", why=said,
                    denominators={"samples": item["receiver_samples"]})
    if family == "F8":
        mine, theirs = settings.get(f"{column}.mps.T1"), settings.get(f"{_column_of(control)}.mps.T1")
    elif "spark" in control and "station" in row:
        other = block(ctx, "spark")["settings"]
        mine, theirs = settings.get(f"{column}.mps.F4"), other.get(f"{_column_of(control)}.mps.F4")
        said = "each row is read against the receiver-only control of its own session, and no row of the station is " \
               "paired with a row of the Spark: the two own-control ratios stand side by side and are not compared"
    else:
        mine, theirs = settings.get(f"{column}.{named(row)}.F4"), settings.get(f"{_column_of(control)}.{named(control)}.F4")
    if not mine or not theirs or mine.get("status") != "executed" or theirs.get("status") != "executed":
        return dict(made, decision="not formed", why="a setting of the pair is held by no repetition of the collection",
                    row_setting=_brief(mine), control_setting=_brief(theirs))
    effect = {"receiver_p99_ratio_to_own_control": [mine["ratio_p99"]["value"], theirs["ratio_p99"]["value"]],
              "sensor_p99_us": [mine["sensor_p99_us"]["value"], theirs["sensor_p99_us"]["value"]],
              "overlap_percent": [mine["overlap_percent"]["value"], theirs["overlap_percent"]["value"]]}
    return dict(made, row_setting=_brief(mine), control_setting=_brief(theirs), effect=effect,
                at={"row": _levels_for(ctx, mine), "control": _levels_for(ctx, theirs)}, decision="described", why=said,
                denominators={"repetitions": [mine["executed"], theirs["executed"]],
                              "sensor_samples": [mine["sensor_samples"], theirs["sensor_samples"]]})


def findings_of(ctx):
    """Every comparison of the frozen protocol, each stated in every scope and at every deadline that it declared."""
    made = []
    for comparison in ctx.site.protocol["comparisons"]:
        try:
            if comparison["family"] == "F12":
                made += context_findings(ctx, comparison)
            elif comparison["family"] in ("F5", "F6", "F7", "F8", "F11"):
                made.append(timed_finding(ctx, comparison))
            else:
                made += [sensing_finding(ctx, comparison, scope) for scope in comparison["scopes"]]
        except FAULTS as error:
            made.append({"id": comparison["id"], "family": comparison["family"], "claim": comparison["claim"],
                         "scope": "set", "row": comparison["row"], "control": comparison["control"],
                         "decision": "not formed", "why": fault(error)})
    stated = sum(max(1, len(item.get("deadlines") or [])) for item in made)
    declared = cp.count_comparisons(ctx.site.protocol["comparisons"])
    counts = {}
    for item in made:
        counts[item["decision"]] = counts.get(item["decision"], 0) + 1
    return {"schema": rd.FINDINGS_SCHEMA, "index": rd.INDEX, "protocol_seal": ctx.site.seal(),
            "declared": {"comparisons": declared["comparisons"], "stated": declared["stated"]},
            "formed": {"comparisons": len({item["id"] for item in made}), "stated": stated, "by_decision": counts},
            "rule": ctx.site.protocol["decision_rule"], "resampling": ctx.sampling,
            "spread_rule": ctx.site.protocol["campaign"]["spread"]["rule"],
            "note": "The comparisons of the frozen record and no others. A decision is difference or none by the rules of "
                    "the protocol; descriptive, described and stated by the area under the curve are rows that the rules "
                    "do not rank; not formed names what the collection does not hold. Nothing exploratory is in this file.",
            "findings": made}


# ---------------------------------------------------------------- the reduction
def strip_tallies(value):
    """A block as metrics.json holds it: without the tallies by episode, which the intervals were formed from."""
    if isinstance(value, dict):
        return {key: strip_tallies(item) for key, item in value.items() if key != "tallies"}
    if isinstance(value, list):
        return [strip_tallies(item) for item in value]
    return value


def check_order(ctx, asks):
    """What must hold before a count on a held-out entry is formed. Returns (facts, problems)."""
    problems, facts = [], {}
    ledger = Path(rd.MANUSCRIPT_DIR) / rd.LEDGER_FILE
    status, text = asks(ctx.root, "status", "--porcelain", "--", ledger.as_posix())
    if status != 0:
        problems.append("this tree holds no Git metadata, so no commit holds the ledger: the reduction of record runs in "
                        "a checkout")
    elif text.strip():
        problems.append(f"{ledger} is not as a commit holds it ({text.strip()[:60]}): the ledger is committed before a "
                        "count on a held-out entry is formed")
    else:
        _, commit = asks(ctx.root, "log", "-1", "--format=%H", "--", ledger.as_posix())
        facts["ledger_commit"] = commit.strip() or None
        if not facts["ledger_commit"]:
            problems.append(f"no commit holds {ledger}")
    slot, now = ctx.site.protocol["reduction"], code_sha256(ctx.root)
    facts["reduction_sha256"] = now
    if slot.get("path") != SLOT_PATH or slot.get("sha256") != now:
        problems.append(f"the slot of the reduction in the protocol holds {str(slot.get('sha256'))[:16]} and the files of "
                        f"the reduction have the hash {now[:16]}: python scripts/ws_reduce.py slot --write, and commit it "
                        "before a number is reduced")
    return facts, problems


def bind(ctx, index):
    """Every file that the reduction read below a unit of the dataset, against the line of the index that names it."""
    table, facts = index
    made = {"in_the_index": 0, "same": 0, "differ": [], "not_in_the_index": 0, "outside_the_dataset": 0}
    for name, sha256 in sorted(ctx.site.read.items()):
        if "/units/" not in name or "/job/" not in name:
            made["outside_the_dataset"] += 1
            continue
        held = table.get(name)
        if held is None:
            made["not_in_the_index"] += 1
        else:
            made["in_the_index"] += 1
            if held[0] == sha256:
                made["same"] += 1
            else:
                made["differ"].append(name)
    return {"schema": rd.BINDING_SCHEMA, "index": rd.INDEX, "dataset_index": facts, "files_read": len(ctx.site.read),
            "bound": made, "files": dict(sorted(ctx.site.read.items())),
            "note": "Every file that the reduction opened, by hash. A file of a unit of the dataset is held against the "
                    "line of the index that names it; a summary of a decide step, a split table and a record of a stage "
                    "that the lists declare no pattern for are read and are no line of the index."}


def reduce(ctx, index=None):
    """The whole reduction: (metrics, findings, verdicts, binding). Nothing is written."""
    ctx.row_of = {}
    try:
        for row in ctx.rows.rows:
            ctx.row_of[row.file] = row
    except RecordError as error:
        ctx.problems.append(str(error))
    numbers, entries, bound = {}, [], {}
    for entry in ctx.ledger["entries"]:
        ctx.site.used = set()
        found = Found()
        try:
            READERS[entry["reader"]](ctx, entry, found)
            problem = None
        except FAULTS as error:
            problem = fault(error)
        used, ctx.site.used = sorted(ctx.site.used), None
        verdicts = []
        for number in entry["numbers"]:
            item = found.numbers.get(number["key"])
            verdict, why = rd.number_verdict(entry["kind"], number, item)
            verdicts.append(verdict)
            numbers[number["key"]] = dict(item or {}, draft=number["draft"], form=number["form"],
                                          rounding=number["rounding"], verdict=verdict,
                                          reason=why or (item or {}).get("reason") or problem)
        verdict = rd.entry_verdict(entry, verdicts, found.verdict)
        if entry.get("open_item") in rd.OWNERS and verdict is None:
            verdict = "open"
        units = [unit for unit in entry.get("units") or []]
        inputs = {name: ctx.site.read[name] for name in used}
        for unit in units:
            held = {name: sha for name, sha in ctx.site.read.items() if f"/units/{unit}/" in name}
            if held:
                inputs[f"unit:{unit}"] = sha256_of(held)
        bound[entry["id"]] = {"runs": sorted(set(found.runs) | set(units)), "inputs": inputs}
        entries.append({"id": entry["id"], "kind": entry["kind"], "verdict": verdict,
                        "reason": found.reason or problem or None, "said": found.said, "change": found.change,
                        "numbers": {number["key"]: numbers[number["key"]]["verdict"] for number in entry["numbers"]},
                        "inputs": sorted(inputs), "open_item": entry.get("open_item")})
    rests_on(ctx.ledger, entries, bound)
    findings = findings_of(ctx)
    ledger_sha = rec.file_sha256(ctx.manuscript / rd.LEDGER_FILE)
    counts = {name: sum(1 for item in entries if item["verdict"] == name) for name in rd.VERDICTS}
    verdicts = {"schema": rd.VERDICTS_SCHEMA, "index": rd.INDEX, "ledger_sha256": ledger_sha, "counts": counts,
                "without_a_verdict": [item["id"] for item in entries if item["verdict"] is None], "entries": entries,
                "open_items": [dict(item, entries_verdicts={name: next((e["verdict"] for e in entries if e["id"] == name),
                                                                        None) for name in item.get("entries") or []})
                               for item in ctx.ledger["open_items"]]}
    blocks = {name: strip_tallies(value) for name, value in sorted(ctx.blocks.items())}
    metrics = {"schema": rd.METRICS_SCHEMA, "index": rd.INDEX, "selector": rd.SELECTOR,
               "protocol": {"seal": ctx.site.seal(), "tag": ctx.site.protocol["seal"]["tag"],
                            "version": ctx.site.protocol["version"]},
               "ledger_sha256": ledger_sha, "reduction_sha256": code_sha256(ctx.root), "resampling": ctx.sampling,
               "levels": {"radio_allowance_us": ctx.site.levels["radio_allowance"]["us"],
                          "d_slot_us": ctx.site.levels["sensing_deadlines"]["d_slot"]["us"],
                          "d_period_us": ctx.site.levels["sensing_deadlines"]["d_period"]["us"]},
               "rows": {"read": len(ctx.rows.rows), "steps": ctx.rows.steps,
                        "held_out": sum(row.group == "held_out" for row in ctx.rows.rows),
                        "by_area_under_curve": sum(1 for row in ctx.rows.rows if row.group == "held_out"
                                                   and row.metrics(None, None, ctx.allowed)["reported_by"] != "count")},
               "conditions": ctx.conditions.said, "numbers": numbers, "blocks": blocks,
               "sessions": [{key: session.get(key) for key in ("session", "host", "state", "list", "units", "began_utc",
                                                               "ended_utc", "timed_samples")}
                            for session in rec.sessions(ctx.site)],
               "problems": sorted(set(ctx.problems)),
               "note": "Formed from the records of the collection by a tool that launches nothing. It holds no time, "
                       "host or commit, so that two reductions of the same records are the same bytes."}
    binding = bind(ctx, index) if index is not None else None
    return metrics, findings, verdicts, binding, bound


def outcome_lines(ctx):
    """One line for every eligible window of every held-out row, and one for every capture of a radio."""
    for row in ctx.rows.rows:
        if row.group != "held_out":
            continue
        for window, label, pair, score in zip(row.windows or [None] * len(row.scores), row.labels, row.pairs, row.scores):
            decision = "no_score" if score is None else "alert" if score > row.threshold else "no_alert"
            yield {"schema": rd.OUTCOME_SCHEMA, "kind": "sensing", "unit": row.unit, "cell": row.cell,
                   "adapter": row.adapter, "label": row.label, "artifact": row.id, "arm": row.arm, "window": window,
                   "episode": pair, "target": label, "score": score, "threshold": row.threshold, "decision": decision}
    for short, cell in rec.CELLS.items():
        for unit in (f"pusch-{short}", f"context-{short}"):
            record = rec.load_or_none(ctx.site.job(unit) / cell / "replay.json") or {}
            for capture in record.get("captures") or []:
                decodes = capture.get("decodes") or {}
                yield {"schema": rd.OUTCOME_SCHEMA, "kind": "radio", "unit": unit, "cell": cell,
                       "capture": capture.get("name"), "group": capture.get("role"),
                       "planned": decodes.get("planned"), "decoded": decodes.get("decoded")}


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")
    return path


def cmd_reduce(ctx, args, asks=git):
    facts, problems = check_order(ctx, asks)
    if problems and not args.unheld:
        for problem in problems:
            ctx.say(f"ws_reduce: {problem}")
        return 2
    ctx.say(f"ws_reduce: the ledger is held by the commit {str(facts.get('ledger_commit'))[:12]}; reading the index")
    index = rec.index_table(ctx.site.records_dir / cp.DATASET_FILE, rec.small_record) if not args.no_index else None
    metrics, findings, verdicts, binding, bound = reduce(ctx, index)
    ctx.bound = bound
    left = verdicts["without_a_verdict"]
    ctx.say(f"ws_reduce: {len(verdicts['entries'])} entries: "
            + ", ".join(f"{count} {name}" for name, count in verdicts["counts"].items() if count)
            + (f"; without a verdict: {', '.join(left)}" if left else ""))
    ctx.say(f"ws_reduce: {findings['formed']['comparisons']} of {findings['declared']['comparisons']} comparisons formed, "
            f"stated {findings['formed']['stated']} times: {findings['formed']['by_decision']}")
    for problem in metrics["problems"][:12]:
        ctx.say(f"ws_reduce: NOT READ: {problem}")
    if binding is not None and binding["bound"]["differ"]:
        ctx.say(f"ws_reduce: {len(binding['bound']['differ'])} file(s) have another hash than the index names, first "
                f"{binding['bound']['differ'][0]}")
    if not args.write:
        ctx.say("ws_reduce: nothing was written: --write writes the records of the reduction")
        return 0
    write_text(ctx.tree_out(rd.METRICS_FILE), dump(metrics))
    write_text(ctx.tree_out(rd.FINDINGS_FILE), dump(findings))
    write_text(ctx.tree_out(rd.VERDICTS_FILE), dump(verdicts))
    write_text(ctx.tree_out(rd.BINDING_FILE), dump(binding or {"schema": rd.BINDING_SCHEMA, "index": rd.INDEX,
                                                               "bound": None, "files": dict(sorted(ctx.site.read.items()))}))
    write_text(ctx.tree_out("bound.json"), dump(bound))
    out = ctx.reduction_out()
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out / rd.OUTCOMES_FILE, "w", encoding="ascii") as handle:
        for line in outcome_lines(ctx):
            handle.write(json.dumps(line, sort_keys=True) + "\n")
            count += 1
    write_text(out / "run.json", dump({"schema": "ws-reduction-run/v1", "utc": utc_now(), "host": platform.node(),
                                       "commit": asks(ctx.root, "rev-parse", "HEAD")[1], "order": facts,
                                       "outcomes": {"file": rd.OUTCOMES_FILE, "lines": count,
                                                    "sha256": rec.file_sha256(out / rd.OUTCOMES_FILE)},
                                       "sha256": {name: rec.file_sha256(ctx.tree_out(name)) for name in
                                                  (rd.METRICS_FILE, rd.FINDINGS_FILE, rd.VERDICTS_FILE, rd.BINDING_FILE)}}))
    ctx.say(f"ws_reduce: wrote {rd.METRICS_FILE}, {rd.FINDINGS_FILE}, {rd.VERDICTS_FILE} and {rd.BINDING_FILE} to "
            f"{ctx.tree_out(rd.METRICS_FILE).parent}, and {count} outcome lines to "
            f"{out / rd.OUTCOMES_FILE}")
    return 0


# ---------------------------------------------------------------- the recipes: tables and the figure
FORBIDDEN = ("open(", "import os", "import pathlib", "from pathlib", "subprocess", "import json", "import glob",
             "radio.jsonl", "submissions.jsonl", "results/")


def load_recipes(root):
    """The recipes of the tree, refused where their source could open a file: a recipe reads the reduction alone."""
    path = Path(root) / RECIPES
    source = path.read_text(encoding="ascii")
    named = [word for word in FORBIDDEN if word in source]
    if named:
        raise ReductionError(f"{RECIPES} names {named[0]!r}: a recipe is handed the reduction and opens no file, and a "
                             "recipe that opens a raw log is refused")
    spec = importlib.util.spec_from_file_location("ws_recipes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def csv_text(rows):
    def cell(value):
        text = "" if value is None else repr(value) if isinstance(value, float) else str(value)
        return '"' + text.replace('"', '""') + '"' if any(mark in text for mark in ',"\n') else text
    return "".join(",".join(cell(value) for value in row) + "\n" for row in rows)


def cmd_draw(ctx, args):
    metrics_path = ctx.tree_out(rd.METRICS_FILE)
    rd.recipe_input(metrics_path)
    metrics = rec.load(metrics_path)
    recipes = load_recipes(ctx.root)
    out = ctx.notes_out()
    inputs = {rd.METRICS_FILE: rec.file_sha256(metrics_path),
              rd.LEDGER_FILE: rec.file_sha256(ctx.manuscript / rd.LEDGER_FILE),
              rd.PUBLISHED_FILE: rec.file_sha256(ctx.manuscript / rd.PUBLISHED_FILE),
              RECIPES: rec.file_sha256(ctx.root / RECIPES)}
    records, made = [], {}
    for item in ctx.plan["items"] + [ctx.plan["beside"]]:
        if not item["drawn"]:
            records.append(rd.figure_record(item, {}, {}, None, None, deterministic=True))
            ctx.say(f"ws_reduce: {item['id']}: not drawn by the tree: {item['shows'][:100]}")
            continue
        found = recipes.RECIPES[item["recipe"]](metrics, ctx.ledger, ctx.published)
        texts = {item["files"]["tex"]: found["tex"], item["files"]["data"]: csv_text(found["rows"])}
        outputs = {name: text_sha256(text) for name, text in texts.items()}
        made.update(texts)
        if item["kind"] == "figure":
            rd.check_width(item["width_in"])
            if args.write:
                target = out / item["files"]["vector"]
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    width, _ = recipes.draw_figure_2(found["rows"], target)
                    rd.check_width(width)
                    outputs[item["files"]["vector"]] = rec.file_sha256(target)
                except ImportError as error:
                    ctx.say(f"ws_reduce: {item['id']}: the vector file was not written: {error}. The environment of the "
                            "study holds matplotlib: make env-full")
                    outputs[item["files"]["vector"]] = None
        records.append(rd.figure_record(item, inputs, outputs, None, None))
    if not args.write:
        ctx.say(f"ws_reduce: {len(made)} files of {len(records)} recipes were formed and not written: --write")
        return 0
    for name, text in made.items():
        write_text(out / name, text)
    write_text(ctx.tree_out(rd.FIGURES_FILE), dump({"schema": "ws-figures/v1", "index": rd.INDEX, "records": records}))
    ctx.say(f"ws_reduce: wrote {len(made)} files of the recipes to {out}, and {rd.FIGURES_FILE}")
    return 0


# ---------------------------------------------------------------- the notes for the manuscript
def _shown(found, form):
    """What a record gives for a number of the ledger, as the text takes it."""
    return rd.shown_measured(found.get("value"), form, found.get("rounding"))


def _of(found, form):
    """The denominator of a count, where its reader formed one."""
    return f" of {found['of']:,}" if form == "count" and isinstance(found.get("of"), int) else ""


def like_for_like(ctx, numbers):
    """The reading that no gate makes, as a list: every number whose validation value is not the value of the draft.

    A row of sensing quality is stated on held-out entries, and the same row on the validation
    entries of the collection is the figure of the draft formed again. Where the two differ by
    more than the rounding of the draft, either the estimate that the receiver executed moved a
    few decisions, or the reader formed another row than the draft states: an arm, a target or a
    selection of models. The list is read before a number is written into the text.
    """
    rows, same = [], 0
    for entry in ctx.ledger["entries"]:
        for number in entry["numbers"]:
            found = numbers.get(number["key"]) or {}
            if found.get("validation") is None or number["form"] == "text":
                continue
            if rd.compare(number["draft"], found["validation"], number["rounding"]):
                same += 1
                continue
            rows.append(f"| `{number['key']}` | {entry['id']} | {rd.shown_draft(number)} | "
                        f"{rd.shown_measured(found['validation'], number['form'], number['rounding'])} | "
                        f"{_shown(found, number['form'])} |")
    lines = ["", "## Like for like: where the validation value is not the value of the draft", "",
             f"{same} of {same + len(rows)} numbers that are stated on held-out entries have a validation value in the "
             "collection that is the value of the draft at its rounding. The others are below. A row of the estimate that "
             "the receiver executed moves by a few decisions from one replay to the next; a larger distance says that "
             "the row which was read is not the row which the draft states, and is read against the page of the step "
             "that first measured it before its value is written.", "",
             "| Number | Entry | Draft | Validation, like for like | Held-out |", "|---|---|---|---|---|"]
    return lines + (rows or ["| (none) | | | | |"])


def notes_text(ctx, metrics, verdicts, findings):
    held = {item["id"]: item for item in verdicts["entries"]}
    numbers = metrics["numbers"]
    lines = ["# Notes for the manuscript: what the collection gives every statement of the draft", "",
             f"Formed by `scripts/ws_reduce.py` from the reduction of protocol W version {metrics['protocol']['version']}, "
             f"seal `{metrics['protocol']['seal'][:16]}`, tag `{metrics['protocol']['tag']}`. The ledger is "
             f"`{rd.MANUSCRIPT_DIR}/{rd.LEDGER_FILE}`, `{metrics['ledger_sha256'][:16]}`: the value of every number of the "
             "draft of 2026-12-14, written before a count on a held-out entry was formed.", "",
             "A row of sensing quality is stated on held-out trajectories, at the threshold that validation froze, with the "
             "same row on the validation entries of the collection beside it: that second value is the like-for-like check "
             "of the figure of the draft. A timed row is the median of three repetitions.", "", "## Summary", "",
             "| Verdict | Entries |", "|---|---|"]
    lines += [f"| {name} | {count} |" for name, count in verdicts["counts"].items()]
    if verdicts["without_a_verdict"]:
        lines += ["", "**Without a verdict, each with its reason below:** " + ", ".join(verdicts["without_a_verdict"])]
    lines += ["", "## The open items of the draft", "", "| Id | Where | The draft says | State | Entries |", "|---|---|---|---|---|"]
    for item in verdicts["open_items"]:
        said = ", ".join(f"{name} {verdict}" for name, verdict in item["entries_verdicts"].items())
        lines.append(f"| {item['id']} | {item['where']} | {item['draft']} | {item['state']} | {said} |")
    moved = ("corrected", "rebased", "qualified", "withdrawn")
    lines += ["", "## What changes in the text, in the order of the draft", "",
              "Every number whose verdict is corrected, rebased, qualified or withdrawn: the value of the draft and the "
              "value to write. `\\ws{KEY}` of `numbers.tex` prints the value to write, with the key of the first column. A "
              "number that is not in this table stands as the draft prints it.", "",
              "| Number | Entry | Section | Draft | Write | Verdict |", "|---|---|---|---|---|---|"]
    count = 0
    for entry in ctx.ledger["entries"]:
        for number in entry["numbers"]:
            found = numbers.get(number["key"]) or {}
            if found.get("verdict") not in moved:
                continue
            count += 1
            write = _shown(found, number["form"]) + _of(found, number["form"]) if found.get("value") is not None \
                else "withdrawn"
            lines.append(f"| `{number['key']}` | {entry['id']} | {entry['section']} | "
                         f"{rd.shown_draft(number)} | {write} | {found['verdict']} |")
    if not count:
        lines.append("| (none) | | | | | |")
    lines += like_for_like(ctx, numbers)
    lines += ["", "## The sentences, cells and captions to change, in the order of the draft", ""]
    for entry in ctx.ledger["entries"]:
        for text in held[entry["id"]]["change"]:
            lines.append(f"- **{entry['id']}** ({entry['section']}, {entry['title']}): {text}")
    lines += ["", "The tables are written whole beside these notes, `tables/table_1.tex` to `tables/table_5.tex`, in the "
              "column order of the draft, and Figure 2 as `figure_2.pdf` with its caption in `figure_2.tex`: a table or "
              "the figure is replaced as a whole and no cell is typed by hand."]
    section = None
    for entry in ctx.ledger["entries"]:
        if entry["section"] != section:
            section = entry["section"]
            lines += ["", f"## Section {section}" if section not in ("abstract", "figures", "references") else
                      f"## {section.capitalize()}"]
        item = held[entry["id"]]
        lines += ["", f"### {entry['id']}: {entry['title']}", "",
                  f"- **Verdict: {item['verdict'] or 'none'}.** {item['reason'] or ''}".rstrip(),
                  f"- **The draft states:** {entry['states']}", f"- **Read from:** {entry['read_from']}"]
        if entry["numbers"]:
            lines += ["", "| Number | Draft | The record gives | Validation, like for like | Verdict |", "|---|---|---|---|---|"]
            for number in entry["numbers"]:
                found = numbers.get(number["key"]) or {}
                given = _shown(found, number["form"]) + _of(found, number["form"]) if found.get("value") is not None \
                    else "--"
                before = rd.shown_measured(found["validation"], number["form"], number["rounding"]) \
                    if found.get("validation") is not None else ""
                why = f" ({found['reason']})" if found.get("reason") and found.get("verdict") in (None, "kept") else ""
                lines.append(f"| `{number['key']}` | {rd.shown_draft(number)} | {given} | {before} | "
                             f"{found.get('verdict') or 'none'}{why} |")
        if item["said"]:
            lines += [""] + [f"- {text}" for text in item["said"]]
        if item["change"]:
            lines += ["", "**To change in the text:**"] + [f"- {text}" for text in item["change"]]
    lines += ["", "## The findings: the comparisons of the frozen protocol", "",
              f"{findings['formed']['comparisons']} of {findings['declared']['comparisons']} comparisons, stated "
              f"{findings['formed']['stated']} times of {findings['declared']['stated']}. The table holds "
              f"{len(findings['findings'])} rows, one for each scope of a comparison, and a row that names a deadline is "
              "stated at each of its deadlines. By the decision of a row: "
              + ", ".join(f"{count} {name}" for name, count in sorted(findings["formed"]["by_decision"].items())) + ".", "",
              "| Comparison | Scope | Effect on the detected share | Interval, by seed | Decision | Why |", "|---|---|---|---|---|---|"]
    for item in findings["findings"]:
        effect = (item.get("effect") or {}).get("detected_share")
        intervals = "; ".join("[" + ", ".join(f"{100 * part:+.2f}" for part in pair["detected"]["interval"]) + "]"
                              for pair in item.get("pairs") or [] if (pair.get("detected") or {}).get("interval"))
        lines.append(f"| `{item['id']}` | {item.get('scope')} | "
                     f"{'' if effect is None else f'{100 * effect:+.2f} points'} | {intervals} | {item['decision']} | "
                     f"{str(item.get('why') or '')[:220]} |")
    if metrics["problems"]:
        lines += ["", "## What was not read", ""] + [f"- {text}" for text in metrics["problems"]]
    return "\n".join(lines) + "\n"


def macro_numbers(metrics):
    made = {}
    for key, found in metrics["numbers"].items():
        if found.get("value") is None or "{" in str(found["value"]):
            continue
        made[key] = _shown(found, found.get("form") or "value")
        if found.get("validation") is not None:
            made[key + ".validation"] = rd.shown_measured(found["validation"], found.get("form") or "value",
                                                          found.get("rounding"))
    return made


def cmd_notes(ctx, args, asks=git):
    metrics, verdicts, findings = (rec.load(ctx.tree_out(name)) for name in (rd.METRICS_FILE, rd.VERDICTS_FILE,
                                                                             rd.FINDINGS_FILE))
    texts = {"notes.md": notes_text(ctx, metrics, verdicts, findings),
             "numbers.tex": "\n".join(rd.macro_lines(macro_numbers(metrics))) + "\n",
             "not_claimed.md": "# What the paper does not claim\n\n" + "".join(
                 f"- {line}\n" for line in rd.NOT_CLAIMED if line not in rd.NOT_CLAIMED_RECORD_ONLY)}
    record = {"schema": rd.NOTES_SCHEMA, "index": rd.INDEX, "files": {name: text_sha256(text) for name, text in texts.items()}}
    if not args.write:
        ctx.say(f"ws_reduce: the notes were formed and not written: {', '.join(texts)}: --write")
        return 0
    out = ctx.notes_out()
    for name, text in texts.items():
        write_text(out / name, text)
    write_text(ctx.tree_out("notes.json"), dump(record))
    every = {path.relative_to(out).as_posix(): rec.file_sha256(path) for path in sorted(out.rglob("*"))
             if path.is_file() and path.name != "manifest.json"}
    index = ctx.site.records_dir / cp.DATASET_FILE
    first = rec.first_line(index)
    write_text(out / "manifest.json", dump({
        "schema": rd.NOTES_SCHEMA, "index": rd.INDEX, "utc": utc_now(), "host": platform.node(),
        "commit": asks(ctx.root, "rev-parse", "HEAD")[1], "protocol_seal": metrics["protocol"]["seal"],
        "ledger_sha256": metrics["ledger_sha256"],
        "dataset_index_sha256": None if rd.is_lfs_pointer(first) or not index.is_file() else rec.file_sha256(index),
        "files": every}))
    ctx.say(f"ws_reduce: wrote the notes for the manuscript to {out}: {', '.join(sorted(every))}")
    return 0


# ---------------------------------------------------------------- the claim map and the slots of the protocol
def environment_entries(ctx, claims):
    """The entries of the tables of the accepted environment, bound to the runs of record where this host holds them."""
    import ws_tables

    config = ws_tables.load_config(ctx.root / ws_tables.DEFAULT_CONFIG)
    found = ws_tables.inputs(config, ctx.site.runs)
    made = []
    for entry in claims["entries"]:
        if not entry["id"].startswith("table.e."):
            continue
        name = entry["id"].rsplit(".", 1)[1]
        inputs = {}
        for item in found:
            if item["table"] != name:
                continue
            path = ctx.site.runs / item["run"] / item["file"]
            if item["file"] == "summary.txt" and item["state"] == "ACCEPTED" and path.is_file():
                inputs[f"{item['run']}/summary.txt"] = rec.file_sha256(path)
            elif ws.SHA256.match(str(item["state"])):
                inputs[f"{item['run']}/{item['file']}"] = item["state"]
        made.append(dict(entry, state="bound" if inputs else "declared", inputs_sha256=inputs or None))
    return made


def index_sha256_of(ctx):
    """The hash of the index of the dataset of this tree, or None where a pointer of Git LFS stands in its place."""
    path = ctx.site.records_dir / cp.DATASET_FILE
    if not path.is_file() or rd.is_lfs_pointer(rec.first_line(path)):
        return None
    return rec.file_sha256(path)


def publication_entry(ctx):
    """The entry of the claim map for the footnote on the dataset, where the owner wrote the record of the upload."""
    path = ctx.manuscript / rd.PUBLICATION_FILE
    if not path.is_file():
        return None
    index = index_sha256_of(ctx)
    facts = rd.check_publication(rec.load(path), index)
    return {"id": "ms.footnote_1", "kind": "number", "claim": "E", "cells": [], "state": "bound",
            "runs": [f"dataset:{facts['version']}"],
            "inputs_sha256": {rd.PUBLICATION_FILE: rec.file_sha256(path), cp.DATASET_FILE: index},
            "source": "scripts/ws_reduce.py, the record of the publication that the owner wrote behind the upload",
            "note": f"footnote 1: {facts['address']}, version {facts['version']} of {facts['date']}, {facts['licence']}"}


def cmd_publication(ctx, args):
    """The record of the publication of the dataset: checked against the index of the tree, or written for the owner."""
    path, index = ctx.manuscript / rd.PUBLICATION_FILE, index_sha256_of(ctx)
    if index is None:
        ctx.say("ws_reduce: the index of the dataset is not in this tree, or a pointer of Git LFS stands in its place: "
                "git lfs install && git lfs pull")
        return 2
    if args.address:
        if not args.manifest or not Path(args.manifest).is_file():
            ctx.say("ws_reduce: the record of the publication holds every line of MANIFEST.sha256 of the packed dataset: "
                    "--manifest FILE")
            return 2
        lines = [line.strip() for line in Path(args.manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
        record = {"schema": rd.PUBLICATION_SCHEMA, "index": rd.INDEX, "address": args.address,
                  "version": args.version or "1", "date": args.date or utc_now()[:10], "licence": args.licence or "CC BY 4.0",
                  "dataset_index_sha256": index, "protocol_seal": ctx.site.seal(),
                  "tag": ctx.site.protocol["seal"]["tag"], "manifest": lines}
        facts = rd.check_publication(record, index)
        if not args.write:
            ctx.say(f"ws_reduce: the record of the publication was formed and not written: {facts}: --write")
            return 0
        write_text(path, dump(record))
    elif not path.is_file():
        ctx.say(f"ws_reduce: {rd.PUBLICATION_FILE} is not written: the open item of footnote 1 stays the owner's. Behind "
                "the upload: python scripts/ws_reduce.py publication --address https://... --version N --licence NAME "
                "--manifest MANIFEST.sha256 --write")
        return 1
    facts = rd.check_publication(rec.load(path), index)
    ctx.say(f"ws_reduce: the dataset is published at {facts['address']}, version {facts['version']} of {facts['date']}, "
            f"under {facts['licence']}, with {facts['files']} files in its manifest, packed from the index of this tree, "
            f"{index[:16]}")
    ctx.say(f"ws_reduce: footnote 1 of the manuscript: Dataset: {facts['address']} (version {facts['version']}, "
            f"protocol tag {ctx.site.protocol['seal']['tag']}).")
    ctx.say("ws_reduce: the claim map binds the footnote at the next: make ws-reduce")
    return 0


def cmd_claims(ctx, args):
    verdicts, bound = rec.load(ctx.tree_out(rd.VERDICTS_FILE)), rec.load(ctx.tree_out("bound.json"))
    claims = rec.load(ctx.site.records_dir / ws.CLAIMS_FILE)
    families = {family["id"]: family["claim"] for family in ctx.site.protocol["families"]}
    metrics_sha = rec.file_sha256(ctx.tree_out(rd.METRICS_FILE))
    ledger_sha = rec.file_sha256(ctx.manuscript / rd.LEDGER_FILE)
    for name, item in bound.items():
        item["runs"] = sorted(set(item["runs"]) | {f"reduction:{metrics_sha[:16]}"})
        item["inputs"] = dict(item["inputs"], **{rd.LEDGER_FILE: ledger_sha, rd.METRICS_FILE: metrics_sha})
    entries = environment_entries(ctx, claims) + rd.claim_entries(ctx.ledger, verdicts, bound, families)
    footnote = publication_entry(ctx)
    if footnote:
        entries.append(footnote)
    for entry in entries:
        entry["inputs_sha256"] = None if entry["inputs_sha256"] is None else \
            {key: value for key, value in entry["inputs_sha256"].items() if ws.SHA256.match(str(value))}
        if entry.get("label") is None:
            entry.pop("label", None)
    declared = [entry["id"] for entry in entries if entry["state"] != "bound"]
    made = dict(claims, status="draft" if declared else "frozen", entries=entries, not_claimed=list(rd.NOT_CLAIMED),
                note="Bound by implementation index I-17: every entry of the ledger of the manuscript is an entry of this "
                     "map, with the units and the runs it was read from and the hash of its inputs. A number without an "
                     "entry is not in the paper.")
    facts = ws.check_claims(made, ctx.site.protocol)
    ctx.say(f"ws_reduce: the claim map holds {facts['entries']} entries, {facts['bound']} bound"
            + (f"; declared and not bound: {', '.join(declared[:8])}: the map stays a draft" if declared else
               "; it is frozen"))
    if not args.write:
        ctx.say("ws_reduce: nothing was written: --write")
        return 0 if not declared else DRAFT
    path = ctx.tree_out(ws.CLAIMS_FILE) if ctx.into else ctx.site.records_dir / ws.CLAIMS_FILE
    write_text(path, record_text(made))
    if not ctx.into:
        protocol = rec.load(ctx.site.records_dir / ws.PROTOCOL_FILE)
        protocol["records"]["claims"]["sha256"] = rec.file_sha256(path)
        write_text(ctx.site.records_dir / ws.PROTOCOL_FILE, record_text(protocol))
        ws.check_records(ws.Records(ctx.site.records_dir))
        ctx.say("ws_reduce: the hash of the claim map is in its slot of the protocol, whose seal holds: "
                f"{ws.frozen_sha256(protocol)[:16]}")
    return 0 if not declared else DRAFT


def cmd_slot(ctx, args):
    protocol = rec.load(ctx.site.records_dir / ws.PROTOCOL_FILE)
    now, held = code_sha256(ctx.root), protocol["reduction"]
    if held.get("path") == SLOT_PATH and held.get("sha256") == now:
        ctx.say(f"ws_reduce: the slot of the reduction holds the hash of its files, {now[:16]}")
        return 0
    if not args.write:
        ctx.say(f"ws_reduce: the slot holds {str(held.get('sha256'))[:16]} and the files of the reduction have the hash "
                f"{now[:16]}: --write fills it")
        return 1
    protocol["reduction"] = dict(held, path=SLOT_PATH, sha256=now)
    write_text(ctx.site.records_dir / ws.PROTOCOL_FILE, record_text(protocol))
    seal = ws.frozen_sha256(rec.load(ctx.site.records_dir / ws.PROTOCOL_FILE))
    if seal != protocol["seal"]["sha256"]:
        raise ReductionError("filling the slot of the reduction moved the seal of the protocol: nothing is to be committed")
    ctx.say(f"ws_reduce: the slot of the reduction names {SLOT_PATH} by the hash of its {len(CODE)} files, {now[:16]}; the "
            f"seal of the protocol holds, {seal[:16]}. Commit it before a number is reduced")
    return 0


# ---------------------------------------------------------------- plan, probe, status
def cmd_plan(ctx, args):
    ctx.say(f"ws_reduce: the ledger holds {ctx.ledger_facts['entries']} entries, {ctx.ledger_facts['numbers']} numbers and "
            f"{ctx.ledger_facts['open_items']} open items; by kind {ctx.ledger_facts['by_kind']}")
    ctx.say(f"ws_reduce: the figure plan holds {ctx.plan_facts['figures']} figures and {ctx.plan_facts['tables']} tables, "
            f"{ctx.plan_facts['drawn']} drawn by a recipe, approved by {ctx.plan_facts['approved_by']}")
    unknown = sorted({entry["reader"] for entry in ctx.ledger["entries"]} - set(READERS))
    ctx.say(f"ws_reduce: {len(set(entry['reader'] for entry in ctx.ledger['entries']))} readers serve the ledger"
            + (f"; no reader is named {', '.join(unknown)}" if unknown else ""))
    declared = cp.count_comparisons(ctx.site.protocol["comparisons"])
    ctx.say(f"ws_reduce: the frozen protocol declares {declared['comparisons']} comparisons, stated {declared['stated']} "
            f"times, under the seal {ctx.site.seal()[:16]}")
    slot = ctx.site.protocol["reduction"]
    ctx.say(f"ws_reduce: the slot of the reduction holds {str(slot.get('sha256'))[:16]}, and its files have the hash "
            f"{code_sha256(ctx.root)[:16]}")
    load_recipes(ctx.root)
    return 1 if unknown else 0


def cmd_probe(ctx, args):
    """Every reader on the records of this host. It says shapes, files and reasons, and no count of a decision."""
    ctx.sampling["count"] = 8
    metrics, findings, verdicts, _, _ = reduce(ctx, None)
    made = {"schema": "ws-reduction-probe/v1", "index": rd.INDEX, "utc": utc_now(), "host": platform.node(),
            "rows": metrics["rows"], "conditions": metrics["conditions"], "problems": metrics["problems"],
            "blocks": {name: ("not read: " + value["problem"]) if isinstance(value, dict) and "problem" in value else "read"
                       for name, value in sorted(ctx.blocks.items())},
            "entries": [{"id": item["id"], "has_a_verdict": item["verdict"] is not None,
                         "numbers": len(item["numbers"]),
                         "numbers_formed": sum(1 for verdict in item["numbers"].values() if verdict is not None),
                         "reason": None if item["verdict"] is not None else item["reason"]} for item in verdicts["entries"]],
            "comparisons": {"declared": findings["declared"], "formed": findings["formed"]["comparisons"],
                            "not_formed": [f"{item['id']}: {str(item.get('why'))[:200]}" for item in findings["findings"]
                                           if item["decision"] == "not formed"]},
            "files_read": len(ctx.site.read)}
    ctx.say(f"ws_reduce: probe: {made['rows']['read']} rows of scores in {len(made['rows']['steps'])} decide steps, "
            f"{made['files_read']} files read")
    for name, state in made["blocks"].items():
        ctx.say(f"ws_reduce: probe: block {name}: {state[:400]}")
    open_ = [item for item in made["entries"] if not item["has_a_verdict"]]
    short = [item for item in made["entries"] if item["numbers_formed"] < item["numbers"]]
    ctx.say(f"ws_reduce: probe: {len(made['entries']) - len(open_)} of {len(made['entries'])} entries would end with a "
            f"verdict; {len(short)} entries hold a number that no record gave")
    for item in open_:
        ctx.say(f"ws_reduce: probe: {item['id']}: no verdict: {str(item['reason'])[:300]}")
    for item in short:
        ctx.say(f"ws_reduce: probe: {item['id']}: {item['numbers_formed']} of {item['numbers']} numbers formed")
    ctx.say(f"ws_reduce: probe: {made['comparisons']['formed']} of {made['comparisons']['declared']['comparisons']} "
            f"comparisons would be formed; not formed: {len(made['comparisons']['not_formed'])}")
    for text in made["comparisons"]["not_formed"][:24]:
        ctx.say(f"ws_reduce: probe: {text}")
    if args.write:
        write_text(ctx.reduction_out() / "probe.json", dump(made))
    ctx.probe = made
    return 0


def cmd_status(ctx, args):
    for name in (rd.LEDGER_FILE, rd.PLAN_FILE, rd.PUBLISHED_FILE, rd.METRICS_FILE, rd.FINDINGS_FILE, rd.VERDICTS_FILE,
                 rd.BINDING_FILE, rd.FIGURES_FILE, "notes.json", rd.REBUILD_FILE, rd.PUBLICATION_FILE):
        path = ctx.manuscript / name
        ctx.say(f"ws_reduce: {name}: " + (f"{rec.file_sha256(path)[:16]}" if path.is_file() else "not written"))
    slot, claims = ctx.site.protocol["reduction"], rec.load(ctx.site.records_dir / ws.CLAIMS_FILE)
    ctx.say(f"ws_reduce: the slot of the reduction: {str(slot.get('sha256'))[:16]}; the claim map is {claims['status']} with "
            f"{sum(entry['state'] == 'bound' for entry in claims['entries'])} of {len(claims['entries'])} entries bound")
    return 0


# ---------------------------------------------------------------- everything, and everything again
def cmd_all(ctx, args, asks=git):
    """The reduction, the recipes, the notes and the claim map, in their order. A step that refuses ends the run;
    the status is 3 where the claim map stays a draft."""
    for step in (lambda: cmd_reduce(ctx, args, asks), lambda: cmd_draw(ctx, args), lambda: cmd_notes(ctx, args, asks)):
        status = step()
        if status:
            return status
    return cmd_claims(ctx, args)


def cmd_evidence(ctx, args, asks=git, rerun=None):
    """Everything again in a clean checkout of the commit of this tree, and the records of the tree against it."""
    status, text = asks(ctx.root, "status", "--porcelain")
    if status != 0 or text.strip():
        ctx.say("ws_reduce: the rebuild runs on a committed tree: " + (text.strip()[:200] or "this tree holds no Git metadata"))
        return 2
    commit = asks(ctx.root, "rev-parse", "HEAD")[1]
    scratch = Path(tempfile.mkdtemp(prefix="ws-evidence-"))
    clean, into = scratch / "checkout", scratch / "out"
    try:
        made, said = asks(ctx.root, "worktree", "add", "--detach", str(clean), commit)
        if made != 0:
            ctx.say(f"ws_reduce: no clean checkout of {commit[:12]} could be made: {said[:300]}")
            return 2
        index, pointer = ctx.site.records_dir / cp.DATASET_FILE, clean / rec.RECORDS / cp.DATASET_FILE
        first = rec.first_line(pointer)
        if rd.is_lfs_pointer(first):
            wanted = first and pointer.read_text(encoding="ascii").split("sha256:")[1].split()[0]
            if rec.file_sha256(index) != wanted:
                ctx.say("ws_reduce: the index of this tree is not the file that the pointer of the clean checkout names: "
                        "git lfs pull")
                return 2
            shutil.copyfile(index, pointer)     # the file that the pointer names, by its hash
        command = [sys.executable, str(clean / "scripts" / "ws_reduce.py"), "all", "--write", "--into", str(into),
                   "--results", str(ctx.site.results), "--runs", str(ctx.site.runs), "--data", str(ctx.site.data)]
        if args.count:
            command += ["--count", str(args.count)]
        ran = (rerun or subprocess.run)(command, capture_output=True, text=True)
        if ran.returncode not in (0, DRAFT):
            ctx.say(f"ws_reduce: the reduction in the clean checkout ended with the status {ran.returncode}: "
                    + (ran.stdout + ran.stderr)[-900:])
            return 2
        compared, differ = {}, []
        for name in COMPARED + ("notes.json", ws.CLAIMS_FILE):
            mine = (ctx.site.records_dir / name) if name == ws.CLAIMS_FILE else ctx.manuscript / name
            theirs = into / "tree" / name
            same = mine.is_file() and theirs.is_file() and mine.read_bytes() == theirs.read_bytes()
            compared[name] = {"tree": rec.file_sha256(mine) if mine.is_file() else None,
                              "rebuilt": rec.file_sha256(theirs) if theirs.is_file() else None, "same": same}
            if not same:
                differ.append(name)
        record = {"schema": rd.REBUILD_SCHEMA, "index": rd.INDEX, "commit": commit, "utc": utc_now(),
                  "host": platform.node(), "clean_checkout": "a detached worktree of the commit, removed behind the rebuild",
                  "command": "python scripts/ws_reduce.py all --write --into DIR, in the clean checkout, on the records of "
                             "this host", "compared": compared, "same": not differ, "differ": differ,
                  "resampling_count": ctx.sampling["count"]}
        ctx.say("ws_reduce: the rebuild in a clean checkout gave " + ("the bytes of the tree for every record" if not differ
                                                                      else "other bytes for: " + ", ".join(differ)))
        if args.write:
            write_text(ctx.manuscript / rd.REBUILD_FILE, dump(record))
            ctx.say(f"ws_reduce: wrote {rd.REBUILD_FILE}: commit it, and nothing else, before the gate")
        return 0 if not differ else 1
    finally:
        asks(ctx.root, "worktree", "remove", "--force", str(clean))
        shutil.rmtree(scratch, ignore_errors=True)


COMMANDS = {"plan": cmd_plan, "probe": cmd_probe, "slot": cmd_slot, "reduce": cmd_reduce, "draw": cmd_draw,
            "notes": cmd_notes, "claims": cmd_claims, "all": cmd_all, "evidence": cmd_evidence, "status": cmd_status,
            "publication": cmd_publication}


def parser_of():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--write", action="store_true", help="write what the command forms")
    parser.add_argument("--results", help="the results of the campaign, where they do not lie below this tree")
    parser.add_argument("--runs", help="the kept jobs and the runs of record, where they do not lie below this tree")
    parser.add_argument("--data", help="the research sets, where they do not lie below this tree")
    parser.add_argument("--into", help="write every output below this directory and change nothing of the tree")
    parser.add_argument("--count", type=int, help="the resamples of an interval, in place of the count of the protocol: "
                        "for a rehearsal of the tool, and never for the reduction of record")
    parser.add_argument("--no-index", action="store_true", help="bind no file to the index of the dataset: a rehearsal")
    parser.add_argument("--unheld", action="store_true", help="reduce although no commit holds the ledger or the slot: a "
                        "rehearsal, into a directory that --into names")
    parser.add_argument("--address", help="publication: the https address of the published dataset")
    parser.add_argument("--version", help="publication: the version of the published dataset")
    parser.add_argument("--date", help="publication: the day of the upload, as 2026-12-14; today where it is left out")
    parser.add_argument("--licence", help="publication: the licence of the published dataset")
    parser.add_argument("--manifest", help="publication: the file MANIFEST.sha256 of the packed dataset")
    return parser


def main(argv=None, say=None, root=ROOT, asks=git):
    args = parser_of().parse_args(argv)
    say = say or print
    if args.unheld and not args.into:
        say("ws_reduce: --unheld is a rehearsal and writes nothing into the tree: name a directory with --into")
        return 2
    if args.count and not args.into and args.command in ("reduce", "all") and args.write:
        say("ws_reduce: the reduction of record takes the count of the protocol: --count goes with --into")
        return 2
    try:
        ctx = Context(args, say, root)
        command = COMMANDS[args.command]
        if args.command in ("reduce", "notes", "all", "evidence"):
            return command(ctx, args, asks)
        return command(ctx, args)
    except (RecordError, ReductionError, ws.WorkshopError, cp.CampaignError) as error:
        say(f"ws_reduce: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
