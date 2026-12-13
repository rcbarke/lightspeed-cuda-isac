#!/usr/bin/env python3
"""Implementation index I-14 integration driver: the receiver's context (selector causal_encoders).

A lean pass of Sprints 6.5, 6.4 and 6.7 for hypothesis H3: one causal encoder, the entry gru on
the head presence, with the conditioning input on and off, under allocation patterns that a
scheduler makes. The long job of the step is run by scripts/context_matrix.py, outside the
gate, and this driver has two modes:

  probe     (make check-i14) the smallest instance of the job, inside the run directory: the
            grants of every block range through the fixture adapter, a few training and
            validation entries of each PUSCH set under the four seen patterns through the staged
            harness, the reference pair of I-02 under the four held-out patterns, both arms
            fitted with one seed and a few epochs, both exported, every row scored. Its records
            are checked as those of the job are, and the cost of the job is written from what it
            measured
  context   (make accept-i14) reads the directory that the job left: every hash again, every
            count again from the scores, the rows, the pairs, the floors and the registry
            against their checker, and three records of each cell copied into the run

Cases: study (the declared study, the patterns, the cell list and rule 1), job (the probe run,
or the state of the job), records (each cell), refusals (the unit vectors of the card, seeded
into the rows of this run) and, in the mode probe, cost. Nothing is graded on a detection
count: every count is that of the validation windows on which its threshold was frozen. The
floor of rule 14 is a condition in the mode context; a quick check reads a few entries and
writes its figures.

    python tests/integration/causal_encoders.py --config configs/integration/causal_encoders_check.json --plan
    python tests/integration/causal_encoders.py --config configs/integration/causal_encoders.json \\
        --output-dir results/runs/RUN/causal_encoders [--job results/runs/i14-context-HASH]

The driver starts no demonstration and reads no held-out entry of a research set.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import context_matrix as cm  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import context_matrix as tool  # noqa: E402

CONFIG_SCHEMA = "integration-config/causal_encoders/v1"
GRADE_SCHEMA = "integration-grade/v1"
COST_SCHEMA = tool.COST_SCHEMA
INDEX, SELECTOR = cm.INDEX, cm.SELECTOR
MODES = ("probe", "context")
CASES = {"probe": ("study", "job", "records", "refusals", "cost"), "context": ("study", "job", "records", "refusals")}
# The cases that a case needs: where one of them did not pass, the case is not run.
NEEDS = {"job": ("study",), "records": ("study", "job"), "refusals": ("study", "job"), "cost": ("study", "job")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "study", "records", "expect"}
COPIED = ("context_matrix.json", "model_registry.json", "export.json")
SCOPES = (cm.SEEN_SCOPE,) + cm.SEEN
ONNX_TOLERANCE = 1e-3


class ConfigError(ValueError):
    pass


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def load_config(path):
    """The configuration of the step. A file with a base names another file and the fields it replaces."""
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding="ascii"))
        if isinstance(config, dict) and "base" in config:
            merged = json.loads((path.parent / config["base"]).read_text(encoding="ascii"))
            merged.update({key: value for key, value in config.items() if key != "base"})
            config = merged
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX or config["mode"] not in MODES:
        raise ConfigError(f"{path} is no {CONFIG_SCHEMA} object of the selector {SELECTOR}")
    expect = config["expect"]
    if not isinstance(expect, dict) or set(expect) != {"cells", "rows", "by_role", "pairs", "fits"} \
            or list(expect["cells"]) != list(cm.CELL_SHORT) or set(expect["by_role"]) != set(cm.ROLES) \
            or any(type(expect[name]) is not int for name in ("rows", "pairs", "fits")):
        raise ConfigError("expect names both cells, the rows of the matrix of a cell by role, its pairs and its fits")
    return config


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {detail}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def planned_cells(records):
    """The planned cells of the cell list that name this step: {id: cell}."""
    found = {}
    for text in (ROOT / records / ws.CELLS_FILE).read_text(encoding="ascii").splitlines():
        if text.strip():
            cell = json.loads(text)
            if INDEX in cell.get("built_in", []):
                found[cell["id"]] = cell
    return found


def realized_cells():
    """The planned cells that a row of a build realizes at both cells: the rows under the seen patterns together."""
    return sorted(name for cell in cm.CELL_SHORT for arm in cm.ENTRIES + (cm.REFERENCE_LABEL,)
                  for name in cm.cell_ids(cell, arm, cm.SEEN_SCOPE))


def number(value, digits=4):
    return "none" if value is None else format(value, f".{digits}f")


# ---------------------------------------------------------------- study
def run_study(setup, grader):
    name, config = "study", setup["config"]
    plan, study, protocol = tool.resolve(ROOT / config["study"], probe=config["mode"] == "probe")
    setup.update(plan=plan, study=study, protocol=protocol)
    grader.check(name, "declared", True,
                 f"the study {config['study']} {plan['study']['sha256'][:16]} declares both cells on their PUSCH sets, the "
                 f"entry {cm.MODEL} on the head presence under {' and '.join(cm.ENTRIES)}, the seeds {plan['seeds']} with "
                 f"{plan['seed_of_record']} as the seed of record, one budget {plan['budget_sha256'][:16]} in the mode "
                 f"{plan['mode']}, the operating point of rule 2, the floor {study['floor']['value']:g} of rule 14 and "
                 f"{len(study['readings'])} readings of the card for the owner to confirm; plan {plan['sha256'][:16]}")
    patterns = cm.patterns_of(study)
    on_disk = tool.write_patterns(study, check=True)
    wrong = [item for item, found in on_disk if found != "unchanged"]
    held = [item for item, record in patterns.items() if record["held_out"]]
    grader.check(name, "patterns", not wrong and tuple(held) == cm.HELD_OUT,
                 f"the {len(patterns)} allocation-pattern/v1 records of {tool.PATTERNS_DIR} are those that the study "
                 "declares, each with the hash it names: " + "; ".join(
                     f"{item} {record['sha256'][:12]} grants {record['counts']['granted']} of "
                     f"{record['counts']['opportunities']} opportunities" for item, record in patterns.items())
                 + f". Seen: {', '.join(cm.SEEN)}. Held out: {', '.join(held)}" if not wrong else
                 f"the record of the pattern {wrong[0]} in the tree is not the one that the study declares")
    # The unit vector of the card on the range inner, from the plan of the cell demo_20mhz.
    places = {cell: item["ranges"] for cell, item in plan["cells"].items()}
    inner, full = places["demo_20mhz"]["inner"], places["demo_20mhz"]["full"]
    grader.check(name, "ranges", all(set(found) == set(cm.RANGES) for found in places.values()),
                 "; ".join(f"{cell}: " + ", ".join(f"{item} blocks {place['first_block']} to "
                                                   f"{place['first_block'] + place['blocks'] - 1}"
                                                   for item, place in found.items()) for cell, found in places.items())
                 + f". At demo_20mhz the range inner holds {inner['subcarriers']} subcarriers from subcarrier "
                   f"{inner['first_subcarrier']} and {inner['pilots_per_dmrs_symbol']} pilots per DM-RS symbol, where the "
                   f"full allocation holds {full['pilots_per_dmrs_symbol']}")
    counts = []
    for cell, item in plan["cells"].items():
        for item_name, record in patterns.items():
            found = {group: cm.eligible_counts(record, item["pairs"][group]) for group in ws.GROUPS}
            counts.append(f"{cell} {item_name}: " + ", ".join(
                f"{group} {found[group]['windows']['eligible']} of {found[group]['windows']['of']}" for group in ws.GROUPS))
    grader.check(name, "eligible counts", bool(counts),
                 "the eligible windows of every pattern and group follow from the pattern and the split of the set, with "
                 "their denominators, and no entry was opened for them: " + "; ".join(counts))
    planned, realized = planned_cells(config["records"]), realized_cells()
    later = sorted(set(planned) - set(realized))
    grader.check(name, "cell list", set(planned) == set(cm.planned_ids()) and set(realized) <= set(planned),
                 f"the {len(planned)} planned cells of family {cm.FAMILY} name {INDEX}; the {len(realized)} under the seen "
                 f"patterns are each realized by the row of their arm under the seen patterns together, and the "
                 f"{len(later)} under the held-out patterns are realized by no row of a build: they are read under the "
                 "frozen protocol" if set(planned) == set(cm.planned_ids()) and set(realized) <= set(planned) else
                 f"planned and not of this step: {sorted(set(planned) - set(cm.planned_ids()))}; of this step and not "
                 f"planned: {sorted(set(cm.planned_ids()) - set(planned))}")
    reason = dm.check(lambda: ws.check_read("held_out", protocol))
    frozen = protocol["status"] == "frozen"
    refused = {item: dm.check(lambda: cm.check_use(patterns[cm.HELD_OUT[0]], item, protocol)) for item in ws.OPEN_GROUPS}
    fixture = dm.check(lambda: cm.check_use(patterns[cm.HELD_OUT[0]], cm.FIXTURE_GROUP, protocol))
    grader.check(name, "rule 1", (reason is not None or frozen) and all(
        found is not None and cm.HELD_OUT[0] in found for found in refused.values()) and fixture is None,
                 f"protocol {protocol['protocol']} version {protocol['version']} is {protocol['status']}: the job reads "
                 "training and validation entries, " + ("a read of held_out is refused" if reason else
                                                        "held_out is read under its hash alone")
                 + f"; a training or a validation entry under the held-out pattern {cm.HELD_OUT[0]} is refused with its "
                   f"name ({str(refused['training'])[:110]}), and the reference pair of I-02 may be replayed under it")
    return True


# ---------------------------------------------------------------- job
def run_job(setup, grader):
    name, config, plan = "job", setup["config"], setup["plan"]
    if config["mode"] == "probe":
        job, said = setup["out"] / "job", []
        try:
            status = tool.run(plan, setup["study"], setup["protocol"], job, host_held=setup["host_held"],
                              references=setup["references"], say=said.append, source=setup["source_arg"],
                              controls=setup["controls_arg"])
            problem = None
        except (tool.JobError, dm.DomainError, ValueError, OSError, KeyError) as error:
            (setup["out"] / "job-error.txt").write_text(traceback.format_exc())
            status, problem = 1, f"{type(error).__name__}: {error}"
        (setup["out"] / "job.log").write_text("\n".join(said) + "\n")
        setup["job"] = job
        return grader.check(name, "probe", status == 0,
                            f"scripts/context_matrix.py ran the smallest instance of the job in {tool.shown(job)}: the "
                            f"grants of every block range, {plan['take']['training']} training and "
                            f"{plan['take']['validation']} validation entries of each PUSCH set under the "
                            f"{len(cm.SEEN)} seen patterns through the staged harness, the reference pair of I-02 under "
                            f"the {len(cm.HELD_OUT)} held-out patterns, both arms fitted with one seed and "
                            f"{plan['budget']['optimizer']['epochs']} epochs, both exported and every row scored at both "
                            "cells (job.log)" if status == 0 else
                            f"the quick job did not finish: {str(problem)[:600]} (job.log, job-error.txt)")
    job = Path(setup["job_arg"]) if setup["job_arg"] else tool.default_job(plan)
    setup["job"] = job
    state = tool.state(plan, job)
    done = tool.complete(plan, job)
    known = tool.read_json(job / "job.json") if (job / "job.json").is_file() else {}
    same = known.get("plan", {}).get("sha256") == plan["sha256"]
    approval = tool.read_approval()
    if approval is not None and approval.get("binding_sha256") == tool.binding_of(plan):
        grader.note(name, f"the cost of this job was approved by {approval['approved_by']} at {approval['utc']}, about "
                          f"{approval['cost']['hours']:.1f} h ({tool.APPROVAL})")
    else:
        grader.note(name, f"no recorded approval binds this study ({tool.APPROVAL}): python scripts/context_matrix.py run "
                          "refuses to launch a stage without one")
    return grader.check(name, "complete", done and same,
                        f"the job of the plan {plan['sha256'][:16]} in {tool.shown(job)} is complete: "
                        + "; ".join(f"{cell} " + ", ".join(stage for stage in tool.STAGES if found[stage])
                                    for cell, found in state.items())
                        + f"; it ran on {known.get('host')} at the commit {str(known.get('commit'))[:12]}"
                        if done and same else
                        f"{tool.shown(job)} holds no complete job of the plan {plan['sha256'][:16]}: "
                        + "; ".join(f"{cell} lacks " + (", ".join(stage for stage in tool.STAGES if not found[stage])
                                                       or "nothing") for cell, found in state.items())
                        + ". Run it: python scripts/context_matrix.py run")


# ---------------------------------------------------------------- records
def burst_facts(pattern, slot_ms, slots):
    """What the histories of one member must look like under a pattern: {records: windows}, and the gaps in ms."""
    counts, gaps = {}, set()
    for period in range(pattern["periods"]):
        granted = cm.window_slots(pattern, period)
        if granted:
            counts[len(granted)] = counts.get(len(granted), 0) + 1
            gaps.update(round((slots[second] - slots[first]) * slot_ms, 6) for first, second in zip(granted, granted[1:]))
    return counts, sorted(gaps)


def check_cell(setup, grader, cell):
    from ocudu_cuda_isac.episodes import grant as grants
    from ocudu_cuda_isac.sensing import causal

    name, plan, study, job = "records", setup["plan"], setup["study"], setup["job"]
    item, where = plan["cells"][cell], job / cell
    quick = plan["mode"] == "probe"
    patterns = cm.patterns_of(study)
    held, replay, function, fits, export, matrix = (tool.read_json(where / tool.RECORDS[stage]) for stage in tool.STAGES)
    registry = tool.read_json(where / tool.REGISTRY_FILE)
    table = tool.read_json(where / "split.json")
    pairs = table["counts"]

    # ---- grants: every block range in every slot, with the grid that the adapter wrote ----
    wanted = {(range_name, slot) for range_name in cm.RANGES if range_name != cm.SET_RANGE for slot in held["slots"]}
    found, problems = {(entry["range"], entry["slot"]): entry for entry in held["grants"]}, []
    for key, entry in sorted(found.items()):
        place = item["ranges"][key[0]]
        if any(entry[field] != place[field] for field in ("first_block", "blocks", "first_subcarrier", "subcarriers",
                                                          "pilots_per_dmrs_symbol")):
            problems.append(f"{entry['grant_id']} does not lie on the range {key[0]}")
            continue
        try:
            store = grants.open_store(entry["store"])
            if store.manifest["files"]["x.npy"]["sha256"] != entry["x_sha256"]:
                problems.append(f"the store of {entry['grant_id']} holds another transmit grid")
        except (grants.GrantError, OSError, KeyError) as error:
            problems.append(f"{entry['grant_id']}: {error}")
    sizes = sorted({(entry["range"], entry["tbs_bits"]) for entry in held["grants"]})
    grader.check(name, f"{cell} grants", set(found) == wanted and not problems,
                 f"{len(found)} grants: the ranges {', '.join(item for item in cm.RANGES if item != cm.SET_RANGE)} in the "
                 f"slots {held['slots']} of the frame, each with the transmit grid that the fixture adapter of Sprint 2.1 "
                 "wrote, which its host receiver decoded and whose pilots equal the grant; every store opens with the "
                 "hash its record names; transport blocks of " + ", ".join(f"{bits} bits ({item})" for item, bits in sizes)
                 + f"; the range {cm.SET_RANGE} keeps the grant of the entries, bound by {held['reference_entry']}"
                 if set(found) == wanted and not problems else
                 f"{len(wanted - set(found))} grants are missing; " + "; ".join(problems[:3]))

    # ---- replay: every granted opportunity decoded, every record at its offset ----
    decodes, placed = replay["decodes"], replay["placement"]
    granted = sum(capture["opportunities"] for capture in replay["captures"])
    grader.check(name, f"{cell} decodes", decodes["decoded"] == decodes["planned"] > 0
                 and decodes["planned"] == 2 * granted,
                 f"{decodes['decoded']} of {decodes['planned']} decodes of {granted} granted opportunities in "
                 f"{len(replay['captures'])} runs returned the original bytes, on both processors, under the patterns "
                 f"{', '.join(cm.SEEN)}; executed paths {json.dumps(replay['paths'], sort_keys=True)}")
    kept = sum(capture["records_o2"] for capture in replay["captures"])
    grader.check(name, f"{cell} placement", placed["faults"] == 0 and placed["at_offset"] == placed["records"] == granted
                 and kept == granted,
                 f"{placed['at_offset']} of {placed['records']} records of the stage O3 lie at the offset of the block "
                 f"range that their pattern gives their opportunity, with the subcarriers of that range, and the rest of "
                 f"each frame is not valid; {kept} records of the stage O2 were kept beside them; a slot without a grant "
                 "has no record" if placed["faults"] == 0 else f"{placed['faults']} records or opportunities are misplaced")
    slot_ms = item["slot_us"] / 1000.0
    lines, whole = [], True
    for role in tool.ROLES:
        for chosen in cm.SEEN:
            facts = replay["samples"][role][chosen]
            eligible = cm.eligible_counts(patterns[chosen], pairs[role])["windows"]["eligible"]
            counts, gaps = burst_facts(patterns[chosen], slot_ms, item["slots"])
            by_records = {str(count): 2 * pairs[role] * windows for count, windows in counts.items()}
            same = facts["histories"] == facts["eligible"] == eligible \
                and {key: value for key, value in facts["by_records"].items() if value} == by_records \
                and [round(value, 6) for value in facts["gaps_ms"]] == gaps \
                and facts["target_present"] == facts["target_absent"] == eligible // 2
            whole = whole and same
            lines.append(f"{role} {chosen} {facts['histories']} of {eligible}"
                         + ("" if same else f" (records {facts['by_records']}, gaps {facts['gaps_ms']} ms; expected "
                                            f"{by_records} and {gaps})"))
    skip = replay["samples"]["validation"]["full_skip2"]
    grader.check(name, f"{cell} histories", whole,
                 "the histories of every eligible window, by role and pattern: " + ", ".join(lines)
                 + f"; half of each are target-present; under full_skip2 every window holds two records "
                   f"{'and '.join(str(value) + ' ms ' for value in skip['gaps_ms'])}apart, where a whole burst holds three "
                   f"at {replay['samples']['validation']['full']['gaps_ms']} ms, and the window stream of Sprint 3.5 "
                   f"answers such a window with a gap ({skip['accepted']['gap']} of {skip['histories']})")
    rows, problems = {role: [] for role in tool.ROLES}, []
    for role in tool.ROLES:
        for chosen in cm.SEEN:
            facts = replay["samples"][role][chosen]
            path = where / facts["file"]
            try:
                if {item.name: tool.digest(item) for item in causal.sample_files(path)} != facts["files"]:
                    problems.append(f"{facts['file']} has other bytes than its record names")
                rows[role] += causal.read_samples(path).rows
            except (causal.CausalError, OSError) as error:
                problems.append(f"{facts['file']}: {error}")
    split = None
    if not problems:
        try:
            split = causal.check_split(rows["training"], rows["validation"])
        except causal.CausalError as error:
            problems.append(str(error))
    grader.check(name, f"{cell} samples", not problems,
                 f"{2 * len(cm.SEEN)} sample sets hold the bytes that the record names, every history has the hash of its "
                 f"row, and the split holds: {len(rows['training'])} training and {len(rows['validation'])} validation "
                 f"histories of {split['pairs']['training']} and {split['pairs']['validation']} pairs, no scene, pair, "
                 "episode key or history in both, one window specification, and no row under a held-out pattern"
                 if not problems else "; ".join(problems[:3]))

    # ---- function: the held-out patterns on the reference pair of I-02 alone ----
    said, whole = [], function["held_out_entries_of_a_research_set"] == 0 and function["group"] == cm.FIXTURE_GROUP \
        and set(function["patterns"]) == set(cm.HELD_OUT)
    for chosen in cm.HELD_OUT:
        part = function["patterns"].get(chosen) or {}
        good = bool(part) and part["decodes"]["decoded"] == part["decodes"]["planned"] == 2 * part["opportunities"] > 0 \
            and part["placement"]["faults"] == 0 and part["placement"]["at_offset"] == part["records"] \
            == part["opportunities"] and part["histories"] == part["eligible"] and part["held_out"] is True
        whole = whole and good
        said.append(f"{chosen}: {part.get('decodes', {}).get('decoded')} of {part.get('decodes', {}).get('planned')} "
                    f"decodes, {part.get('placement', {}).get('at_offset')} of {part.get('records')} records at their "
                    f"offset, {part.get('histories')} of {part.get('eligible')} windows, records per window "
                    f"{part.get('by_records')}")
    grader.check(name, f"{cell} held-out patterns", whole,
                 f"the replay functions under the held-out patterns on the reference pair of I-02 "
                 f"({function['reference_entry']}), which no model reads: " + "; ".join(said)
                 + ". No training, validation or held-out entry of a research set was replayed under one")

    # ---- fits: both arms on the same seeds, budget and samples ----
    arms, problems = {}, []
    for fit in fits["fits"]:
        try:
            artifact = causal.open_artifact(where / fit["directory"] / "artifact", fit["artifact_sha256"])
            if artifact.entry != fit["conditioning"] or sorted(artifact.manifest["fitted_under"]["patterns"]) \
                    != sorted(cm.SEEN) or artifact.spec_sha256 != item["spec_sha256"]:
                problems.append(f"{fit['id']} is not the arm, the patterns or the window that its record names")
        except causal.CausalError as error:
            problems.append(f"{fit['id']}: {error}")
        if fit["role"] == "arm":
            arms.setdefault(fit["conditioning"], []).append(fit)
    shared = {(tuple(sorted(fit["seed"] for fit in found)), found[0]["budget_sha256"], found[0]["spec_sha256"],
               json.dumps(found[0]["samples"], sort_keys=True), found[0]["conditioning_sha256"])
              for found in arms.values()}
    negatives = sum(facts["target_absent"] for facts in replay["samples"]["validation"].values())
    frozen_on = {fit["threshold"]["negatives"] for fit in fits["fits"]}
    spread = [fit for fit in fits["fits"] if fit["role"] == "spread"]
    good = not problems and set(arms) == set(cm.ENTRIES) and len(shared) == 1 and frozen_on == {negatives} \
        and len(fits["fits"]) == (setup["config"]["expect"]["fits"] if not quick else len(cm.ENTRIES) + 1) \
        and len(spread) == 1 and all(fit["reload"]["largest_logit_difference"] <= fit["reload"]["tolerance"]
                                     for fit in fits["fits"])
    grader.check(name, f"{cell} fits", good,
                 f"{len(fits['fits'])} fits of the entry {cm.MODEL} by scripts/train_context.py: the arms "
                 f"{' and '.join(cm.ENTRIES)} on the seeds {fits['seeds']}, with one budget "
                 f"{fits['budget_sha256'][:16]}, the same sample sets and one window {item['spec_sha256'][:12]}, and the "
                 f"arm {fits['spread']['arm']} a second time on the seed {fits['spread']['seed']}; every artifact opens "
                 f"with its hash and was fitted under {', '.join(cm.SEEN)}; each threshold was frozen on the {negatives} "
                 "target-absent validation histories of its own arm; every artifact read back scores as its fit did"
                 if good else "; ".join(problems[:3]) or
                 f"the arms do not share their seeds, their budget and their samples, or a threshold was frozen on "
                 f"{sorted(frozen_on)} negatives where the validation split holds {negatives}")
    point = fits["operating_point"]
    exact = int(point["target"] * point["negatives"]) == point["allowed"]
    gaps = [abs(seed["frozen_minus_recomputed"]) for row in matrix["rows"] if row["role"] == cm.FAMILY
            and row["patterns"]["scope"] == cm.SEEN_SCOPE for seed in row["seeds"]]
    if exact:
        grader.check(name, f"{cell} thresholds", bool(gaps) and max(gaps) <= tool.DIAGONAL_TOLERANCE,
                     f"the threshold that each fit froze equals the one computed again from its scores on the "
                     f"{point['negatives']} validation negatives, {point['allowed']} of them allowed above it at the "
                     f"target {point['target']:g}: the largest difference is {max(gaps) if gaps else float('nan'):.2e} "
                     "logits")
    else:
        grader.note(name, f"{cell}: the {point['negatives']} validation negatives of this quick job resolve the target "
                          f"{point['target']:g}, whose product with the count is no whole number in floating point: the "
                          f"frozen thresholds differ from the recomputed ones by up to {max(gaps) if gaps else 0:.2e}")

    # ---- export: each arm offered once, and what refused it ----
    said, whole = [], set(export["arms"]) == set(cm.ENTRIES)
    for entry in cm.ENTRIES:
        facts = export["arms"].get(entry) or {}
        graph, runtime = facts.get("onnx") or {}, facts.get("onnx_runtime") or {}
        core, binding = facts.get("native_core") or {}, facts.get("tensorrt") or {}
        present = graph.get("sha256") is not None and (where / facts.get("directory", "") / "model.onnx").is_file() \
            and tool.digest(where / facts["directory"] / "model.onnx") == graph["sha256"]
        close = runtime.get("problem") is not None or runtime.get("largest_logit_difference", 1.0) <= ONNX_TOLERANCE
        listed = bool(core.get("built") or core.get("said")) and bool(binding.get("built") or binding.get("problem"))
        whole = whole and present and close and listed and isinstance(facts.get("accuracy_alone"), bool)
        said.append(f"{entry}: ONNX {str(graph.get('sha256'))[:12]} of {graph.get('bytes')} bytes"
                    + (f", {number(runtime.get('largest_logit_difference'), 6)} logits from the reference on "
                       f"{runtime.get('histories')} histories in ONNX Runtime" if runtime.get("problem") is None else
                       f", not run in ONNX Runtime ({str(runtime.get('problem'))[:80]})")
                    + "; the engine tool of Sprint 3.6 " + ("built an engine" if core.get("built") else
                                                            f"built none, refused by {core.get('refused_by') or 'its build'}"
                                                            f" ({str(core.get('said'))[:140]})")
                    + "; the TensorRT binding " + (f"built an engine of {binding.get('bytes')} bytes"
                                                   if binding.get("built") else
                                                   f"built none ({str(binding.get('problem'))[:140]})")
                    + ("; this arm reports accuracy alone" if facts.get("accuracy_alone") else ""))
    grader.check(name, f"{cell} export", whole,
                 "both arms of the seed of record were exported once: " + "; ".join(said)
                 + ". No latency of the native core is stated for either arm by this step")
    alone = {entry: (export["arms"].get(entry) or {}).get("alone") or {} for entry in cm.ENTRIES}
    if all(found.get("problem") is None and found.get("infer_us") for found in alone.values()):
        engines = {entry: ((export["arms"][entry].get("tensorrt") or {}).get("alone") or {}).get("execute_us")
                   for entry in cm.ENTRIES}
        grader.note(name, f"{cell}: each arm alone on the Python reference ({alone[cm.CONTROL_ENTRY].get('device_name')}, "
                          f"label {alone[cm.CONTROL_ENTRY].get('label')}), tensors to logit, median and 99th percentile in "
                          "us: " + ", ".join(f"{entry} {found['infer_us']['p50']:.0f} and {found['infer_us']['p99']:.0f} "
                                             f"with a front end of {found['frontend_us']['p50']:.0f}"
                                             for entry, found in alone.items())
                          + ("; the engines of the TensorRT binding alone on the device: " + ", ".join(
                              f"{entry} {found['p50']:.0f} and {found['p99']:.0f}" for entry, found in engines.items())
                             if all(engines.values()) else "")
                          + ". The difference of the two arms is what the conditioning input costs there. It is no "
                            "latency of the native core and is not graded")
    else:
        grader.note(name, f"{cell}: an arm was not timed alone: " + "; ".join(
            f"{entry}: {str(found.get('problem'))[:160]}" for entry, found in alone.items()))

    # ---- the matrix: rows, pairs, floors, and every count again from the scores ----
    try:
        counts, problem = cm.check_matrix(matrix), None
    except dm.DomainError as error:
        counts, problem = None, str(error)
    expect = setup["config"]["expect"]
    barred = {entry["row"] for entry in matrix["blocked"]}
    open_scopes = [scope for scope in SCOPES
                   if not {cm.row_id(item["short"], entry, scope) for entry in cm.ENTRIES} & barred]
    good = problem is None and counts["rows"] == expect["rows"] and counts["by_role"] == expect["by_role"] \
        and counts["pairs"] == len(open_scopes) and (quick or counts["pairs"] == expect["pairs"]) \
        and matrix["held_out_entries_read"] == 0 and matrix["graded"] is False
    grader.check(name, f"{cell} rows", good,
                 f"context_matrix.json holds {counts['rows']} rows through their checker: {counts['by_role'][cm.FAMILY]} "
                 f"of family {cm.FAMILY}, the arms {' and '.join(cm.ENTRIES)} under the seen patterns together and under "
                 f"each of them, and {counts['by_role'][cm.REFERENCE_LABEL]} of the label {cm.REFERENCE_LABEL}; "
                 f"{counts['pairs']} pairs that each vary {cm.AXIS} and nothing else; {counts['blocked']} blocked rows; "
                 f"the planned cells {', '.join(counts['cells_realized'])} are realized; no held-out entry was read and "
                 "nothing is graded" if good else
                 problem or f"the matrix holds {counts['rows']} rows, {counts['by_role']} by role and {counts['pairs']} "
                            f"pairs, where {expect['rows']}, {expect['by_role']} and {len(open_scopes)} were expected")
    if problem is not None:
        return
    by_id, wrong, recounted = {row["id"]: row for row in matrix["rows"]}, [], 0
    for arm in cm.ENTRIES + (cm.REFERENCE_LABEL,):
        for path in sorted((where / "scores" / arm).glob("*.json")):
            scores = tool.read_json(path)
            if scores["role"] == "spread":
                continue
            for scope in SCOPES:
                row = by_id[cm.row_id(item["short"], arm, scope)]
                seed = next(entry for entry in row["seeds"] if entry["seed"] == scores["seed"])
                names = cm.SEEN if scope == cm.SEEN_SCOPE else (scope,)
                logits = [value for chosen in names for value in scores["patterns"][chosen]["logits"]]
                windows = [window for chosen in names for window in scores["patterns"][chosen]["windows"]]
                labels = [int(matrix_label(setup, cell, window)) for window in windows]
                again = dm.detection(logits, labels, seed["threshold"],
                                     {"present": seed["detection"]["target_present"]["of"],
                                      "absent": seed["detection"]["target_absent"]["of"]})
                recounted += 1
                if again != seed["detection"]:
                    wrong.append(f"{row['id']} seed {scores['seed']}")
    grader.check(name, f"{cell} recount", recounted > 0 and not wrong,
                 f"the detections and the alerts of {recounted} seeds of rows, counted again from the scores that the job "
                 "kept and the threshold of each row, equal the rows" if not wrong else
                 f"{len(wrong)} of {recounted} counts differ from their rows, first {wrong[0]}")
    floors, low = [], []
    for entry in cm.ENTRIES:
        row = by_id[cm.row_id(item["short"], entry, cm.SEEN_SCOPE)]
        floors.append(f"{entry} {number(row['floor']['area_under_curve'])}")
        if not row["floor"]["passes"]:
            low.append(entry)
    text = (f"the area under the curve of each arm on the validation windows of the seen patterns together, the least of "
            f"its seeds, against the declared floor of {study['floor']['value']:g} (rule 14): " + ", ".join(floors)
            + "; under each pattern: " + "; ".join(
                f"{scope} " + ", ".join(f"{entry} {number(by_id[cm.row_id(item['short'], entry, scope)]['floor']['area_under_curve'])}"
                                        for entry in cm.ENTRIES) for scope in cm.SEEN))
    if quick:
        grader.note(name, f"{cell}: {text}. A quick check reads a few entries and holds no arm to its floor")
    else:
        grader.check(name, f"{cell} floors", not low, text + ("" if not low else
                                                             f". The arm {low[0]} is under its floor: the model does not "
                                                             "function on it, and it is an arm of no pair"))
    reference = by_id[cm.row_id(item["short"], cm.REFERENCE_LABEL, cm.SEEN_SCOPE)]
    stream = reference["seeds"][0]["accepted_stream"]
    grader.note(name, f"{cell}: the row {cm.REFERENCE_LABEL}, the CNN of {cm.SOURCE_INDEX} as it was fitted, on the same "
                      f"windows: area under the curve {number(reference['summary']['area_under_curve']['median'])} "
                      f"(median of {len(reference['seeds'])} seeds); its own window stream answers "
                      + ", ".join(f"{answer} on {found['target_present'] + found['target_absent']}"
                                  for answer, found in stream["answers"].items())
                      + f" windows; the background-alone row is {matrix['background_alone']['row']} of "
                        f"{matrix['background_alone']['index']}. Nothing of this is graded")
    for pair in matrix["pairs"]:
        grader.note(name, f"{cell}: pair {pair['row']} against {pair['control']}: paired differences in detection by "
                          f"seed {[number(entry['difference']) for entry in pair['differences']]}, spread of a fit "
                          f"{number(pair['spread_of_a_fit'])}, larger than the spread in every seed: "
                          f"{pair['exceeds_spread']} (rules 5 and 15, not graded)")
    try:
        listed, problem = cm.check_registry(registry), None
    except dm.DomainError as error:
        listed, problem = None, str(error)
    grader.check(name, f"{cell} registry", problem is None and set(listed["by_arm"]) == set(cm.ENTRIES)
                 and listed["spread"] == 1,
                 f"model_registry.json holds {listed['artifacts']} artifacts of the entry {cm.MODEL}: "
                 + ", ".join(f"{entry} on {seeds} seed(s)" for entry, seeds in listed["by_arm"].items())
                 + f", the second fit of one seed, and {listed['engines']} engine(s); each names its seed, its "
                   "threshold, its budget, its samples and the patterns it was fitted under" if problem is None else problem)
    for file_name in COPIED:
        shutil.copyfile(where / file_name, setup["out"] / f"{cell}.{file_name}")
    setup.setdefault("matrices", {})[cell] = matrix


def matrix_label(setup, cell, window):
    """The label of one window of a cell, from the windows that the job named."""
    held = setup.setdefault("windows", {})
    if cell not in held:
        held[cell] = tool.read_json(setup["job"] / cell / "windows.json")["windows"]
    return held[cell][window]["case"] == "b"


def run_records(setup, grader):
    for cell in setup["config"]["expect"]["cells"]:
        before = len(grader.results)
        try:
            check_cell(setup, grader, cell)
        except Exception as error:  # a record that cannot be read fails its cell and keeps the other
            (setup["out"] / f"driver-error-records-{cell}.txt").write_text(traceback.format_exc())
            grader.check("records", f"{cell} records", False,
                         f"{type(error).__name__}: {str(error)[:400]} (driver-error-records-{cell}.txt)")
        if len(grader.results) == before:
            grader.check("records", f"{cell} records", False, "the cell produced no check")
    return not grader.failed("records")


# ---------------------------------------------------------------- refusals
def run_refusals(setup, grader):
    """The unit vectors of the card, seeded into the rows of this run: each must be refused, with its words."""
    from ocudu_cuda_isac.sensing import causal, conditioning

    name, study = "refusals", setup["study"]
    cell = sorted(setup.get("matrices") or {}, key=list(cm.CELL_SHORT).index)[0]
    matrix = setup["matrices"][cell]
    short = cm.CELL_SHORT[cell]
    by_id = {row["id"]: row for row in matrix["rows"]}
    arm, control = (by_id[cm.row_id(short, entry, cm.SEEN_SCOPE)] for entry in ("mask_time_state", "none"))
    reference = by_id[cm.row_id(short, cm.REFERENCE_LABEL, cm.SEEN_SCOPE)]
    patterns = cm.patterns_of(study)
    wrong = cm.HELD_OUT[0]

    def changed(row, **fields):
        made = copy.deepcopy(row)
        for key, value in fields.items():
            made[key] = value
        return made

    def pair(first, second, blocked=()):
        return dm.check(lambda: cm.check_pair(first, second, blocked))

    plain = pair(arm, control)
    grader.check(name, "a pair of F12", plain is None,
                 f"{arm['id']} and {control['id']} are a pair that varies {cm.AXIS} and nothing else" if plain is None
                 else f"the pair of this run is refused: {plain}")
    held_row = changed(arm, patterns={"scope": wrong, "names": [wrong], "digests": {wrong: patterns[wrong]["sha256"]},
                                      "held_out": True})
    seeds = copy.deepcopy(arm["seeds"])
    seeds[0]["seed"] += 1000
    history = dict(arm["history"], spec_sha256="0" * 64)
    faults = [
        ("held-out pattern in a validation entry", dm.check(lambda: cm.check_row(held_row)), wrong),
        ("held-out pattern at the loader",
         dm.check(lambda: cm.check_use(patterns[wrong], "training", setup["protocol"])), wrong),
        ("arms on other seeds", pair(changed(arm, seeds=seeds), control), "seeds"),
        ("arms on other budgets", pair(changed(arm, budget={"sha256": "1" * 64}), control), "budget"),
        ("arms on other histories", pair(changed(arm, history=history), control), "histories"),
        ("arms on another split", pair(changed(arm, inputs=dict(arm["inputs"], training="2" * 64)), control), "split"),
        ("the reference row as an arm", pair(reference, control), cm.REFERENCE_LABEL),
        ("an arm under its floor", pair(arm, control, blocked=(arm["id"],)), "floor"),
    ]
    sample = {"schema": causal.SAMPLE_SCHEMA, "window": f"{wrong}/1/0000000000000001/0", "episode": "0000000000000001",
              "split": "training", "scene": "walk", "pair": "ep", "label": 0, "pattern": wrong, "held_out": True,
              "period": 0, "records": 1, "slots": [7], "accepted": "gap", "spec_sha256": arm["history"]["spec_sha256"],
              "elements": [0], "producer_steps": [], "shape": [3, 1, 16, 2], "context": 11, "index": 0, "sha256": "3" * 64}
    faults.append(("held-out pattern in a sample row",
                   dm.check(lambda: causal.check_split([sample], [dict(sample, split="validation")]), causal.CausalError),
                   wrong))
    faults.append(("the CRC of the last slot as an input",
                   dm.check(lambda: conditioning.admit("the CRC of the last slot of the window", 2_000_500, 2_000_000),
                            conditioning.ConditioningError), "time mark"))
    for label, reason, word in faults:
        grader.check(name, label, reason is not None and word in reason,
                     f"refused: {str(reason)[:260]}" if reason is not None else "it was not refused")
    earlier = dm.check(lambda: conditioning.admit("the CRC of the slot before", 1_900_000, 2_000_000),
                       conditioning.ConditioningError)
    grader.check(name, "the CRC of the slot before", earlier is None,
                 "a value whose mark lies before the last record of the window was ready is admitted, whatever its name: "
                 "admission is by time mark" if earlier is None else f"it was refused: {earlier}")
    return not grader.failed(name)


# ---------------------------------------------------------------- cost
def line_of(points):
    """seconds = start + rate * size through runs of different size, by least squares: (start, rate) or None."""
    count = len(points)
    if count < 2:
        return None
    mean_x, mean_y = sum(x for x, _ in points) / count, sum(y for _, y in points) / count
    spread = sum((x - mean_x) ** 2 for x, _ in points)
    if not spread > 0:
        return None
    rate = sum((x - mean_x) * (y - mean_y) for x, y in points) / spread
    start = mean_y - rate * mean_x
    return (start, rate) if rate > 0 and start >= 0 else None


def runs_cost(points, sizes):
    """The time of the runs of a job from the runs of a quick job: (seconds, how it was scaled) (rule 16)."""
    line = line_of(points)
    if line is None:
        return sum(seconds for _, seconds in points) / sum(size for size, _ in points) * sum(sizes), "proportional_upper"
    return len(sizes) * line[0] + line[1] * sum(sizes), "two_sizes"


def fit_cost(wall, loop, windows, epochs):
    """One fit of a job from one fit of a quick job: (seconds, how it was scaled)."""
    if loop is None or not 0 < loop <= wall:
        return wall * windows * epochs, "proportional_upper"
    return (wall - loop) + loop * windows * epochs, "loop"


def job_fit_cost(fit, windows, epochs, batch):
    """One fit of the job from one fit of a quick job, each part scaled by what it grows with: (seconds, how).

    The loop of the job is its steps at the rate of a step where the loop of the quick job was
    steady (rule 23 of the testing page). Reading the samples and forming the frames grow with
    the histories of both splits, and the scoring with the validation histories. What is left
    of the process is paid once. A fit that states no such parts is scaled as fit_cost does.
    """
    phases, steady = fit.get("phases") or {}, (fit.get("fit") or {}).get("steady") or {}
    names = ("read", "frames", "fit", "score", "reload")
    if any(not isinstance(phases.get(item), (int, float)) for item in names) or not steady.get("seconds_per_step"):
        return fit_cost(fit["seconds"], (fit.get("fit") or {}).get("seconds"), windows["training"],
                        epochs / max((fit.get("fit") or {}).get("epochs") or 1, 1))
    histories = {role: fit["windows"][role] * windows[role] for role in tool.ROLES}
    both = sum(histories.values()) / sum(fit["windows"][role] for role in tool.ROLES)
    steps = epochs * -(-int(histories["training"]) // batch)
    once = max(fit["seconds"] - sum(phases[item] for item in names), 0.0)
    return (once + (phases["read"] + phases["frames"]) * both + steps * steady["seconds_per_step"]
            + (phases["score"] + phases["reload"]) * windows["validation"]), "steady_rate"


def accepted_replay(study, source, cell):
    """What the replay of the accepted job of I-06 took at a cell on this host, per opportunity, or None.

    The estimate of this step is held against it: the same harness, the same entries, under
    the one allocation of the sets (rule 23 of the testing page).
    """
    try:
        directory, kept = tool.source_of(study, source)
        if kept is None:
            return None
        replay = tool.read_json(directory / cell / tool.matrix.RECORDS["replay"])
        count = sum(capture["opportunities"] for capture in replay["captures"])
        seconds = replay["seconds"]["replay"]
        return {"job": tool.shown(directory), "host": replay.get("host"), "opportunities": count, "seconds": seconds,
                "seconds_per_opportunity": seconds / count, "runs": len(replay["captures"])}
    except (tool.JobError, OSError, ValueError, KeyError, ZeroDivisionError):
        return None


def run_cost(setup, grader):
    """What the job will cost on this host, from what the quick job measured. Written for the approval, not graded."""
    from ocudu_cuda_isac.episodes import context_matrix as evaluator
    from ocudu_cuda_isac.episodes import presence_head

    name, plan, job, study = "cost", setup["plan"], setup["job"], setup["study"]
    full = tool.resolve(ROOT / setup["config"]["study"])[0]
    patterns = cm.patterns_of(study)
    cells = {}
    for cell, item in plan["cells"].items():
        held, replay, function, fits, _, matrix = (tool.read_json(job / cell / tool.RECORDS[stage])
                                                   for stage in tool.STAGES)
        table, _ = evaluator.table_of(ROOT / item["set_dir"], setup["protocol"], None)
        sizes = [2 * len(rows) * patterns[chosen]["counts"]["granted"] for role in tool.ROLES
                 for rows in presence_head.chunks(table, role, full["entries_per_run"]) for chosen in cm.SEEN]
        probed = sum(capture["opportunities"] for capture in replay["captures"])
        scale = sum(sizes) / probed
        seconds, methods = {"grants": held["seconds"], "function": function["seconds"]}, {"grants": "once",
                                                                                          "function": "once"}
        for part in ("replay", "histories"):
            seconds[part], methods[part] = runs_cost(
                [(capture["opportunities"], capture["seconds"][part]) for capture in replay["captures"]], sizes)
        entries = {role: sum(row["group"] == role for row in table["episodes"]) for role in tool.ROLES}
        windows = {role: entries[role] / max(plan["take"][role], 1) for role in tool.ROLES}
        fitted, how = 0.0, set()
        for fit in fits["fits"]:
            cost, method = job_fit_cost(fit, windows, full["budget"]["optimizer"]["epochs"],
                                        full["budget"]["optimizer"]["batch_size"])
            fitted += cost
            how.add(method)
        wanted = len(cm.ENTRIES) * len(full["seeds"]) + 1
        seconds["fits"], methods["fits"] = fitted / len(fits["fits"]) * wanted, "+".join(sorted(how))
        seconds["score"], methods["score"] = (matrix["seconds"]["score"] * windows["validation"]
                                              * wanted / len(fits["fits"])), "proportional_upper"
        size = sum(path.stat().st_size for path in (job / cell).rglob("*") if path.is_file())
        accepted = accepted_replay(study, setup.get("source_arg"), cell)
        if accepted is not None:
            accepted["this_replay_at_that_rate_hours"] = accepted["seconds_per_opportunity"] * sum(sizes) / 3600.0
        cells[cell] = {"opportunities": {"probe": probed, "job": sum(sizes)},
                       "runs": {"probe": len(replay["captures"]), "job": len(sizes)},
                       "seconds": seconds, "scaled_by": methods, "hours": sum(seconds.values()) / 3600.0,
                       "bytes": int(size * scale), "probe_bytes": size, "accepted_replay_of_i06": accepted,
                       "peak_bytes_note": "while the sample sets of a cell are written, the parts of its captures lie "
                                          "beside them: the disk holds about half as much again for that time"}
    record = {"schema": COST_SCHEMA, "index": INDEX, "plan_sha256": plan["sha256"], "host": platform.node(),
              "job": {"mode": full["mode"], "plan_sha256": full["sha256"], "binding_sha256": tool.binding_of(full)},
              "rule": "what grows is scaled, and what a process or a run costs once is added once (rule 16 of the testing "
                      "page). two_sizes: the runs of the quick job differ in size, so a run of the receiver costs a start "
                      "and a time per opportunity, by least squares. loop: a fit costs the time that its loop reports, "
                      "scaled by the histories and the epochs of the job, and the rest of its process once. "
                      "proportional_upper: no such separation was measured, the whole is scaled, and the figure is an "
                      "upper estimate. steady_rate: the loop of a fit is its steps at the rate of a step over the later "
                      "half of the epochs of the quick job, reading and frames grow with the histories and scoring with "
                      "the validation histories (rule 23). once: the grants and the replay of the reference pair are "
                      "the same in both. Beside each cell stands what the replay of the accepted job of I-06 took per "
                      "opportunity on this host, where it holds that job",
              "cells": cells, "hours": sum(item["hours"] for item in cells.values()),
              "bytes": sum(item["bytes"] for item in cells.values())}
    write_json(setup["out"] / "cost.json", record)
    parts = ("grants", "replay", "histories", "function", "fits", "score")
    return grader.check(name, "written", record["hours"] > 0,
                        "the job, python scripts/context_matrix.py run, from this quick job on one process: "
                        + "; ".join(f"{cell} about {item['hours']:.1f} h for {item['opportunities']['job']} granted "
                                    f"opportunities in {item['runs']['job']} runs ("
                                    + ", ".join(f"{part} {item['seconds'][part] / 3600:.2f} h by {item['scaled_by'][part]}"
                                                for part in parts)
                                    + f") and {item['bytes'] / 1e9:.1f} GB" for cell, item in cells.items())
                        + f": about {record['hours']:.1f} h and {record['bytes'] / 1e9:.1f} GB in all (cost.json). "
                        + "; ".join(f"{cell}: the replay of the accepted job of {cm.SOURCE_INDEX} took "
                                    f"{1000 * item['accepted_replay_of_i06']['seconds_per_opportunity']:.1f} ms per "
                                    f"opportunity, at which this replay takes "
                                    f"{item['accepted_replay_of_i06']['this_replay_at_that_rate_hours']:.1f} h"
                                    if item["accepted_replay_of_i06"] else
                                    f"{cell}: the job of {cm.SOURCE_INDEX} is not on this host to hold the estimate against"
                                    for cell, item in cells.items())
                        + ". Written for the approval of rule 8 and not graded: python scripts/context_matrix.py approve "
                          "--cost FILE --by NAME")


def plan_only(config, args):
    probe = config["mode"] == "probe"
    plan, study, _ = tool.resolve(ROOT / config["study"], probe=probe)
    job = Path(args.job) if args.job else tool.default_job(plan)
    absent = tool.describe(plan, job if config["mode"] == "context" else Path("<the run directory>/job"))
    wrong = [name for name, found in tool.write_patterns(study, check=True) if found != "unchanged"]
    if wrong:
        raise ConfigError(f"the record of the pattern {wrong[0]} in the tree is not the one that the study declares")
    planned, realized = planned_cells(config["records"]), realized_cells()
    print(f"  cell list: {len(planned)} planned cells name {INDEX}, {len(realized)} are realized by the rows of a build")
    if set(planned) != set(cm.planned_ids()) or not set(realized) <= set(planned):
        raise ConfigError(f"the cell list and the rows of {INDEX} do not name the same cells")
    directory, kept = tool.source_of(study, args.source)
    print(f"  job of {cm.SOURCE_INDEX}: " + ("on this host" if kept else "not on this host") + f" ({tool.shown(directory)})")
    half = tool.controls_dir(study, args.controls)
    print(f"  job of {cm.CONTROLS_INDEX}: " + ("on this host" if (half / "job.json").is_file() else "not on this host")
          + f" ({tool.shown(half)})")
    if config["mode"] == "context":
        print("  job: " + ("complete" if tool.complete(plan, job) else "not complete on this host"))
    print(f"causal_encoders: the plan resolves in the mode {config['mode']}; {absent} set(s) are not traced on this host; "
          "nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--job", type=Path, help="mode context: the directory of the job (default: that of its plan)")
    parser.add_argument("--source", type=Path, help=f"the directory of the accepted job of {cm.SOURCE_INDEX}")
    parser.add_argument("--controls", type=Path, help=f"the directory of the accepted job of {cm.CONTROLS_INDEX}")
    parser.add_argument("--reference-entry", action="append", default=[], metavar="CELL=DIR",
                        help="mode probe: the accepted reference entry of I-02 that binds the transmit grids of a cell")
    parser.add_argument("--host-free", action="store_true",
                        help="mode probe outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan_only(config, args)
    except (ConfigError, tool.JobError, dm.DomainError, ws.WorkshopError, ValueError, OSError) as error:
        parser.exit(2, f"causal_encoders: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "causal_encoders: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"causal_encoders: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, mode = Grader(), config["mode"]
    names = CASES[mode]
    setup = {"config": config, "out": out, "job_arg": args.job, "source_arg": args.source, "controls_arg": args.controls,
             "host_held": not args.host_free, "references": dict(item.split("=", 1) for item in args.reference_entry)}
    runners = {"study": run_study, "job": run_job, "records": run_records, "refusals": run_refusals, "cost": run_cost}
    ran = {}
    for case in names:
        before = len(grader.results)
        lacking = [other for other in NEEDS.get(case, ()) if not ran.get(other)]
        if lacking:
            grader.check(case, "blocked", False, f"the case {lacking[0]} did not pass: the case was not run")
            ran[case] = False
            continue
        try:
            passed = runners[case](setup, grader)
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {str(error)[:400]} (driver-error-{case}.txt)")
            passed = False
        if len(grader.results) == before:
            grader.check(case, "driver", False, "the case produced no check")
        ran[case] = bool(passed)
    failed = grader.failed()
    cases_passed = [case for case in names if not grader.failed(case)]
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "mode": mode, "run_id": out.parent.name,
        "cases": len(names), "cases_passed": len(cases_passed), "cases_failed": len(names) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: the job of this host is not complete or a record is refused",
        "acceptance": "build accepted: the context matrix, the registry and the export record of both cells are written; "
                      "nothing is graded on a detection count" if mode == "context" else
                      "no acceptance: the quick job closes the step's check, and the job itself runs outside the gate",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "job": tool.shown(setup["job"]) if setup.get("job") else None,
        "plan_sha256": setup["plan"]["sha256"] if setup.get("plan") else None, "results": grader.results}
    # A line of a grade is one line of printable text: what a tool said is kept in its record.
    grader.lines = ["".join(char if 32 <= ord(char) < 127 else " " for char in line.replace("\n", " "))
                    for line in grader.lines]
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(names)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (ROOT / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "mode": mode,
        "run_id": out.parent.name, "host": platform.node(),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": tool.digest(args.config)},
        "launched": "the quick job: the fixture adapter, the patched receiver, the fits and the two exports"
                    if mode == "probe" else "nothing: the records of the job were read and verified",
        "files": {path.name: tool.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"causal_encoders: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
