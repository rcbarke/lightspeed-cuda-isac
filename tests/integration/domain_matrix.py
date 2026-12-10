#!/usr/bin/env python3
"""Implementation index I-06 integration driver: the stage matrix and its chains (selector domain_matrix).

A lean pass of Sprint 6.7 for the hypotheses H1 and H2, with the cuSense-like CNN of Sprint 6.5
as its reference entry at both cells. The long job of the step is run by
scripts/stage_matrix.py, outside the gate, and this driver has two modes:

  probe    (make check-i06) the smallest instance of the job, inside the run directory: a few
           training and validation entries of each PUSCH set through the staged harness, every
           arm fitted with one seed and a few epochs, the deployed entry exported and built, the
           whole matrix scored. Its records are checked as those of the job are, and the cost of
           the job is written from what it measured
  matrix   (make accept-i06) reads the directory that the job left: every hash again, every
           count again from the scores, the rows, the pairs and the registry against their
           checker, and the three records of each cell copied into the run

Cases: study (the declared study, the cell list and rule 1), job (the probe run, or the state of
the job), records (each cell), refusals (the seeded faults of the card, on the rows of this run)
and, in the mode probe, cost. Nothing is graded on a detection count: every count is that of the
validation windows on which its threshold was frozen.

    python tests/integration/domain_matrix.py --config configs/integration/domain_matrix_check.json --plan
    python tests/integration/domain_matrix.py --config configs/integration/domain_matrix.json \\
        --output-dir results/runs/RUN/domain_matrix [--job results/runs/i06-matrix-HASH]

The driver starts no demonstration and reads no held-out entry.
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

from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import stage_matrix as tool  # noqa: E402

CONFIG_SCHEMA = "integration-config/domain_matrix/v1"
GRADE_SCHEMA = "integration-grade/v1"
COST_SCHEMA = "domain-matrix-cost/v1"
INDEX, SELECTOR = dm.INDEX, dm.SELECTOR
MODES = ("probe", "matrix")
CASES = {"probe": ("study", "job", "records", "refusals", "cost"), "matrix": ("study", "job", "records", "refusals")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "study", "records", "expect"}
COPIED = ("domain_matrix.json", "model_registry.json", "runtime_parity.json")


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
    if not isinstance(expect, dict) or set(expect) != {"cells", "rows", "pairs"} \
            or list(expect["cells"]) != list(dm.CELL_SHORT) or type(expect["rows"]) is not int \
            or set(expect["pairs"]) != set(dm.FAMILIES):
        raise ConfigError("expect names both cells, the rows of the matrix of a cell and its pairs by family")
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
    """The planned cells of the cell list that this step realizes: {id: cell}."""
    found = {}
    for text in (ROOT / records / ws.CELLS_FILE).read_text(encoding="ascii").splitlines():
        if text.strip():
            cell = json.loads(text)
            if INDEX in cell.get("built_in", []) and cell["id"].startswith(dm.REALIZED):
                found[cell["id"]] = cell
    return found


def realized_cells():
    """Every identifier that a position of the matrix of both cells realizes, with its position."""
    found = {}
    for cell in dm.CELL_SHORT:
        for chain in dm.CHAINS:
            for trained, support in dm.arms():
                tested_stages = dm.STAGES if support == dm.PAIRED_SUPPORT else (trained,)
                if support == dm.DEPLOYED_SUPPORT and chain != "cusense_like":
                    continue
                for tested in tested_stages:
                    for name in dm.cell_ids(cell, chain, trained, tested, support):
                        found.setdefault(name, []).append((cell, chain, trained, tested, support))
    return found


# ---------------------------------------------------------------- study
def run_study(setup, grader):
    name, config = "study", setup["config"]
    plan, study, protocol = tool.resolve(ROOT / config["study"], probe=config["mode"] == "probe")
    setup.update(plan=plan, study=study, protocol=protocol)
    grader.check(name, "declared", True,
                 f"the study {config['study']} {plan['study']['sha256'][:16]} declares both cells on their PUSCH sets, "
                 f"the two chains of the demonstration, the seeds {study['seeds']} with {study['seed_of_record']} as "
                 f"the seed of record, one budget per chain ({plan['budget_sha256']['cusense_like'][:16]} and "
                 f"{plan['budget_sha256']['delay_doppler'][:16]} in the mode {plan['mode']}), the operating point of "
                 f"rule 2 and {len(study['readings'])} readings of the card for the owner to confirm; plan "
                 f"{plan['sha256'][:16]}")
    planned, realized = planned_cells(config["records"]), realized_cells()
    twice = sorted(key for key, places in realized.items() if len(places) != 1 and not key.startswith("f5-"))
    grader.check(name, "cell list", set(planned) == set(realized) and not twice,
                 f"the {len(planned)} planned cells of the families F1, F2, F3, F5 and F10 that name {INDEX} are each "
                 "realized by one position of the matrix of their cell: the diagonal is F1, the executed column of "
                 "the cuSense-like chain F2, and the deployed entry serves the runtime family"
                 if set(planned) == set(realized) and not twice else
                 f"planned and not realized: {sorted(set(planned) - set(realized))}; realized and not planned: "
                 f"{sorted(set(realized) - set(planned))}; realized twice: {twice}")
    ratios = {cell: item["exports"]["grid_over_comb"] for cell, item in plan["cells"].items()}
    grader.check(name, "exports", all(value == 7 for value in ratios.values()),
                 "; ".join(f"{cell}: the grid at ingress is {item['exports']['o1_grid']['bytes_per_opportunity']} bytes "
                           f"per opportunity, the comb of the observer "
                           f"{item['exports']['o2_pilot_ls']['bytes_per_opportunity']} and the receiver's estimate "
                           f"{item['exports']['o3_executed']['bytes_per_opportunity']}"
                           for cell, item in plan["cells"].items())
                 + ": an ingress tap exposes on the pilots what the pilot stage exposes, at "
                 + " and ".join(f"{value:g}" for value in sorted(set(ratios.values()))) + " times the bytes")
    reason = dm.check(lambda: ws.check_read("held_out", protocol))
    reserve = dm.check(lambda: ws.check_read("reserve", protocol))
    frozen = protocol["status"] == "frozen"
    grader.check(name, "rule 1", (reason is not None or frozen) and reserve is not None,
                 f"protocol {protocol['protocol']} version {protocol['version']} is {protocol['status']}: the job reads "
                 "training and validation entries, " + ("a read of held_out is refused (" + reason[:120] + ")"
                                                        if reason else "held_out is read under its hash alone")
                 + " and a read of reserve is refused")
    return True


# ---------------------------------------------------------------- job
def run_job(setup, grader):
    name, config, plan = "job", setup["config"], setup["plan"]
    if config["mode"] == "probe":
        job, said = setup["out"] / "job", []
        try:
            status = tool.run(plan, setup["study"], setup["protocol"], job, host_held=setup["host_held"],
                              references=setup["references"], say=said.append)
            problem = None
        except (tool.JobError, ValueError, OSError, KeyError) as error:
            (setup["out"] / "job-error.txt").write_text(traceback.format_exc())
            status, problem = 1, f"{type(error).__name__}: {error}"
        (setup["out"] / "job.log").write_text("\n".join(said) + "\n")
        setup["job"] = job
        return grader.check(name, "probe", status == 0,
                            f"scripts/stage_matrix.py ran the smallest instance of the job in {tool.shown(job)}: "
                            f"{plan['take']['training']} training and {plan['take']['validation']} validation entries "
                            "of each PUSCH set through the staged harness, every arm fitted with one seed and "
                            f"{plan['budget']['cusense_like']['optimizer']['epochs']} epochs, the deployed entry "
                            "exported and its engine built, the whole matrix scored at both cells (job.log)"
                            if status == 0 else f"the quick job did not finish: {problem} (job.log, job-error.txt)")
    job = Path(setup["job_arg"]) if setup["job_arg"] else tool.default_job(plan)
    setup["job"] = job
    state = tool.state(plan, job)
    done = tool.complete(plan, job)
    known = tool.read_json(job / "job.json") if (job / "job.json").is_file() else {}
    same = known.get("plan", {}).get("sha256") == plan["sha256"]
    return grader.check(name, "complete", done and same,
                        f"the job of the plan {plan['sha256'][:16]} in {tool.shown(job)} is complete: "
                        + "; ".join(f"{cell} " + ", ".join(stage for stage in tool.STAGES if found[stage])
                                    for cell, found in state.items())
                        + f"; it ran on {known.get('host')} at the commit {str(known.get('commit'))[:12]}"
                        if done and same else
                        f"{tool.shown(job)} holds no complete job of the plan {plan['sha256'][:16]}: "
                        + "; ".join(f"{cell} lacks " + (", ".join(stage for stage in tool.STAGES if not found[stage])
                                                       or "nothing") for cell, found in state.items())
                        + ". Run it: python scripts/stage_matrix.py run")


# ---------------------------------------------------------------- records
def labels_of(windows):
    return {identifier: int(known["case"] == "b") for identifier, known in windows.items()}


def check_cell(setup, grader, cell):
    """Everything that one cell of a job states, read again. Returns its matrix or None."""
    from ocudu_cuda_isac.sensing import cusense, presence

    name, plan, study = "records", setup["plan"], setup["study"]
    where = setup["job"] / cell
    replay, fits, parity, matrix = (tool.read_json(where / tool.RECORDS[stage]) for stage in tool.STAGES)
    registry = tool.read_json(where / tool.REGISTRY_FILE)
    windows = tool.read_json(where / "windows.json")["windows"]
    same = all(record["plan_sha256"] == plan["sha256"] and record["cell"] == cell
               for record in (replay, fits, parity, matrix, registry))
    decodes = replay["decodes"]
    grader.check(name, f"{cell} replay", same and decodes["decoded"] == decodes["planned"] > 0 and not replay["graded"],
                 f"{len(replay['captures'])} runs of the patched receiver on the set {replay['set']['set_id']} "
                 f"{replay['set']['manifest_sha256'][:16]}: {replay['set']['entries']['training']} training and "
                 f"{replay['set']['entries']['validation']} validation entries, {decodes['decoded']} of "
                 f"{decodes['planned']} decodes gave their bytes with both estimates exported; executed paths "
                 f"{replay['paths']}" + (f", fallbacks {replay['fallbacks']}" if replay["fallbacks"] else "")
                 + f"; the transmit grids are those of {replay['reference_entry']}"
                 if same else "a record of the cell names another plan or another cell")
    control, tolerance = replay["control"]["found"], replay["control"]["tolerance"]
    held = control["validity_differs"] == 0 and control["beyond_tolerance"] == 0 and control["valid_in_both"] > 0
    grader.check(name, f"{cell} control", held,
                 f"o1_grid against o2_pilot_ls on the pilot support of {control['opportunities']} opportunities: "
                 f"{control['bit_identical']} of {control['valid_in_both']} elements are bit-identical, none lies beyond "
                 f"the declared tolerance (absolute {tolerance['absolute']:g}, relative {tolerance['relative']:g}), the "
                 f"largest difference is {control['largest_absolute']:.3g}, and no validity bit differs: the least "
                 "squares of the grid at ingress is the record of the observer, at "
                 f"{replay['exports']['grid_over_comb']:g} times the bytes" if held else
                 f"{control['beyond_tolerance']} elements beyond the tolerance and {control['validity_differs']} "
                 f"validity bits apart over {control['opportunities']} opportunities, largest difference "
                 f"{control['largest_absolute']:.3g}")
    counts = replay["windows"]
    whole = all(counts[role]["complete"] == counts[role]["expected"] > 0 for role in tool.ROLES) and replay["same_windows"]
    grader.check(name, f"{cell} windows", whole,
                 ", ".join(f"{counts[role]['complete']} of {counts[role]['expected']} {role} windows" for role in tool.ROLES)
                 + ", one per period of each member of each pair; "
                 + ("every arm of both chains holds the same windows, by their identifiers"
                    if replay["same_windows"] else "the arms do not hold the same windows"))
    # Every artifact again, by its hash, and every threshold against the rule.
    point, opened, bad = fits["operating_point"], 0, []
    for fit in fits["fits"]:
        directory = where / fit["directory"] / "artifact"
        try:
            (cusense if fit["chain"] == "cusense_like" else presence).open_artifact(directory, fit["artifact_sha256"])
            opened += 1
        except (cusense.CuSenseError, presence.PresenceError) as error:
            bad.append(f"{fit['id']}: {error}")
        threshold = fit["threshold"]
        if threshold["target_false_alarm"] != point["target"] or threshold["negatives"] != point["negatives"] \
                or threshold["exceeding"] > threshold["allowed"]:
            bad.append(f"{fit['id']}: its threshold is not that of the operating point")
    wanted = len(plan["seeds"]) * 5 + 4
    for chain, arms in replay["samples"].items():
        for arm, roles in arms.items():
            for role, entry in roles.items():
                for file_name, value in entry["files"].items():
                    if tool.digest((where / entry["file"]).with_name(file_name)) != value:
                        bad.append(f"the sample file {file_name} of {chain} {arm} {role} changed")
    grader.check(name, f"{cell} fits", not bad and opened == len(fits["fits"]) == wanted,
                 f"{opened} artifacts verify by their hashes: the cuSense-like CNN on five arms with the seeds "
                 f"{plan['seeds']} and the linear head on four stages, each chain on one budget; every threshold was "
                 f"frozen on the {point['negatives']} validation negatives of its own arm at the target "
                 f"{point['target']:g}" + ("" if point["ranked_at_target"] else
                                          f", the finest that they resolve: rule 2 needs {point['needed']} for 0.01")
                 + "; every sample file has the hash of its record" if not bad and opened == wanted else
                 f"{len(bad)} problems, {opened} of {wanted} artifacts: " + "; ".join(bad[:3]))
    # The matrix: its checker, and every count again from the scores.
    reason = dm.check(lambda: dm.check_matrix(matrix))
    found = matrix.get("counts", {})
    expect = setup["config"]["expect"]
    shaped = reason is None and found.get("rows") == expect["rows"] and found.get("by_family") == expect["pairs"]
    grader.check(name, f"{cell} matrix", shaped,
                 f"{found.get('rows')} rows pass the checker: the matrix of trained stage by tested stage is whole for "
                 f"both chains, {found.get('by_role', {}).get('F1')} rows on the diagonal are F1, "
                 f"{found.get('by_role', {}).get('F2')} of the executed column F2, "
                 f"{found.get('by_role', {}).get('exploratory')} exploratory and "
                 f"{found.get('by_role', {}).get('deployed_entry')} the deployed entry; {found.get('pairs')} pairs share "
                 "their inputs, their budget, their seeds and their operating point and differ in one factor"
                 if shaped else f"the matrix is refused or has another shape: {reason or found}")
    labels, moved, recounted, worst = labels_of(windows), [], 0, 0.0
    for row in matrix["rows"]:
        trained, tested = dm.arm_name(row["trained_on"], row["support"]), dm.arm_name(row["tested_on"], row["support"])
        for entry in row["seeds"]:
            label = "head" if entry["seed"] is None else f"seed-{entry['seed']}"
            scores = tool.read_json(where / "scores" / row["chain"] / trained / f"{label}.json")["tested"][tested]
            truth = [labels[identifier] for identifier in scores["windows"]]
            threshold = dm.threshold_of(scores["logits"], truth, point["target"])
            again = dm.detection(scores["logits"], truth, threshold,
                                 {"present": entry["detection"]["target_present"]["of"],
                                  "absent": entry["detection"]["target_absent"]["of"]})
            recounted += 1
            if threshold["logit"] != entry["threshold"]["logit"] or again != entry["detection"]:
                moved.append(row["id"])
            if "frozen_minus_recomputed" in entry:
                worst = max(worst, abs(entry["frozen_minus_recomputed"]))
    limit = study["tolerance"]["diagonal_logit"]
    grader.check(name, f"{cell} recount", not moved and worst <= limit,
                 f"{recounted} cells of the matrix were counted again from the logits of their windows, with the "
                 "threshold of each pairing taken again on its validation negatives: every threshold and every count "
                 f"is the one its row states; on the diagonal the threshold computed here lies within {worst:.2e} "
                 f"logits of the one the fit froze (declared: {limit:g})" if not moved and worst <= limit else
                 f"{len(moved)} rows state another threshold or count than their scores give, first {moved[:1]}; the "
                 f"largest diagonal difference is {worst:.3g}")
    pairs = matrix["pairs"]
    full = all(pair["coverage"]["paired"] == pair["coverage"]["of"] > 0 for pair in pairs)
    grader.check(name, f"{cell} pairs", bool(pairs) and all(pair["coverage"]["of"] > 0 for pair in pairs),
                 "; ".join(f"{family}: " + ", ".join(
                     f"{pair['row']} with {pair['coverage']['paired']} of {pair['coverage']['of']}"
                     for pair in pairs if pair["family"] == family) for family in dm.FAMILIES)
                 + (": every window of the group is scored by both arms of every pair" if full else
                    ": a window that one arm alone scored is in no difference"))
    reason = dm.check(lambda: dm.check_registry(registry))
    engines = [item for item in registry["artifacts"] if item.get("engine")]
    bound = len(engines) == 1 and engines[0]["artifact_sha256"] == parity["artifact"]["sha256"] \
        and engines[0]["seed"] == plan["seed_of_record"] and engines[0]["support"] == dm.DEPLOYED_SUPPORT \
        and tool.digest(where / parity["engine"]["directory"] / "model.plan") == parity["engine"]["sha256"] \
        if engines and (where / parity["engine"]["directory"] / "model.plan").is_file() else False
    grader.check(name, f"{cell} registry", reason is None and bound,
                 f"{len(registry['artifacts'])} artifacts with their seed, their threshold and the hash of their budget; "
                 f"one engine, {parity['engine']['sha256'][:16]}, built on {parity['engine']['device']['name']} with "
                 f"TensorRT {parity['engine']['library']['version']} as {parity['engine']['precision']} for the deployed "
                 f"entry of the seed of record, {parity['artifact']['id']} {parity['artifact']['sha256'][:16]}, and the "
                 "file has that hash" if reason is None and bound else
                 f"the registry is refused or its engine is not that of the deployed entry: {reason}")
    captures = parity["captures"]
    grader.check(name, f"{cell} parity", bool(captures) and parity["problems"] == 0,
                 f"the native core with that engine against the reference on the CPU, on {len(captures)} validation "
                 f"archive(s) of the receiver's estimate: no problem within the tolerance that the core declares "
                 "(runtime_parity.json)" if captures and parity["problems"] == 0 else
                 f"{parity['problems']} problems over {len(captures)} archives, first: "
                 + str(next((item["problems"][0] for item in captures.values() if item["problems"]), None))[:200])
    latency, service = parity["latency"], replay["service_us"]
    timed = latency.get("problem") is None and len(service) == 2
    text = "; ".join(f"{backend} {item['mean_us']:.0f} us mean and {item['p99_us_largest_of_runs']:.0f} us at the largest "
                     f"p99 over {item['count']} decodes" for backend, item in service.items())
    grader.check(name, f"{cell} recorded", timed,
                 f"recorded for I-15 and not graded: the PUSCH service time with the tap on, {text}; the latency of the "
                 f"sensor alone over {latency.get('windows')} windows at the pace of the slots (runtime_parity.json)"
                 if timed else f"the service time ({text}) or the latency of the sensor was not recorded: "
                               f"{latency.get('problem')}")
    tap = replay["tap_us"]
    if tap.get("o2_pilot_ls"):
        grader.note(name, f"{cell} recorded, not graded: the pilot stage took {tap['o2_pilot_ls']['service_us']['mean']:.1f} us "
                          "per opportunity in the mean; the receiver's estimate "
                          + (f"{tap['o3_executed']['tap_to_publish_us']['mean']:.1f} us from its tap to its record"
                             if tap.get("o3_executed") else "left no times"))
    (setup["out"] / cell).mkdir()
    for file_name in COPIED:
        shutil.copyfile(where / file_name, setup["out"] / cell / file_name)
    return matrix


def run_records(setup, grader):
    setup["matrices"] = {}
    for cell in setup["plan"]["cells"]:
        try:
            setup["matrices"][cell] = check_cell(setup, grader, cell)
        except (OSError, ValueError, KeyError) as error:
            (setup["out"] / f"records-error-{cell}.txt").write_text(traceback.format_exc())
            grader.check("records", f"{cell} readable", False,
                         f"the records of the cell cannot be read: {type(error).__name__}: {error}")
    return bool(setup["matrices"])


# ---------------------------------------------------------------- refusals
def run_refusals(setup, grader):
    """The seeded faults of the card, each on the rows of this run. Every one must be refused with its rule."""
    name = "refusals"
    matrix = next(iter(setup["matrices"].values()), None)
    if matrix is None:
        return grader.check(name, "rows", False, "there is no matrix to seed a fault into")
    rows = {row["id"]: row for row in matrix["rows"]}
    pair = next(pair for pair in matrix["pairs"] if pair["family"] == "F1")
    first, control, records = rows[pair["row"]], rows[pair["control"]], matrix["inputs"]

    def changed(edit):
        """The first row of the pair with other validation inputs: one episode edited, the record hashed again."""
        record = copy.deepcopy(records[first["inputs"]["validation"]])
        edit(record["episodes"][0])
        del record["sha256"]
        record["sha256"] = dm.sha256_of(record)
        row = copy.deepcopy(first)
        row["inputs"]["validation"] = record["sha256"]
        return row, dict(records, **{record["sha256"]: record})

    def grant_edit(episode):
        key = sorted(episode["grants"])[0]
        episode["grants"][key] = "0" * 64

    def pair_with(edit):
        row, table = changed(edit)
        return dm.check(lambda: dm.check_pair(row, control, "F1", table))

    def row_with(source, **fields):
        row = copy.deepcopy(source)
        for key, value in fields.items():
            row[key] = value
        return dm.check(lambda: dm.check_row(row))

    held = copy.deepcopy(control)
    held["seeds"][0]["threshold"]["group"] = "held_out"
    deployed = copy.deepcopy(next(row for row in matrix["rows"] if row["trained_on"] == dm.TRUTH_STAGE))
    deployed["predictor"]["deployed"] = True
    lines = [{"set": "s", "episode": f"ep-{index}", "case": "a", "period": 0, "slot": 7} for index in range(3)]
    slots = [{"slot": 7}, {"slot": 7}]
    covered = dm.coverage(lines, lines[:2], [("s", f"ep-{index}", "a", 0) for index in range(3)])
    found = {
        "another noise seed in one arm": (pair_with(lambda episode: episode.update(noise_seed=1 + episode["noise_seed"])),
                                          "noise"),
        "another allocation in one arm": (pair_with(grant_edit), "grant"),
        "rows of two scene pairs joined by their slot": (dm.check(lambda: dm.join_windows(slots, slots)), "slot alone"),
        "a deployed predictor with a field derived from o0_reference": (dm.check(lambda: dm.check_row(deployed)),
                                                                        dm.TRUTH_STAGE),
        "a threshold chosen on held_out": (dm.check(lambda: dm.check_row(held)), "held_out"),
        "a row of o3_executed without the backend that produced it": (row_with(control, producer=None), "backend"),
        "a row that reads held_out under the draft": (row_with(control, group="held_out"), "rule 1"),
        "a pair on two budgets": (dm.check(lambda: dm.check_pair(dict(first, budget={"sha256": "0" * 64}), control, "F1",
                                                                 records)), "budget"),
    }
    for what, (reason, word) in found.items():
        grader.check(name, what, reason is not None and word in reason,
                     f"refused: {reason[:230]}" if reason else "it was not refused")
    grader.check(name, "coverage of three rows with two paired",
                 (covered["paired"], covered["of"], covered["first_only"]) == (2, 3, 1),
                 f"a comparison of three windows of which two were scored by both arms states its coverage as "
                 f"{covered['paired']} of {covered['of']}, with {covered['first_only']} window scored by one arm alone "
                 "and in no difference")
    return True


# ---------------------------------------------------------------- cost
def run_cost(setup, grader):
    """What the job will cost on this host, scaled from what the quick job measured. Written, not graded."""
    name, plan, study, job = "cost", setup["plan"], setup["study"], setup["job"]
    cells = {}
    for cell, item in plan["cells"].items():
        replay = tool.read_json(job / cell / tool.RECORDS["replay"])
        fits = tool.read_json(job / cell / tool.RECORDS["fit"])
        matrix = tool.read_json(job / cell / tool.RECORDS["score"])
        manifest = tool.read_json(ROOT / item["set_dir"] / "manifest.json")
        entries = sum(manifest["counts"]["by_group"][role] for role in tool.ROLES)
        probed = sum(capture["opportunities"] for capture in replay["captures"])
        scale = 2 * entries * item["periods"] * len(item["slots"]) / probed
        epochs = study["budget"]["cusense_like"]["optimizer"]["epochs"] / plan["budget"]["cusense_like"]["optimizer"]["epochs"]
        fitted = sum(fit["seconds"] for fit in fits["fits"] if fit["chain"] == "cusense_like")
        size = sum(path.stat().st_size for path in (job / cell).rglob("*") if path.is_file())
        cells[cell] = {
            "opportunities": {"probe": probed, "job": int(round(probed * scale))},
            "seconds": {"replay": replay["seconds"]["replay"] * scale, "windows": replay["seconds"]["windows"] * scale,
                        "fits_upper": fitted * scale * epochs * len(study["seeds"]),
                        "score": matrix["seconds"]["score"] * scale * len(study["seeds"])},
            "bytes": int(size * scale), "probe_bytes": size}
        cells[cell]["hours"] = sum(cells[cell]["seconds"].values()) / 3600.0
    record = {"schema": COST_SCHEMA, "index": INDEX, "plan_sha256": plan["sha256"], "host": platform.node(),
              "rule": "every time and every byte of the quick job, scaled by the opportunities of the open groups of "
                      "the set; a fit also by its epochs and by the three seeds. The start of a process is scaled with "
                      "it, so the fits are an upper estimate",
              "cells": cells, "hours": sum(item["hours"] for item in cells.values()),
              "bytes": sum(item["bytes"] for item in cells.values())}
    write_json(setup["out"] / "cost.json", record)
    return grader.check(name, "written", record["hours"] > 0,
                        "the job, python scripts/stage_matrix.py run, scaled from this quick job: "
                        + "; ".join(f"{cell} about {item['hours']:.1f} h ({item['seconds']['replay'] / 3600:.1f} h of "
                                    f"replay, {item['seconds']['windows'] / 3600:.1f} h of windows, at most "
                                    f"{item['seconds']['fits_upper'] / 3600:.1f} h of fits, "
                                    f"{item['seconds']['score'] / 3600:.1f} h of scoring) and {item['bytes'] / 1e9:.1f} GB "
                                    f"for {item['opportunities']['job']} opportunities" for cell, item in cells.items())
                        + f": about {record['hours']:.1f} h and {record['bytes'] / 1e9:.1f} GB in all (cost.json). "
                          "Written for review, not graded")


def plan_only(config, args):
    plan, _, _ = tool.resolve(ROOT / config["study"], probe=config["mode"] == "probe")
    job = Path(args.job) if args.job else tool.default_job(plan)
    absent = tool.describe(plan, job if config["mode"] == "matrix" else Path("<the run directory>/job"))
    planned, realized = planned_cells(config["records"]), realized_cells()
    print(f"  cell list: {len(planned)} planned cells name {INDEX}, {len(realized)} are realized by the matrix")
    if config["mode"] == "matrix":
        print("  job: " + ("complete" if tool.complete(plan, job) else "not complete on this host"))
    if set(planned) != set(realized):
        raise ConfigError("the cell list and the matrix do not name the same cells")
    print(f"domain_matrix: the plan resolves in the mode {config['mode']}; {absent} set(s) are not traced on this host; "
          "nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--job", type=Path, help="mode matrix: the directory of the job (default: that of its plan)")
    parser.add_argument("--reference-entry", action="append", default=[], metavar="CELL=DIR",
                        help="mode probe: the accepted reference entry that binds the transmit grids of a cell")
    parser.add_argument("--host-free", action="store_true",
                        help="mode probe outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan_only(config, args)
    except (ConfigError, tool.JobError, dm.DomainError, ws.WorkshopError, ValueError, OSError) as error:
        parser.exit(2, f"domain_matrix: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "domain_matrix: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"domain_matrix: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, mode = Grader(), config["mode"]
    names = CASES[mode]
    setup = {"config": config, "out": out, "job_arg": args.job, "host_held": not args.host_free,
             "references": dict(item.split("=", 1) for item in args.reference_entry)}
    runners = {"study": run_study, "job": run_job, "records": run_records, "refusals": run_refusals, "cost": run_cost}
    ready = True
    for case in names:
        before = len(grader.results)
        if not ready and case != "study":
            grader.check(case, "blocked", False, "an earlier case did not pass: the case was not run")
            continue
        try:
            passed = runners[case](setup, grader)
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
            passed = False
        if len(grader.results) == before:
            grader.check(case, "driver", False, "the case produced no check")
        if case in ("study", "job") and not passed:
            ready = False
    failed = grader.failed()
    cases_passed = [case for case in names if not grader.failed(case)]
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "mode": mode, "run_id": out.parent.name,
        "cases": len(names), "cases_passed": len(cases_passed), "cases_failed": len(names) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: the job of this host is not complete or a record is refused",
        "acceptance": "build accepted: the matrix, the registry and the parity record of both cells are written and "
                      "nothing is graded" if mode == "matrix" else
                      "no acceptance: the quick job closes the step's check, and the job itself runs outside the gate",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "job": tool.shown(setup["job"]) if setup.get("job") else None,
        "plan_sha256": setup["plan"]["sha256"] if setup.get("plan") else None, "results": grader.results}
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
        "launched": "the quick job: the patched receiver, the fits, the engine and the native core" if mode == "probe"
                    else "nothing: the records of the job were read and verified",
        "files": {path.name: tool.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"domain_matrix: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
