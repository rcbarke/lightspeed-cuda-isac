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

Since implementation index I-06.5 the same gate closes that half step, which reads what the job
of I-06 kept and launches nothing. Three more cases, in both modes, whose lines carry its index:

  controls_job        probe: scripts/stage_controls.py runs its quick job in the run directory,
                      on the archives of the quick job above. matrix: the state of the job of the
                      half step, results/runs/i06-controls-<plan hash> or --controls-job
  controls_records    each cell: the windows of I-06 reproduced, the heads and the templates by
                      hash, every count again from the scores at both targets, the pairs through
                      their checker, the floors of rule 14, the registry, and the records beside
                      the rows; five records of each cell copied into the run
  controls_refusals   the unit vectors of the card, seeded into the rows and the templates of
                      this run

The floors are a condition in the mode matrix. A quick check reads a few entries: it writes their
floors and holds no row to them.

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
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import stage_controls as controls  # noqa: E402
import stage_matrix as tool  # noqa: E402

CONFIG_SCHEMA = "integration-config/domain_matrix/v1"
GRADE_SCHEMA = "integration-grade/v1"
COST_SCHEMA = tool.COST_SCHEMA
INDEX, SELECTOR, HALF = dm.INDEX, dm.SELECTOR, sc.INDEX
MODES = ("probe", "matrix")
HALF_CASES = ("controls_job", "controls_records", "controls_refusals")
CASES = {"probe": ("study", "job", "records", "refusals") + HALF_CASES + ("cost",),
         "matrix": ("study", "job", "records", "refusals") + HALF_CASES}
# The cases that a case needs: where one of them did not pass, the case is not run.
NEEDS = {"job": ("study",), "records": ("study", "job"), "refusals": ("study", "job"), "controls_job": ("study", "job"),
         "controls_records": ("controls_job",), "controls_refusals": ("controls_job",), "cost": ("study", "job")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "study", "records", "controls", "expect"}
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
    if not isinstance(expect, dict) or set(expect) != {"cells", "rows", "pairs", "controls"} \
            or list(expect["cells"]) != list(dm.CELL_SHORT) or type(expect["rows"]) is not int \
            or set(expect["pairs"]) != set(dm.FAMILIES):
        raise ConfigError("expect names both cells, the rows of the matrix of a cell and its pairs by family")
    half = expect["controls"]
    if not isinstance(config["controls"], dict) or set(config["controls"]) != {"study"} \
            or not isinstance(half, dict) or set(half) != {"rows", "by_role", "pairs"} or type(half["rows"]) is not int \
            or set(half["by_role"]) != set(sc.ROLES) or set(half["pairs"]) != set(sc.FAMILIES):
        raise ConfigError(f"controls names the study of {HALF}, and expect.controls the rows of a cell of that step, by "
                          "role, and its pairs by family")
    return config


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    @staticmethod
    def index_of(case):
        """The index that a line carries: that of the half step for its cases."""
        return HALF if case in HALF_CASES else INDEX

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {self.index_of(case)} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {self.index_of(case)} {case} {detail}")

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


def half_cells(records):
    """The planned cells of the cell list that the half step realizes, for DeepSig-OCUDU at both cells: {id: cell}."""
    found = {}
    for text in (ROOT / records / ws.CELLS_FILE).read_text(encoding="ascii").splitlines():
        if text.strip():
            cell = json.loads(text)
            if HALF in cell.get("built_in", []):
                found[cell["id"]] = cell
    return found


def matrix_cells():
    """What the matrix of I-06 still realizes of the cell list: its positions without those of the delay-Doppler chain.

    The rows of that chain stay in the record of the job, and I-06.5 replaces them: the planned
    cells they realized name the half step since its patch.
    """
    replaced = sc.replaced_cells()
    return {key: places for key, places in realized_cells().items() if key not in replaced}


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
    planned, realized = planned_cells(config["records"]), matrix_cells()
    twice = sorted(key for key, places in realized.items() if len(places) != 1 and not key.startswith("f5-"))
    grader.check(name, "cell list", set(planned) == set(realized) and not twice,
                 f"the {len(planned)} planned cells of the families F1, F2, F5 and F10 that name {INDEX} are each "
                 "realized by one position of the matrix of their cell: the diagonal of the cuSense-like chain is F1, "
                 "its executed column F2, and the deployed entry serves the runtime family. The rows of the "
                 f"delay-Doppler chain stay in the record and realize no cell: {HALF} replaces them"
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
    # Rule 8 of the testing page: a start of the job needs a recorded approval of its cost since I-06.5.
    approval = tool.read_approval()
    if approval is not None and approval.get("binding_sha256") == tool.binding_of(plan):
        grader.note(name, f"the cost of this job was approved by {approval['approved_by']} at {approval['utc']}, about "
                          f"{approval['cost']['hours']:.1f} h ({tool.APPROVAL})")
    else:
        grader.note(name, f"no recorded approval binds this study ({tool.APPROVAL}): " + (
            "the job is complete, so nothing is launched and none is asked for. It ran before the tool asked for one"
            if done and same else "python scripts/stage_matrix.py run refuses to launch a stage without one"))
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
    # A line that passes states what it counted (rule 18 of the testing page): the decisions and those that flip.
    compared = sum((item.get("decisions") or {}).get("compared", item.get("joined", 0)) for item in captures.values())
    flips = [flip for item in captures.values() for flip in item.get("flips") or []]
    inside = sum(bool(flip.get("within_tolerance")) for flip in flips)
    grader.check(name, f"{cell} parity", bool(captures) and parity["problems"] == 0,
                 f"the native core with that engine against the reference on the CPU, on {len(captures)} validation "
                 f"archive(s) of the receiver's estimate: {compared} decisions compared, {len(flips)} of them differ "
                 f"between the two runtimes, {inside} of those at the threshold itself and inside the tolerance of the "
                 "logit; no problem within the tolerance that the core declares (runtime_parity.json)"
                 if captures and parity["problems"] == 0 else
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
    (setup["out"] / cell).mkdir(exist_ok=True)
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


# ---------------------------------------------------------------- the half step: its job
def run_controls_job(setup, grader):
    """The job of the half step: run on the quick job of I-06, or found complete beside the job of I-06."""
    name, config, probe = "controls_job", setup["config"], setup["config"]["mode"] == "probe"
    plan, study, _, source, present = controls.resolve(ROOT / config["controls"]["study"], setup["job"], probe)
    setup.update(controls_plan=plan, controls_study=study)
    grader.check(name, "declared", present,
                 f"the study {config['controls']['study']} {plan['study']['sha256'][:16]} reads the job of {INDEX} of the "
                 f"plan {plan['source']['plan_sha256'][:16]} in {tool.shown(source)} and declares before its job runs: "
                 f"the windows {', '.join(sc.ENTRIES)} with {sc.RECORD_ENTRY} as the window of record, the static step "
                 f"{study['static']}, the stages it fits on and the oracle stage, the target of rule 2 beside "
                 f"{study['targets']['common']['alerts']} alerts of {study['targets']['common']['of']}, the "
                 f"{len(sc.STATISTICS)} statistics with their delay bound of {study['control']['delay_bound_ns']:g} ns, the "
                 f"floor of {study['floors']['value']:g} and {len(study['readings'])} readings of the card for the owner "
                 f"to confirm; plan {plan['sha256'][:16]}" if present else
                 f"{tool.shown(source)} holds no job of {INDEX} for the study to read")
    planned, realized = half_cells(config["records"]), sc.realized_cells()
    grader.check(name, "cell list", set(planned) == set(realized),
                 f"the {len(planned)} planned cells that name {HALF} are each realized by a row of this step: the rows of "
                 "the window of record are those of F1 for the delay-Doppler chain, with an oracle row on the stored "
                 "channel and the cell pusch_dmrs of F3; the five windows on o2_pilot_ls and o3_executed are F13; the "
                 "CNN and the three statistics on three arms are F14"
                 if set(planned) == set(realized) else
                 f"planned and not realized: {sorted(set(planned) - set(realized))}; realized and not planned: "
                 f"{sorted(set(realized) - set(planned))}")
    if not present:
        return False
    if probe:
        job, said = setup["out"] / "controls", []
        try:
            status = controls.run(plan, study, job, source, say=said.append)
            problem = None
        except (controls.JobError, dm.DomainError, ValueError, OSError, KeyError) as error:
            (setup["out"] / "controls-error.txt").write_text(traceback.format_exc())
            status, problem = 1, f"{type(error).__name__}: {error}"
        (setup["out"] / "controls.log").write_text("\n".join(said) + "\n")
        setup["controls_job"] = job
        return grader.check(name, "probe", status == 0,
                            f"scripts/stage_controls.py ran its quick job in {tool.shown(job)} on the archives of the "
                            f"quick job above: {len(controls.STAGES)} stages at each cell, on the CPU, with no receiver, "
                            "no fit of the CNN and no lock (controls.log)" if status == 0 else
                            f"the quick job of the half step did not finish: {problem} (controls.log, controls-error.txt)")
    job = Path(setup["controls_arg"]) if setup.get("controls_arg") else controls.default_job(plan)
    setup["controls_job"] = job
    state, done = controls.state(plan, job), controls.complete(plan, job)
    known = controls.read_json(job / "job.json") if (job / "job.json").is_file() else {}
    same = known.get("plan", {}).get("sha256") == plan["sha256"]
    return grader.check(name, "complete", done and same,
                        f"the job of the plan {plan['sha256'][:16]} in {tool.shown(job)} is complete: "
                        + "; ".join(f"{cell} " + ", ".join(stage for stage in controls.STAGES if found[stage])
                                    for cell, found in state.items())
                        + f"; it ran on {known.get('host')} at the commit {str(known.get('commit'))[:12]}"
                        if done and same else
                        f"{tool.shown(job)} holds no complete job of the plan {plan['sha256'][:16]}: "
                        + "; ".join(f"{cell} lacks " + (", ".join(stage for stage in controls.STAGES if not found[stage])
                                                       or "a record beside its rows") for cell, found in state.items())
                        + ". Run it: python scripts/stage_controls.py run")


# ---------------------------------------------------------------- the half step: its records
def scores_of_row(row, seed, where, source):
    """The scores behind one seed of a row, from the file that holds them: (scores, windows, whose list names them)."""
    tag, arm = row["acquisition"]["tag"], dm.arm_name(row["tested_on"], row["support"])
    if row["chain"] == "delay_doppler":
        kept = controls.read_json(where / "scores" / "delay_doppler" / tag / f"{dm.SHORT[row['trained_on']]}.json")
        kept = kept["tested"][dm.SHORT[row["tested_on"]]]
        return kept["logits"], kept["windows"], "step"
    if row["chain"] == "cusense_like":
        kept = controls.read_json(source / "scores" / "cusense_like" / arm / f"seed-{seed}.json")["tested"][arm]
        return kept["logits"], kept["windows"], "job"
    kept = controls.read_json(where / "scores" / "control" / f"{arm}.json")
    return kept["statistics"][row["predictor"]["statistic"]], kept["windows"], "job"


def check_controls_cell(setup, grader, cell):
    """Everything that one cell of the job of the half step states, read again. Returns its record."""
    from ocudu_cuda_isac.episodes import stage_controls as evaluator
    from ocudu_cuda_isac.sensing import presence
    from ocudu_cuda_isac.sensing import template_control as tc

    name, plan, study = "controls_records", setup["controls_plan"], setup["controls_study"]
    expect, quick = setup["config"]["expect"]["controls"], setup["controls_plan"]["mode"] == "probe"
    where, source = setup["controls_job"] / cell, setup["job"] / cell
    scan, heads, scores, control, position, record = (controls.read_json(where / controls.RECORDS[stage])
                                                      for stage in controls.STAGES)
    registry, fidelity = controls.read_json(where / controls.REGISTRY_FILE), controls.read_json(where / controls.FIDELITY_FILE)
    spread = controls.read_json(where / controls.SPREAD_FILE)
    windows = controls.read_json(where / "windows.json")["windows"]
    same = all(item["plan_sha256"] == plan["sha256"] and item["cell"] == cell
               for item in (scan, heads, scores, control, position, record, registry, fidelity, spread))
    # The windows of I-06, formed again as that step built them, before a window of this step was kept.
    found = scan["reproduced"]
    whole = same and scan["source"]["plan_sha256"] == plan["source"]["plan_sha256"] and all(
        item["formed"] == item["of_the_job"] == item["identical"] > 0 for roles in found.values() for item in roles.values())
    first = next(iter(found.values()))
    grader.check(name, f"{cell} reproduced", whole,
                 f"{len(scan['captures'])} kept captures of the job of {INDEX} were verified against the record of their "
                 "replay and read once. The windows of that step, formed again as it built them, are those that the job "
                 "wrote, by their vector and their label: "
                 + ", ".join(f"{item['identical']} of {item['of_the_job']} {role}" for role, item in first.items())
                 + f" windows on each of {', '.join(sc.ARM_STAGE[arm] for arm in found)}, "
                 + f"{sum(item['identical'] for item in first.values())} of {sum(item['of_the_job'] for item in first.values())}"
                 + " per stage" if whole else
                 "a record of the cell names another plan or another cell, or the windows of the job were not reproduced: "
                 + "; ".join(f"{arm} {role} {item['identical']} of {item['of_the_job']}"
                             for arm, roles in found.items() for role, item in roles.items()))
    # The windows of this step and their acquisition time.
    counts, acquisition = scan["windows"], scan["acquisition"]
    closed = all(item["closed"] == item["expected"] > 0 for roles in counts.values() for item in roles.values())
    timed = all(len(item["measured_us"]) == 1 and abs(item["measured_us"][0] / 1000.0 - item["planned_ms"]) <= 0.001
                for item in acquisition.values())
    grader.check(name, f"{cell} windows", closed and timed,
                 "every window of every entry closed, and each entry has one acquisition time, that of its numerology, "
                 "from its first sample to the end of its last: "
                 + "; ".join(f"{tag} {counts[tag]['training']['closed']} training and {counts[tag]['validation']['closed']} "
                             f"validation windows of {acquisition[tag]['samples']} samples in "
                             + (f"{acquisition[tag]['measured_us'][0] / 1000.0:.2f} ms" if acquisition[tag]["measured_us"]
                                else "no measured time") for tag in sc.ENTRIES) if closed and timed else
                 "; ".join(f"{tag} {role} {item['closed']} of {item['expected']}" for tag, roles in counts.items()
                           for role, item in roles.items() if item["closed"] != item["expected"])
                 + "; measured " + ", ".join(f"{tag} {item['measured_us']} us against {item['planned_ms']} ms planned"
                                             for tag, item in acquisition.items()))
    # Every head again, by its hash, with its samples and its scores.
    opened, bad = 0, []
    for fit in heads["fits"]:
        try:
            presence.open_artifact(where / fit["directory"] / "artifact", fit["artifact_sha256"])
            opened += 1
        except presence.PresenceError as error:
            bad.append(f"{fit['id']}: {error}")
        point, threshold = heads["operating_points"][fit["window"]], fit["threshold"]
        if threshold["target_false_alarm"] != point["target"] or threshold["negatives"] != point["negatives"] \
                or threshold["exceeding"] > threshold["allowed"]:
            bad.append(f"{fit['id']}: its threshold is not that of the operating point of its window")
    for tag, arms in scan["samples"].items():
        for arm, roles in arms.items():
            for role, entry in roles.items():
                if entry["file"] and controls.digest(where / entry["file"]) != entry["sha256"]:
                    bad.append(f"the sample file of {tag} {arm} {role} changed")
    bad += [f"the score file {file_name} changed" for file_name, value in scores["files"].items()
            if controls.digest(where / file_name) != value]
    wanted = len(sc.ENTRIES) * len(sc.FITTED)
    points = heads["operating_points"]
    grader.check(name, f"{cell} heads", not bad and opened == len(heads["fits"]) == wanted,
                 f"{opened} heads verify by their hashes: the linear head of Sprint 3.4 on {len(sc.ENTRIES)} windows and on "
                 f"{', '.join(sc.FITTED)}, on one budget; each was thresholded on the validation negatives of its own arm: "
                 + ", ".join(f"{tag} {points[tag]['negatives']} at " + (f"{points[tag]['target']:.4g}" if points[tag]["resolved"]
                                                                       else "no target, which a quick check allows")
                             for tag in sc.ENTRIES)
                 + "; every sample file and every score file has the hash of its record" if not bad and opened == wanted else
                 f"{len(bad)} problems, {opened} of {wanted} heads: " + "; ".join(bad[:3]))
    # The templates of the control, by their hashes, and the bound of the delay statistic.
    bad, held = [], {}
    for arm, item in control["arms"].items():
        try:
            _, held[arm] = tc.open_templates(where / item["directory"], item["templates_sha256"])
        except tc.TemplateError as error:
            bad.append(f"{arm}: {error}")
            continue
        delay, pooled = item["delay"], item["artifacts_with_the_pooled_template"]
        if controls.digest(where / item["scores"]["file"]) != item["scores"]["sha256"]:
            bad.append(f"{arm}: the file of its statistics changed")
        if delay["bound_ns"] != study["control"]["delay_bound_ns"] \
                or tc.delay_bin(delay["bound_ns"], delay["positions"], delay["spacing_hz"]) != delay["bin"]:
            bad.append(f"{arm}: the delay bin is not that of the declared bound")
        if not pooled["same"] == pooled["of"] > 0:
            bad.append(f"{arm}: the pooled template is that of {pooled['same']} of {pooled['of']} artifacts of the CNN")
        if (item["calibration"]["group"], item["calibration"]["label"]) != ("training", 0):
            bad.append(f"{arm}: its templates were not fitted on target-absent training windows")
    equal = control["same_bytes"]["windows"]
    if not all(item["equal_by_hash"] == item["windows"] > 0 for item in equal.values()):
        bad.append(f"the tensors of {control['same_bytes']['arm']} are not those of {control['same_bytes']['of']}")
    setup.setdefault("templates", {})[cell] = {arm: (held[arm], control["arms"][arm]["delay"]["bin"]) for arm in held}
    one = next(iter(control["arms"].values()))
    grader.check(name, f"{cell} templates", not bad and list(control["arms"]) == list(sc.CONTROL_ARMS),
                 f"the templates of {len(held)} arms verify by their hashes, one over every clutter state and one for each "
                 f"of {', '.join(one['states'])}, fitted on {one['calibration']['windows']} target-absent training windows "
                 "that the sample file of the job names by its hash; the pooled template is the one that every artifact "
                 f"of the CNN on its arm holds; the bound of {one['delay']['bound_ns']:g} ns is "
                 + ", ".join(f"bin {item['delay']['bin']} of {item['delay']['bin_ns']:.2f} ns on {arm}"
                             for arm, item in control["arms"].items())
                 + f"; {control['same_bytes']['arm']} holds the bytes of {control['same_bytes']['of']}, "
                 + ", ".join(f"{item['equal_by_hash']} of {item['windows']} {role} tensors equal by hash"
                             for role, item in equal.items()) if not bad else f"{len(bad)} problems: " + "; ".join(bad[:3]))
    # The rows: their checker, the cells they realize, and the files beside them.
    reason = dm.check(lambda: sc.check_controls(record))
    found = record.get("counts", {})
    beside = all(controls.digest(where / file_name) == value for file_name, value in record["files"].items()) \
        and controls.digest(where / record["position"]["file"]) == record["position"]["sha256"]
    mine = sorted(key for key, place in sc.realized_cells().items() if place[0] == cell)
    shaped = reason is None and beside and found.get("rows") == expect["rows"] and found.get("by_role") == expect["by_role"] \
        and found.get("cells_realized") == mine
    grader.check(name, f"{cell} rows", shaped,
                 f"{found.get('rows')} rows pass the checker, each with the acquisition time of its window, the background "
                 f"it was given and its counts by noise level and clutter state: {found.get('by_role', {}).get('F1')} rows "
                 f"of F1 on the window of record with {found.get('by_role', {}).get('exploratory')} cells off its diagonal, "
                 f"{found.get('by_role', {}).get('F13')} of F13, {found.get('by_role', {}).get('F14')} of F14 and "
                 f"{found.get('by_role', {}).get('oracle')} oracle rows on the stored channel; they realize the "
                 f"{len(mine)} planned cells of this cell, and the records beside them have the hashes that the rows name"
                 if shaped else f"the rows are refused, have another shape or a file beside them changed: {reason or found}")
    # Every count again from the scores of the windows, at both targets, and by condition.
    table = controls.read_json(source / "split.json")
    conditions, labels_of, common = sc.conditions_of(table), table["labels"], plan["targets"]["common"]
    known = {"job": controls.read_json(source / "windows.json")["windows"]}
    moved, off, recounted, worst = [], [], 0, 0.0
    for row in record["rows"]:
        tag = row["acquisition"]["tag"]
        half = scan["windows"][tag]["validation"]["expected"] // 2
        expected = {"present": half, "absent": half}
        if row["role"] == "oracle":
            answers = controls.read_json(where / "oracle" / f"{tag}.json")["validation"]
            recounted += 1
            if evaluator.oracle_counts(answers, expected) != row["seeds"][0]["detection"]:
                moved.append(row["id"])
            continue
        for entry, by in zip(row["seeds"], row["by_condition"]):
            values, names, which = scores_of_row(row, entry["seed"], where, source)
            listed = windows[tag] if which == "step" else known["job"]
            labels = [labels_of[listed[key]["case"]] for key in names]
            pairs = [listed[key]["episode"] for key in names]
            point = sc.operating_point(labels.count(0), common, quick)
            if point != row["operating_point"]:
                off.append(row["id"])
            again = sc.seed_entry(entry["seed"], entry["artifact_sha256"], values, labels, point, expected)
            counted = {"seed": entry["seed"],
                       "rule_2": sc.by_condition(values, labels, pairs, conditions, again["threshold"]["logit"]),
                       "common": sc.by_condition(values, labels, pairs, conditions, again["common"]["threshold"]["logit"])}
            recounted += 1
            if any(again[key] != entry[key] for key in ("threshold", "detection", "common")) or counted != by:
                moved.append(row["id"])
            if "frozen_minus_recomputed" in entry:
                worst = max(worst, abs(entry["frozen_minus_recomputed"]))
    limit = study["tolerance"]["diagonal_logit"]
    grader.check(name, f"{cell} recount", not moved and not off and worst <= limit,
                 f"{recounted} seeds of rows were counted again from the scores of their windows: the operating point of "
                 "each from its validation negatives, with the alerts that the common target of "
                 f"{common['alerts']} of {common['of']} allows counted in integers; the threshold and the decisions at both "
                 "targets; and the counts by noise level and clutter state. Each is the one its row states. Where a fit "
                 f"froze a threshold, the one computed here lies within {worst:.2e} of it (declared: {limit:g})"
                 if not moved and not off and worst <= limit else
                 f"{len(moved)} rows state another threshold or count than their scores give, first {moved[:1]}; "
                 f"{len(off)} state another operating point, first {off[:1]}; the largest difference from a frozen "
                 f"threshold is {worst:.3g}")
    # The pairs, through their checker, with what a floor took out of them.
    names = {item["row"] for item in record["blocked"]}
    full = sc.pairs_of(record["rows"], record["inputs"], ())
    by_family = {family: sum(1 for item in full if item[0] == family) for family in sc.FAMILIES}
    kept = sorted((family, first, second) for family, first, second, _ in full if not {first, second} & names)
    pairs = record["pairs"]
    listed = sorted((pair["family"], pair["row"], pair["control"]) for pair in pairs)
    joined = bool(pairs) and all(pair["coverage"]["of"] > 0 for pair in pairs)
    every = all(pair["coverage"]["paired"] == pair["coverage"]["of"] for pair in pairs)
    grader.check(name, f"{cell} pairs", by_family == expect["pairs"] and kept == listed and joined,
                 "; ".join(f"{family}, which varies {sc.FAMILIES[family]}: {sum(pair['family'] == family for pair in pairs)} "
                           f"of {by_family[family]} pairs" for family in sc.FAMILIES)
                 + ". Each pair shares its inputs and differs in one factor; a pair of F13 is joined by member and compared "
                 f"at {common['alerts']} of {common['of']}, and a pair of F14 is one window, one set of calibration windows "
                 "and one operating point; no pair joins the delay-Doppler chain with the CNN or a statistic (rule 13)"
                 + ("; every window or member of the group is scored by both arms of every pair" if every else
                    "; a window that one arm alone scored is in no difference")
                 + (f"; {len(full) - len(kept)} pair(s) hold a blocked row and are not formed" if len(full) != len(kept) else "")
                 if by_family == expect["pairs"] and kept == listed and joined else
                 f"the rows give the pairs {by_family} and the record lists {len(listed)}, of which the rows give {len(kept)}")
    # The floors of rule 14.
    again = {item["row"]: item for item in sc.floors_of(record["rows"], study["floors"])}
    stated = {item["row"]: item for item in record["floors"]}
    job_rows = {row["id"]: row for row in controls.read_json(source / "domain_matrix.json")["rows"]}
    figures = all(stated.get(key) == item for key, item in again.items()) and all(
        (job_rows[key]["summary"].get("area_under_curve") or {}).get("least") == item["area_under_curve"]
        for key, item in stated.items() if key not in again)
    under = sc.blocked_of(record["floors"])
    held_rows = [item for item in record["floors"] if item["kind"] == "arm_of_a_pair"]
    told = [item for item in record["floors"] if item["kind"] == "reported"]
    least = min((item for item in held_rows if item["area_under_curve"] is not None),
                key=lambda item: item["area_under_curve"], default=None)
    text = (f"the floor of rule 14, an area under the curve of {study['floors']['value']:g} on validation windows, is a "
            f"condition of {len(held_rows)} rows: every diagonal row of the CNN, the delay-Doppler chain on "
            f"{' and '.join(study['floors']['arms']['delay_doppler']['windows'])} at "
            f"{' and '.join(study['floors']['arms']['delay_doppler']['stages'])}, and "
            f"{', '.join(study['floors']['arms']['statistics'])}"
            + (f"; the least of them is {least['area_under_curve']:.4f}, {least['row']}" if least else ""))
    low = [item for item in told if not item["passes"]]
    reported = (f". It is reported for {len(told)} more rows, arms of no pair that ranks a chain, of which {len(low)} lie "
                "under it" + (": " + ", ".join(f"{item['row']} "
                                               + ("no figure" if item["area_under_curve"] is None
                                                  else format(item["area_under_curve"], ".3f")) for item in low[:8])
                              + (f" and {len(low) - 8} more" if len(low) > 8 else "") if low else ""))
    if quick:
        grader.check(name, f"{cell} floors", figures and not record["blocked"] and record["floors_checked"] is False,
                     text + reported + f". A quick check reads a few entries: it writes the floors and holds no row to "
                     f"them, and {len(under)} would be blocked on these entries" if figures else
                     "a floor of the record is not the figure of its row")
    else:
        passed = figures and not under and record["blocked"] == under and record["floors_checked"] is True
        grader.check(name, f"{cell} floors", passed,
                     text + ": each passes, and no row is blocked" + reported if passed else
                     (f"{len(under)} row(s) lie under a floor that is a condition of them and are blocked rows, with which "
                      "the step is not accepted: " + "; ".join(f"{item['row']}: {item['reason']}" for item in under[:4])
                      if figures else "a floor of the record is not the figure of its row"))
    # The registry of the heads and the templates.
    reason = dm.check(lambda: sc.check_registry(registry))
    bound = {item["id"]: item["artifact_sha256"] for item in registry["heads"]} \
        == {fit["id"]: fit["artifact_sha256"] for fit in heads["fits"]} \
        and {item["arm"]: item["sha256"] for item in registry["templates"]} \
        == {arm: item["templates_sha256"] for arm, item in control["arms"].items()}
    grader.check(name, f"{cell} registry", reason is None and bound,
                 f"{len(registry['heads'])} heads, each with its window, its stage, its threshold and the hash of its "
                 f"budget, and the templates of {len(registry['templates'])} arms, each with its calibration windows and "
                 "its delay bin, by the hashes of the artifacts that were verified above (controls_registry.json)"
                 if reason is None and bound else f"the registry is refused or names other hashes than the job: {reason}")
    # What no check of I-06 measured: recorded, by hash, and not graded.
    rows, limit = position["rows"], position["tolerance"]["map_logit"]
    seeds = len(plan["source"]["seeds"])
    gap = max((row["formed_again"]["largest_logit_difference"] for row in rows), default=None)
    both = fidelity["by"].get("all", {})
    present = len(rows) == 5 * seeds and set(position["predictors"]) == set(study["position"]["predictors"]) \
        and "o2_pilot_ls" in both and "o3_executed" in both and len(spread["cusense_like"]) == seeds * len(study["spread"]["tested"])
    means = sorted(row["per_window"]["mean_m"] for row in rows if row["per_window"])
    centre = position["predictors"].get("centre_of_the_area", {}).get("per_window") or {}
    differ = [item["decisions_that_differ"] for item in spread["cusense_like"]]
    grader.check(name, f"{cell} recorded", present,
                 "recorded and not graded. Position (position.json): the error of every target-present validation window "
                 f"of {len(rows)} diagonal models of the CNN, {means[0]:.2f} to {means[-1]:.2f} m in the mean, and at the "
                 "last window of each member after the smoothing of the artifact, beside a predictor that always answers "
                 f"the centre of the area, {centre.get('mean_m', float('nan')):.2f} m in the mean. Fidelity "
                 f"(stage_fidelity.json): against the stored channel o2_pilot_ls lies at "
                 f"{both['o2_pilot_ls']['error_db']:.1f} dB and o3_executed at {both['o3_executed']['error_db']:.1f} dB over "
                 f"{both['opportunities']} opportunities, with each noise level and clutter state beside it. Spread of a "
                 f"fit (fit_spread.json): two fits of one seed on equal tensors differ in {min(differ)} to {max(differ)} "
                 f"decisions of {spread['cusense_like'][0]['windows']}" if present and means and differ else
                 f"a record beside the rows is not whole: {len(rows)} position rows for {5 * seeds} models, "
                 f"{len(spread['cusense_like'])} comparisons of two fits")
    if gap is not None:
        grader.note(name, f"{cell} position, not graded: the maps were formed again on the CPU, and the largest difference "
                          f"of a logit from the one that the job wrote is {gap:.2e} (declared: {limit:g})"
                          + ("" if gap <= limit else ". It is beyond the declared tolerance: the errors of position.json "
                                                     "are those of the maps formed here"))
    (setup["out"] / cell).mkdir(exist_ok=True)
    for file_name in controls.COPIED:
        shutil.copyfile(where / file_name, setup["out"] / cell / file_name)
    return record


def run_controls_records(setup, grader):
    setup["controls"] = {}
    for cell in setup["controls_plan"]["cells"]:
        try:
            setup["controls"][cell] = check_controls_cell(setup, grader, cell)
        except (OSError, ValueError, KeyError) as error:
            (setup["out"] / f"controls-error-{cell}.txt").write_text(traceback.format_exc())
            grader.check("controls_records", f"{cell} readable", False,
                         f"the records of the cell cannot be read: {type(error).__name__}: {error}")
    return bool(setup["controls"])


# ---------------------------------------------------------------- the half step: its refusals
def run_controls_refusals(setup, grader):
    """The unit vectors of the card of the half step, seeded into the rows and the templates of this run."""
    import numpy as np

    from ocudu_cuda_isac.sensing import template_control as tc

    name = "controls_refusals"
    cell, record = next(iter(setup.get("controls", {}).items()), (None, None))
    if record is None:
        return grader.check(name, "rows", False, "there are no rows to seed a fault into")
    rows, records = {row["id"]: row for row in record["rows"]}, record["inputs"]
    short = dm.CELL_SHORT[cell]
    one = rows[sc.row_id(short, "delay_doppler", sc.ONE_PERIOD, "o2_pilot_ls", "o2_pilot_ls")]
    other = rows[sc.row_id(short, "delay_doppler", sc.RECORD_ENTRY, dm.EXECUTED_STAGE, dm.EXECUTED_STAGE)]
    oracle = rows[sc.row_id(short, "delay_doppler", sc.RECORD_ENTRY, sc.ORACLE, sc.ORACLE, oracle=True)]
    cnn = rows[sc.row_id(short, "cusense_like", sc.ONE_PERIOD, "o2_pilot_ls", "o2_pilot_ls")]
    statistic = rows[sc.row_id(short, sc.CONTROL_CHAIN, sc.ONE_PERIOD, "o2_pilot_ls", "o2_pilot_ls",
                               statistic="template_delay")]

    def changed(source, **fields):
        row = copy.deepcopy(source)
        for key, value in fields.items():
            row[key] = value
        return row

    def pair_of(first, second, family="F14", blocked=()):
        return dm.check(lambda: sc.check_pair(first, second, family, records, blocked))

    held = copy.deepcopy(statistic)
    held["seeds"][0]["threshold"]["group"] = "held_out"
    calibration = statistic["background"]["calibration"]
    found = {
        "a pair of F13 on two stages": (pair_of(one, other, "F13"), "differ in their stage"),
        "a pair of F14 on two windows": (pair_of(changed(statistic, acquisition=dict(
            statistic["acquisition"], window_ms=2 * statistic["acquisition"]["window_ms"])), cnn), "read two windows"),
        "a pair of F14 on two sets of calibration windows": (pair_of(changed(statistic, background=dict(
            statistic["background"], calibration=dict(calibration, sha256="0" * 64))), cnn), "calibration windows"),
        "a pair of F14 at two operating points": (pair_of(changed(statistic, operating_point=dict(
            statistic["operating_point"], target=0.5 * statistic["operating_point"]["target"] + 0.25)), cnn),
            "different operating points"),
        "the delay-Doppler chain beside the CNN": (pair_of(one, cnn), "rule 13"),
        "a row under its floor as an arm of a pair": (pair_of(statistic, cnn, blocked=(statistic["id"],)), "blocked row"),
        "an oracle row as an arm of a pair": (pair_of(oracle, other, "F1"), "oracle row"),
        "a template given a validation window": (dm.check(lambda: sc.check_row(changed(statistic, background=dict(
            statistic["background"], calibration=dict(calibration, group="validation"))))), "'validation'"),
        "a template given a target-present window": (dm.check(lambda: sc.check_row(changed(statistic, background=dict(
            statistic["background"], calibration=dict(calibration, label=1))))), "target-absent training windows alone"),
        "a statistic that reads the clutter state of a window it scores": (dm.check(lambda: sc.check_row(changed(
            statistic, background=dict(statistic["background"], states_from="validation")))), "never an input"),
        "a threshold chosen on held_out": (dm.check(lambda: sc.check_row(held)), "held_out"),
        "a row that reads held_out under the draft": (dm.check(lambda: sc.check_row(changed(one, group="held_out"))),
                                                      "rule 1"),
    }
    for what, (reason, word) in found.items():
        grader.check(name, what, reason is not None and word in reason,
                     f"refused: {reason[:230]}" if reason else "it was not refused")
    # The floor: a figure under it on a row it is a condition of gives a blocked row with that reason.
    floors = setup["controls_study"]["floors"]
    low = sc.blocked_of([{"row": statistic["id"], "role": "F14", "kind": "arm_of_a_pair", "area_under_curve": 0.52,
                          "floor": floors["value"], "passes": False},
                         {"row": one["id"], "role": "F13", "kind": "reported", "area_under_curve": 0.52,
                          "floor": floors["value"], "passes": False}])
    grader.check(name, "a chain at 0.52 on a row its floor is a condition of",
                 [item["row"] for item in low] == [statistic["id"]] and "rule 14" in low[0]["reason"],
                 f"blocked: {low[0]['reason'][:160]}; the entry of one period at the same figure is reported and is no "
                 "blocked row" if low else "it was not blocked")
    # The common target in exact arithmetic.
    common = setup["controls_plan"]["targets"]["common"]
    allowed = [sc.common_allowed(count, common) for count in (144, 288, 576, 1152)]
    grader.check(name, "the common target in integers", allowed == [5, 10, 20, 40],
                 f"{common['alerts']} alerts of {common['of']} allow {allowed} among 144, 288, 576 and 1,152 target-absent "
                 "windows, as floor(alerts * windows / of) in integers")
    # The statistics on the templates of this run: a window that is a template, and a state handed to a statistic.
    templates, low_bin = setup["templates"][cell]["o2"]
    states = sorted(key for key in templates if key != tc.POOLED)
    pooled = templates[tc.POOLED]
    own, nearest = tc.score_window(pooled["values"], pooled["count"], templates, low_bin)
    said = dm.check(lambda: tc.score(np.stack([pooled["values"]]), np.stack([pooled["count"]]), templates, low_bin,
                                     states=[states[0]]), tc.TemplateError)
    grader.check(name, "a statistic handed the clutter state of a window", said is not None and "never an input" in said,
                 f"refused: {said[:200]}" if said else "it was not refused")
    state = templates[states[-1]]
    theirs, chosen = tc.score_window(state["values"], state["count"], templates, low_bin)
    apart = len(states) > 1 and theirs["template_energy"] > 0.0
    grader.check(name, "a window that is a template",
                 own["template_energy"] == 0.0 and theirs["template_energy_nearest"] == 0.0 and chosen == states[-1]
                 and (apart or len(states) == 1),
                 f"a window that equals the pooled template of the arm o2 has the energy {own['template_energy']:g}; one "
                 f"that equals the template of the state {states[-1]} has the nearest energy "
                 f"{theirs['template_energy_nearest']:g}, with that template chosen from the window alone, and the energy "
                 f"{theirs['template_energy']:.3g} against the pooled template")
    return True


# ---------------------------------------------------------------- cost
def line_of(points):
    """seconds = start + rate * size through runs of different size, by least squares: (start, rate) or None.

    None where the runs have one size, or where they do not separate a start from a rate: a
    start below zero or a rate that is not positive.
    """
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
    """The time of the runs of a job from the runs of a quick job: (seconds, how it was scaled).

    points are (size, seconds) of the runs that were measured and sizes those of the runs of the
    job. Where the measured runs differ in size, a run costs its start once and its content by
    its size (rule 16 of the testing page). Where they do not, the whole is scaled by the size,
    the start with it, which is an upper estimate and is named as one.
    """
    line = line_of(points)
    if line is None:
        return sum(seconds for _, seconds in points) / sum(size for size, _ in points) * sum(sizes), "proportional_upper"
    return len(sizes) * line[0] + line[1] * sum(sizes), "two_sizes"


def fit_cost(wall, loop, windows, epochs):
    """One fit of a job from one fit of a quick job: (seconds, how it was scaled).

    wall is the time of the process and loop the time that its loop reports. The loop is scaled
    by the windows and the epochs of the job over those of the quick job, and what the process
    costs beside its loop, its start and its samples, is added once. Without the time of a loop
    all of it is scaled, which is an upper estimate.
    """
    if loop is None or not 0 < loop <= wall:
        return wall * windows * epochs, "proportional_upper"
    return (wall - loop) + loop * windows * epochs, "loop"


def run_cost(setup, grader):
    """What the job will cost on this host, from what the quick job measured. Written for the approval, not graded."""
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator
    from ocudu_cuda_isac.episodes import presence_head

    name, plan, job = "cost", setup["plan"], setup["job"]
    full = tool.resolve(ROOT / setup["config"]["study"])[0]
    epochs = full["budget"]["cusense_like"]["optimizer"]["epochs"] / plan["budget"]["cusense_like"]["optimizer"]["epochs"]
    seeds = len(full["seeds"]) / len(plan["seeds"])
    cells = {}
    for cell, item in plan["cells"].items():
        replay = tool.read_json(job / cell / tool.RECORDS["replay"])
        fits = tool.read_json(job / cell / tool.RECORDS["fit"])
        matrix = tool.read_json(job / cell / tool.RECORDS["score"])
        table, _ = evaluator.table_of(ROOT / item["set_dir"], setup["protocol"], None)
        per_entry = 2 * item["periods"] * len(item["slots"])
        sizes = [len(rows) * per_entry for role in tool.ROLES
                 for rows in presence_head.chunks(table, role, full["entries_per_run"])]
        entries = {role: sum(row["group"] == role for row in table["episodes"]) for role in tool.ROLES}
        probed = sum(capture["opportunities"] for capture in replay["captures"])
        scale = sum(sizes) / probed
        seconds, methods = {}, {}
        for part in ("replay", "windows"):
            seconds[part], methods[part] = runs_cost(
                [(capture["opportunities"], capture["seconds"][part]) for capture in replay["captures"]], sizes)
        windows = {role: 2 * entries[role] * item["periods"] / replay["windows"][role]["complete"] for role in tool.ROLES}
        fitted, how = 0.0, set()
        for fit in fits["fits"]:
            loop = None
            path = job / cell / fit["directory"] / "fit.json"
            if fit["chain"] == "cusense_like" and path.is_file():
                loop = (tool.read_json(path).get("history") or {}).get("seconds")
            cost, method = fit_cost(fit["seconds"], loop, windows["training"], epochs if fit["chain"] == "cusense_like" else 1.0)
            fitted += cost * (seeds if fit["chain"] == "cusense_like" else 1.0)
            how.add(method)
        seconds["fits"], methods["fits"] = fitted, "+".join(sorted(how))
        seconds["score"], methods["score"] = matrix["seconds"]["score"] * windows["validation"] * seeds, "proportional_upper"
        size = sum(path.stat().st_size for path in (job / cell).rglob("*") if path.is_file())
        cells[cell] = {"opportunities": {"probe": probed, "job": sum(sizes)},
                       "runs": {"probe": len(replay["captures"]), "job": len(sizes)},
                       "seconds": seconds, "scaled_by": methods, "hours": sum(seconds.values()) / 3600.0,
                       "bytes": int(size * scale), "probe_bytes": size}
    # Beside the estimate, what an accepted run of the same tool took on this host, where it holds one.
    measured, kept = None, tool.default_job(full)
    if tool.complete(full, kept):
        took = {}
        for cell in full["cells"]:
            replay, fits = (tool.read_json(kept / cell / tool.RECORDS[stage]) for stage in ("replay", "fit"))
            took[cell] = (replay["seconds"]["stage"] + sum(fit["seconds"] for fit in fits["fits"])
                          + tool.read_json(kept / cell / tool.RECORDS["score"])["seconds"]["score"]) / 3600.0
        measured = {"job": tool.shown(kept), "plan_sha256": full["sha256"], "host": tool.read_json(kept / "job.json").get("host"),
                    "hours": sum(took.values()), "cells": took,
                    "what": "the replay, the fits and the scoring of the kept job, one process, as its records state "
                            "them; the export of an engine is not in it"}
    record = {"schema": COST_SCHEMA, "index": INDEX, "plan_sha256": plan["sha256"], "host": platform.node(),
              "job": {"mode": full["mode"], "plan_sha256": full["sha256"], "binding_sha256": tool.binding_of(full)},
              "rule": "what grows is scaled, and what a process or a run costs once is added once (rule 16 of the testing "
                      "page). two_sizes: the runs of the quick job differ in size, so a run of the receiver costs a start "
                      "and a time per opportunity, by least squares. loop: a fit costs the time that its loop reports, "
                      "scaled by the windows and the epochs of the job, and the rest of its process once. "
                      "proportional_upper: no such separation was measured, the whole is scaled, and the figure is an "
                      "upper estimate. The export of one engine per cell is paid once and is not in the hours",
              "cells": cells, "hours": sum(item["hours"] for item in cells.values()),
              "bytes": sum(item["bytes"] for item in cells.values()), "measured": measured}
    write_json(setup["out"] / "cost.json", record)
    return grader.check(name, "written", record["hours"] > 0,
                        "the job, python scripts/stage_matrix.py run, from this quick job on one process: "
                        + "; ".join(f"{cell} about {item['hours']:.1f} h for {item['opportunities']['job']} opportunities "
                                    f"in {item['runs']['job']} runs ("
                                    + ", ".join(f"{part} {item['seconds'][part] / 3600:.2f} h by {item['scaled_by'][part]}"
                                                for part in ("replay", "windows", "fits", "score"))
                                    + f") and {item['bytes'] / 1e9:.1f} GB" for cell, item in cells.items())
                        + f": about {record['hours']:.1f} h and {record['bytes'] / 1e9:.1f} GB in all (cost.json)"
                        + (f". Beside it, measured: the kept job of this plan took {measured['hours']:.1f} h on "
                           f"{measured['host']}" if measured else ". No accepted run of this plan is on this host to set "
                                                                  "beside it")
                        + ". Written for the approval of rule 8 and not graded: python scripts/stage_matrix.py approve "
                          "--cost FILE --by NAME")


def plan_only(config, args):
    probe = config["mode"] == "probe"
    plan, _, _ = tool.resolve(ROOT / config["study"], probe=probe)
    job = Path(args.job) if args.job else tool.default_job(plan)
    absent = tool.describe(plan, job if config["mode"] == "matrix" else Path("<the run directory>/job"))
    planned, realized = planned_cells(config["records"]), matrix_cells()
    print(f"  cell list: {len(planned)} planned cells name {INDEX}, {len(realized)} are realized by the matrix")
    if config["mode"] == "matrix":
        print("  job: " + ("complete" if tool.complete(plan, job) else "not complete on this host"))
    if set(planned) != set(realized):
        raise ConfigError("the cell list and the matrix do not name the same cells")
    # The half step reads the job above: its plan resolves from the study and the plan of that job.
    half, _, _, source, present = controls.resolve(ROOT / config["controls"]["study"], None if probe else args.job, probe)
    mine, rows = half_cells(config["records"]), sc.realized_cells()
    print(f"  {HALF}: plan {half['sha256'][:16]} reads the job of {INDEX} of the plan {half['source']['plan_sha256'][:16]}"
          + ("" if present or probe else ", which is not on this host")
          + f"; {len(mine)} planned cells name {HALF}, {len(rows)} are realized by its rows")
    if config["mode"] == "matrix":
        kept = Path(args.controls_job) if args.controls_job else controls.default_job(half)
        print(f"  job of {HALF}: " + ("complete" if controls.complete(half, kept) else "not complete on this host")
              + f" ({tool.shown(kept)})")
    if set(mine) != set(rows):
        raise ConfigError(f"the cell list and the rows of {HALF} do not name the same cells")
    print(f"domain_matrix: the plan resolves in the mode {config['mode']}; {absent} set(s) are not traced on this host; "
          "nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--job", type=Path, help="mode matrix: the directory of the job (default: that of its plan)")
    parser.add_argument("--controls-job", type=Path,
                        help=f"mode matrix: the directory of the job of {HALF} (default: that of its plan)")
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
    setup = {"config": config, "out": out, "job_arg": args.job, "controls_arg": args.controls_job,
             "host_held": not args.host_free, "references": dict(item.split("=", 1) for item in args.reference_entry)}
    runners = {"study": run_study, "job": run_job, "records": run_records, "refusals": run_refusals,
               "controls_job": run_controls_job, "controls_records": run_controls_records,
               "controls_refusals": run_controls_refusals, "cost": run_cost}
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
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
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
        "acceptance": "build accepted: the matrix, the registry and the parity record of both cells are written, and "
                      f"with them the rows of {HALF} with their pairs and their floors; nothing is graded on a detection "
                      "count" if mode == "matrix" else
                      "no acceptance: the quick jobs close the step's check, and the jobs themselves run outside the gate",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "job": tool.shown(setup["job"]) if setup.get("job") else None,
        "plan_sha256": setup["plan"]["sha256"] if setup.get("plan") else None,
        "half_step": {"index": HALF, "job": tool.shown(setup["controls_job"]) if setup.get("controls_job") else None,
                      "plan_sha256": setup["controls_plan"]["sha256"] if setup.get("controls_plan") else None,
                      "checks": sum(item["case"] in HALF_CASES for item in grader.results),
                      "checks_failed": sum(item["case"] in HALF_CASES and not item["passed"] for item in grader.results)},
        "results": grader.results}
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
        "launched": "the quick job: the patched receiver, the fits, the engine and the native core; the quick job of "
                    f"{HALF} launches nothing" if mode == "probe"
                    else "nothing: the records of the two jobs were read and verified",
        "files": {path.name: tool.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"domain_matrix: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
