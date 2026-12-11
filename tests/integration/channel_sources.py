#!/usr/bin/env python3
"""Implementation index I-07 integration driver: SRS as a sensing source, staged (selector channel_sources).

A lean pass of Sprint 6.9 for the source srs at both cells. The job of the step is run by
scripts/source_stage.py, outside the gate, and this driver has two modes:

  probe     (make check-i07) the smallest instance of the job, inside the run directory: a few
            training and validation entries of each SRS set in runs of two sizes, through
            srs_stage of the rebuilt adapter on both backends. Its records are checked as those
            of the job are, and the cost of the job is written from what it measured
  sources   (make accept-i07) reads the directory that the job left: every hash again, the
            offline control of one run of each group again, the rows and the matrix against
            their checker, and the row of each cell copied into the run

Cases: study (the declared study, the figures of the card, the entries beside the default, the
sets and rule 1), job (the quick job, or the state of the job), records (each cell), refusals
(the seeded faults of the card, on the records of this run) and, in the mode probe, cost.

Nothing is graded: a source reports no detection and no latency. What is a condition is what the
code must do: a mask that three implementations agree on, a transmit grid that is the sequence
of the pin's generator, the unity channel, every occasion estimated on the device with none
dropped, O1 and O2 formed again offline bit for bit, and the wideband coefficient of the host
estimator against the least squares it is a mean of. How far the device path lies from the host
path is stated in NOTE lines and is no condition.

    python tests/integration/channel_sources.py --config configs/integration/channel_sources_check.json --plan
    python tests/integration/channel_sources.py --config configs/integration/channel_sources.json \\
        --output-dir results/runs/RUN/channel_sources [--job results/runs/i07-sources-HASH]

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

from ocudu_cuda_isac.evaluation import channel_sources as cs  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.sensing.sources import srs  # noqa: E402
import source_stage as tool  # noqa: E402

CONFIG_SCHEMA = "integration-config/channel_sources/v1"
GRADE_SCHEMA = "integration-grade/v1"
INDEX, SELECTOR = cs.INDEX, cs.SELECTOR
MODES = ("probe", "sources")
CASES = {"probe": ("study", "job", "records", "refusals", "cost"), "sources": ("study", "job", "records", "refusals")}
NEEDS = {"job": ("study",), "records": ("study", "job"), "refusals": ("study", "job"), "cost": ("study", "job")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "study", "records", "expect"}
EXPECT_FIELDS = {"cells", "card", "executing_backend", "sets_of_protocol", "window_negatives", "interval_negatives",
                 "conditions"}
CARD_FIELDS = ("sounding_blocks", "grid_blocks", "pilots", "zadoff_chu_length", "occupied_mhz", "delay_bin_ns")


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
    if not isinstance(expect, dict) or set(expect) != EXPECT_FIELDS or list(expect["cells"]) != list(cs.CELL_SHORT) \
            or set(expect["card"]) != set(cs.CELL_SHORT) | {"both"} \
            or any(set(expect["card"][cell]) != set(CARD_FIELDS) for cell in cs.CELL_SHORT):
        raise ConfigError("expect names both cells, the figures of the card for each and for both, the executing "
                          "backend and the validation negatives of a window and of an interval")
    return config


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        detail = tool.printable(detail, 1200)
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {tool.printable(detail, 1200)}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def refused(action):
    """The message of the refusal that an action raises, or None where it raises none."""
    try:
        action()
    except (cs.SourceMatrixError, srs.SourceError, ws.WorkshopError, tool.JobError, ValueError) as error:
        return str(error)
    return None


def planned_cells(records):
    """The planned cells of the cell list that name this step: {id: cell}."""
    found = {}
    for text in (ROOT / records / ws.CELLS_FILE).read_text(encoding="ascii").splitlines():
        if text.strip():
            cell = json.loads(text)
            if INDEX in cell.get("built_in", []):
                found[cell["id"]] = cell
    return found


# ---------------------------------------------------------------- study
def card_of(item):
    """The figures of the card that follow from the profile of one cell, as the card states them."""
    band = item["band"]
    return {"sounding_blocks": band["sounding_blocks"], "grid_blocks": band["grid_blocks"],
            "pilots": band["pilots_per_occasion"], "zadoff_chu_length": band["zadoff_chu_length"],
            "occupied_mhz": round(band["occupied_hz"] / 1e6, 2), "delay_bin_ns": round(band["delay_bin_ns"], 1)}


def both_of(item):
    band, cadence = item["band"], item["cadence"]
    return {"unambiguous_delay_us": round(band["unambiguous_delay_us"], 2),
            "occasions_per_second": round(cadence["occasions_per_second"], 6),
            "unambiguous_path_rate_m_s": round(cadence["unambiguous_path_rate_m_s"], 2),
            "interval_occasions": cadence["interval"]["occasions"],
            "interval_span_ms": round(1e3 * cadence["interval"]["span_s"], 6),
            "interval_doppler_bin_hz": round(cadence["interval"]["doppler_bin_hz"], 6),
            "doppler_of_1_m_s_hz": round(cadence["doppler_of_a_path_that_shortens_by_1_m_s_hz"], 2)}


def run_study(setup, grader):
    name, config = "study", setup["config"]
    plan, study, protocol = tool.resolve(ROOT / config["study"], probe=config["mode"] == "probe")
    setup.update(plan=plan, study=study, protocol=protocol)
    expect = config["expect"]
    grader.check(name, "declared", True,
                 f"the study {config['study']} {plan['study']['sha256'][:16]} declares the source {study['source']} at both "
                 f"cells on their SRS sets, the backends {', '.join(plan['backends'])} with {plan['executing_backend']} as "
                 f"the executing processor, a window of {study['window']['occasions']} and an interval of "
                 f"{study['interval']['occasions']} occasions, and {len(study['readings'])} readings of the card for the "
                 f"owner to confirm; plan {plan['sha256'][:16]}")
    got = {cell: card_of(item) for cell, item in plan["cells"].items()}
    wrong = [f"{cell} {key}: {got[cell][key]} and the card states {expect['card'][cell][key]}"
             for cell in cs.CELL_SHORT for key in CARD_FIELDS if got[cell][key] != expect["card"][cell][key]]
    both = {cell: both_of(item) for cell, item in plan["cells"].items()}
    wrong += [f"{cell} {key}: {both[cell][key]} and the card states {value}" for cell in cs.CELL_SHORT
              for key, value in expect["card"]["both"].items() if both[cell][key] != value]
    grader.check(name, "card", not wrong,
                 "; ".join(f"{cell}: the sounding band is {got[cell]['sounding_blocks']} of the {got[cell]['grid_blocks']} "
                           f"blocks, {got[cell]['pilots']} pilots on the comb, a Zadoff-Chu length of "
                           f"{got[cell]['zadoff_chu_length']}, {got[cell]['occupied_mhz']} MHz and a nominal delay bin of "
                           f"{got[cell]['delay_bin_ns']} ns" for cell in cs.CELL_SHORT)
                 + f"; at both the unambiguous delay is {both['demo_20mhz']['unambiguous_delay_us']} us, one occasion per "
                   f"period is {both['demo_20mhz']['occasions_per_second']:g} per second, the rate of change of a path "
                   f"length is unambiguous within {both['demo_20mhz']['unambiguous_path_rate_m_s']} m/s either way, an "
                   f"interval of {both['demo_20mhz']['interval_occasions']} occasions spans "
                   f"{both['demo_20mhz']['interval_span_ms']:g} ms with a Doppler bin of "
                   f"{both['demo_20mhz']['interval_doppler_bin_hz']:g} Hz, and a path that shortens by 1 m/s has a "
                   f"Doppler of +{both['demo_20mhz']['doppler_of_1_m_s_hz']} Hz: computed from the two profiles"
                 if not wrong else wrong[0] + (f" (and {len(wrong) - 1} more)" if len(wrong) > 1 else ""))
    entries = {cell: item["entries"] for cell, item in plan["cells"].items()}
    odd = [f"{cell} {entry['name']}" for cell, listed in entries.items() for entry in listed
           if not entry["accepted"] or entry["baseline_input"] or not entry["baseline_refusal"]]
    first = entries["ota_100mhz"]
    grader.check(name, "entries", not odd and bool(first),
                 f"the default entry of each cell is the input of the baseline, and {len(first)} entries are registered "
                 "beside it at each cell, each accepted as an entry and refused as the input of the baseline with its "
                 "reason: " + "; ".join(f"{entry['name']}, {entry['baseline_refusal']}"
                                        + ("" if entry["executed_by_the_pin"] else " (and not executed by the pin)")
                                        for entry in first) if not odd and first else
                 f"an entry beside the default is not accepted, or is an input of the baseline: {odd}")
    cells = planned_cells(config["records"])
    mine = {key: cell for key, cell in cells.items() if cell["run"]["axes"].get("source") == cs.SOURCE}
    sets = {cell["cell_profile"]: cell["set"] for cell in mine.values()}
    grader.check(name, "cell list", len(mine) == len(cs.CELL_SHORT)
                 and sets == {cell: item["set"] for cell, item in plan["cells"].items()},
                 f"the planned cells {', '.join(sorted(mine))} name {INDEX} with the source {cs.SOURCE} on the sets of the "
                 "study; they are replayed here on training and validation entries, and the chain of their family is "
                 "fitted by I-08" if len(mine) == len(cs.CELL_SHORT) else
                 f"the cell list names {INDEX} for the source {cs.SOURCE} in {sorted(mine)}, not once for each cell")
    absent = [item["set"] for item in plan["cells"].values() if item["set_manifest_sha256"] is None]
    if expect["sets_of_protocol"]:
        other = [f"{item['set']} {str(item['set_manifest_sha256'])[:16]}, and the protocol holds "
                 f"{protocol['sets'][item['set']]['sha256'][:16]}" for item in plan["cells"].values()
                 if item["set_manifest_sha256"] != protocol["sets"][item["set"]]["sha256"]]
    else:
        other = []
    grader.check(name, "sets", not absent and not other,
                 "; ".join(f"{item['set']} {item['set_manifest_sha256'][:16]}" for item in plan["cells"].values())
                 + (": the sets that I-03 accepted, by the hashes that the draft of protocol W holds of them"
                    if expect["sets_of_protocol"] else ": the sets of this run")
                 if not absent and not other else
                 (f"not traced on this host: {', '.join(absent)}" if absent else f"another set than the protocol names: {other[0]}"))
    reason = refused(lambda: ws.check_read("held_out", protocol))
    reserve = refused(lambda: ws.check_read("reserve", protocol))
    grader.check(name, "rule 1", protocol["status"] != "draft" or (reason is not None and reserve is not None),
                 f"the protocol is a {protocol['status']}: the step reads training and validation entries, held_out is "
                 f"refused ({reason}) and reserve is refused" if reason and reserve else
                 "the protocol is frozen: this build still reads training and validation entries only")
    return not grader.failed(name)


# ---------------------------------------------------------------- job
def run_job(setup, grader):
    name, config, plan = "job", setup["config"], setup["plan"]
    if config["mode"] == "probe":
        job = setup["out"] / "job"
        lines = []
        status = tool.run(plan, setup["study"], setup["protocol"], job, host_held=setup["host_held"], say=lines.append)
        (setup["out"] / "job.log").write_text("\n".join(lines) + "\n", encoding="ascii", errors="backslashreplace")
        setup["job"] = job
        return grader.check(name, "quick job", status == 0 and tool.complete(plan, job),
                            f"the quick job ran its three stages at both cells on "
                            f"{plan['take']['training']} training and {plan['take']['validation']} validation entries "
                            f"of each set, in runs of {plan['entries_per_run']} entries, and wrote its matrix (job.log)"
                            if status == 0 else "the quick job did not finish (job.log)")
    job = Path(setup["job_arg"]) if setup["job_arg"] else tool.default_job(plan)
    setup["job"] = job
    if not tool.complete(plan, job):
        found = tool.state(plan, job)
        open_ = [f"{cell} {stage}" for cell, stages in found.items() for stage, record in stages.items() if not record]
        return grader.check(name, "job", False,
                            f"the job of the plan {plan['sha256'][:16]} is not complete in {tool.shown(job)}"
                            + (f": open are {', '.join(open_)}" if job.is_dir() else ": the directory does not exist")
                            + ". Run it, outside the gate, with the cost that the quick check wrote: python "
                              "scripts/source_stage.py run --cost results/runs/<i07-check run>/channel_sources/cost.json")
    known = tool.read_json(job / "job.json")
    same = known["plan"]["sha256"] == plan["sha256"]
    return grader.check(name, "job", same,
                        f"{tool.shown(job)} holds the complete job of the plan {plan['sha256'][:16]}, created "
                        f"{known['created_utc']} on {known['host']} at commit {str(known.get('commit'))[:12]}: three "
                        "stages for each cell and the matrix" if same else
                        f"{tool.shown(job)} holds the job of another plan than the tree resolves")


# ---------------------------------------------------------------- records
def run_records(setup, grader):
    from ocudu_cuda_isac.episodes import channel_sources as evaluator
    from ocudu_cuda_isac.episodes import grid_apply as replay_plans

    name, config, plan, job, out = "records", setup["config"], setup["plan"], setup["job"], setup["out"]
    expect, study, whole_job = config["expect"], setup["study"], config["mode"] == "sources"
    matrix = tool.read_json(job / tool.MATRIX_FILE)
    reason = refused(lambda: cs.check_matrix(matrix))
    grader.check(name, "matrix", reason is None and [row["cell"] for row in matrix["rows"]] == list(cs.CELL_SHORT)
                 and matrix["job"]["plan_sha256"] == plan["sha256"],
                 f"{tool.MATRIX_FILE} holds the row {cs.SOURCE} of both cells for the plan {plan['sha256'][:16]}, and each "
                 "passes its checker" if reason is None else f"the matrix is refused: {reason}")
    setup["rows"], setup["fixtures"], setup["parts"] = {}, {}, {}
    for cell in cs.CELL_SHORT:
        directory = job / cell
        stage = tool.read_json(directory / tool.RECORDS["fixture"])
        fixture, record = stage["fixture"], tool.read_json(directory / tool.RECORDS["replay"])
        row = tool.read_json(directory / tool.RECORDS["row"])
        setup["rows"][cell], setup["fixtures"][cell] = row, directory / "fixture"
        grader.check(name, f"{cell} row", row in matrix["rows"] and refused(lambda: cs.check_row(row)) is None,
                     f"the row of {cell} is the one in the matrix and passes its checker")
        # The fixture: every file by its hash again, and what the record states of it.
        bound = [(fixture["x"]["path"], fixture["x"]["sha256"]), (fixture["active"]["path"], fixture["active"]["sha256"]),
                 (fixture["source_record"]["path"], fixture["source_record"]["sha256"]),
                 (fixture["x"]["native"]["path"], fixture["x"]["native"]["sha256"]),
                 (directory / "fixture" / evaluator.NATIVE_REPORT, fixture["report_sha256"])]
        changed = [str(path) for path, wanted in bound if replay_plans.sha256_file(path) != wanted]
        agree = row["mask"]["agree"]
        sequence = fixture["sequence"]
        grader.check(name, f"{cell} fixture", not changed and len(set(agree.values())) == 1
                     and agree["cell_profile"] == plan["cells"][cell]["mask_sha256"]
                     and sequence["largest_difference_to_the_source_module"] <= study["tolerance"]["sequence"],
                     f"the transmit grid of an occasion is bound by hash, {fixture['x']['sha256'][:16]}, with "
                     f"{len(bound)} files read again; the mask that the mapping of the pin wrote, "
                     f"{row['mask']['elements']} elements {agree['pin'][:16]}, is that of the source module and that of "
                     "the cell profile; the sequence of the pin's generator equals that of the source module within "
                     f"{sequence['largest_difference_to_the_source_module']:.2g}, pilot for pilot (tolerance "
                     f"{sequence['tolerance']:g})" if not changed else f"changed since the job: {changed[0]}")
        unity = row["controls"]["unity"]
        failed = [backend for backend in plan["backends"] if not (unity.get(backend) or {}).get("passed")]
        grader.check(name, f"{cell} unity", not failed,
                     "on the unity channel the estimator of the pin reports a time alignment of zero within its "
                     "resolution and equal coefficients on the four ports: " + "; ".join(
                         f"{backend} {1e9 * unity[backend]['time_alignment_s']:.3g} ns of "
                         f"{1e9 * unity[backend]['resolution_s']:.3g} ns, coefficients within "
                         f"{unity[backend]['largest_coefficient_difference']:.2g}" for backend in plan["backends"])
                     if not failed else f"the unity channel did not pass on {failed[0]}")
        # The runs: every file of every run by its hash again, and the offline control of one run of each group.
        problems, again, files = [], [], 0
        sample = {}
        for part in record["parts"]:
            where = directory / "replay" / part["name"]
            try:
                opened = evaluator.Part(where, verify=True)
            except evaluator.SourceStageError as error:
                problems.append(str(error))
                continue
            files += len(evaluator.OUTPUTS)
            if opened.report["files"][evaluator.O1_FILE]["sha256"] != part["files"][evaluator.O1_FILE]["sha256"]:
                problems.append(f"{part['name']}: the record of the job names another archive than the run holds")
            sample.setdefault(part["role"], (where, part, opened.o1_shape))
            opened.close()
        setup["parts"][cell] = {role: where for role, (where, _, _) in sample.items()}
        reference = tool.reference_of(fixture)
        for role, (where, part, _) in sample.items():
            opened = evaluator.Part(where, verify=False)
            counted = evaluator.control(opened, fixture["information"], reference)
            opened.close()
            if counted != part["control"]:
                again.append(f"{part['name']}: the control formed again gives {counted['o1']['differ']} and "
                             f"{counted['o2']['differ']} differing elements, and the job wrote "
                             f"{part['control']['o1']['differ']} and {part['control']['o2']['differ']}")
        grader.check(name, f"{cell} archives", not problems and not again and files > 0,
                     f"{len(record['parts'])} runs of srs_stage: {files} files read again against the hashes that the "
                     f"reports of the tool bind, {sum(record['bytes'].values()) / 1e6:.1f} MB; the offline control of one "
                     f"run of each group formed again by this tree gives the counts that the job wrote"
                     if not problems and not again else (problems + again)[0])
        control = row["controls"]
        exact = control["o1_offline"]["differ"] == 0 and control["o2_offline"]["differ"] == 0 \
            and control["o2_offline"]["validity_differs"] == 0 and control["o1_offline"]["elements"] > 0
        grader.check(name, f"{cell} control", exact,
                     f"formed again offline from the stored H, X and W by the arithmetic of the accepted channel "
                     f"application and least squares, on {control['occasions']} of {control['occasions']} occasions: the "
                     f"stored grid of the SRS symbol differs on {control['o1_offline']['differ']} of "
                     f"{control['o1_offline']['elements']} elements, and the least squares on the comb on "
                     f"{control['o2_offline']['differ']} of {control['o2_offline']['elements']}, with "
                     f"{control['o2_offline']['valid']} valid and {control['o2_offline']['validity_differs']} validity "
                     "bits apart")
        processor, occasions = row["processor"], row["eligible"]["occasions"]
        short = cs.whole(row)
        on_device = processor["backend"] == expect["executing_backend"] \
            and (expect["executing_backend"] != "cuda" or record["acceleration_available"])
        grader.check(name, f"{cell} processor", on_device and short is None,
                     f"the executing processor is {processor['name']} on the backend {processor['backend']}, the "
                     f"estimator that the factory of the pin creates with the acceleration mode "
                     f"{processor['acceleration_mode']}: {processor['estimated']} of {processor['occasions']} occasions "
                     f"estimated and {processor['dropped']} dropped; " + "; ".join(
                         f"{role}: {occasions[role]['replayed']} of {occasions[role]['of']} occasions replayed"
                         for role in ws.OPEN_GROUPS) + "".join(
                         f"; beside it {other}: {found['estimated']} estimated and {found['dropped']} dropped"
                         for other, found in processor["beside"].items())
                     if on_device and short is None else
                     (short or f"the row names the backend {processor['backend']}, and the step stages the source on "
                               f"{expect['executing_backend']}; the tool reports the CUDA estimator as "
                               + ("available" if record["acceleration_available"] else "not available")))
        executed = control["executed"]["backends"]
        host = executed.get("host")
        if host is not None:
            wide = host["wideband"]
            grader.check(name, f"{cell} wideband", wide["compared"] > 0 and wide["beyond_tolerance"] == 0
                         and host["produced"] == host["occasions"],
                         f"the wideband coefficients of the host estimator, times the noise deviation that its RSRP and "
                         f"its noise variance give back, against the mean of the least squares on the comb after the "
                         f"phase of its own time alignment: {wide['beyond_tolerance']} of {wide['compared']} occasions "
                         f"beyond the tolerance {control['executed']['wideband_tolerance']:g}, largest relative "
                         f"difference {wide['relative_difference']['max']:.3g}. The executed stage is four numbers of the "
                         "comb and holds no estimate per subcarrier")
        device = executed.get("cuda")
        if device is not None:
            wide = device["wideband"]
            grader.note(name, f"{cell} the same relation on the device path, not a condition: {wide['beyond_tolerance']} of "
                              f"{wide['compared']} occasions beyond the tolerance, largest relative difference "
                              f"{wide['relative_difference']['max']:.3g}; time alignment "
                              f"{device['time_alignment_ns']['p50']:.4g} ns in the median with a resolution of "
                              f"{device['time_alignment_resolution_ns'][0]:.4g} ns")
        between = control["executed"]["between_backends"]
        if between is not None:
            grader.note(name, f"{cell} the device path beside the host path on {between['occasions']} occasions, by the "
                              "quantities of the pin's own comparison; recorded, and no condition: "
                              f"{between['within_the_tolerances_of_the_pin']} within all five of its tolerances; the "
                              f"coefficients differ by {between['coefficients_relative']['p50']:.3g} in the median and "
                              f"{between['coefficients_relative']['max']:.3g} at most (relative), the time alignment by "
                              f"{1e9 * between['time_alignment_s']['p50']:.3g} ns and {1e9 * between['time_alignment_s']['max']:.3g} "
                              f"ns, the RSRP by {between['rsrp_db']['max']:.3g} dB at most and the noise variance by "
                              f"{between['noise_variance_relative']['max']:.3g} at most (relative)")
        fidelity = control["o2_against_the_stored_channel"]
        grader.note(name, f"{cell} the least squares on the comb against the stored channel, error over channel power, "
                          "described and not graded: " + ", ".join(
                              f"{value['error_db']:.2f} dB at {float(level):g} dB ({value['occasions']} occasions)"
                              for level, value in fidelity.items() if value["error_db"] is not None))
        calls = control["staged_call_us"]
        grader.note(name, f"{cell} the staged call of the estimator, one process and no second client, recorded and no "
                          "latency of a deployment: " + "; ".join(
                              f"{backend} {found['p50_of_runs']:.1f} us in the median of a run and {found['max']:.1f} us "
                              f"at most over {found['count']} calls" for backend, found in calls.items()
                              if found["count"]))
        units = row["eligible"]["units"]
        counts = {unit: units[unit]["validation_negatives"] for unit in units}
        if whole_job:
            wanted = {"window": expect["window_negatives"], "interval": expect["interval_negatives"]}
            entries = row["inputs"]["entries"]
            nine = all(len(listed) == expect["conditions"] for listed in row["inputs"]["conditions"].values())
            grader.check(name, f"{cell} eligible", counts == wanted and nine,
                         f"{entries['training']} training and {entries['validation']} validation entries, each group "
                         f"with its {expect['conditions']} conditions; windows of {study['window']['occasions']} occasions: "
                         f"{cs.finest_target(row, 'window')}; intervals of {study['interval']['occasions']} occasions: "
                         f"{cs.finest_target(row, 'interval')}" if counts == wanted and nine else
                         f"the eligible validation negatives are {counts} and the approved budget of I-03 counts {wanted}, "
                         f"or a group does not hold its {expect['conditions']} conditions")
        else:
            grader.note(name, f"{cell} eligible counts of the quick job, no expectation: windows, "
                              f"{cs.finest_target(row, 'window')}; intervals, {cs.finest_target(row, 'interval')}")
        shutil.copyfile(directory / tool.RECORDS["row"], out / f"source_row_{cs.CELL_SHORT[cell]}.json")
    shutil.copyfile(job / tool.MATRIX_FILE, out / tool.MATRIX_FILE)
    return not grader.failed(name)


# ---------------------------------------------------------------- refusals
def run_refusals(setup, grader):
    """The seeded faults of the card: each is refused alone, on a copy of a record of this run."""
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import channel_sources as evaluator

    name, out, study = "refusals", setup["out"], setup["study"]
    row = setup["rows"]["ota_100mhz"]

    def seeded(change):
        changed = copy.deepcopy(row)
        change(changed)
        return refused(lambda: cs.check_row(changed))

    def mask(changed):
        changed["mask"]["agree"]["cell_profile"] = "0" * 64

    def backend(changed):
        changed["processor"]["backend"] = None

    def profile_stage(changed):
        changed["evidence"]["o3_executed"]["per_subcarrier"] = True

    def point(changed):
        changed["eligible"]["units"]["interval"]["operating_point"]["meets"] = True

    def closed(changed):
        changed["eligible"]["occasions"]["held_out"] = {"replayed": 1, "of": 1}

    def latency(changed):
        changed["latency"] = {"p50_us": 100.0}

    def dropped(changed):
        changed["processor"]["dropped"] += 1

    faults = (("a mask that the cell profile does not hold", mask), ("a row that names no executing backend", backend),
              ("an executed stage that claims an estimate per subcarrier", profile_stage),
              ("an operating point that its validation negatives do not resolve", point),
              ("occasions of a group that the protocol does not open", closed), ("a latency of a source", latency),
              ("estimates that do not add up to the occasions", dropped))
    reasons = {label: seeded(change) for label, change in faults}
    missed = [label for label, reason in reasons.items() if reason is None]
    grader.check(name, "rows", not missed and refused(lambda: cs.check_row(row)) is None,
                 f"{len(faults)} of {len(faults)} seeded rows are refused, each alone, and the row itself is accepted: "
                 + "; ".join(faults_label for faults_label in reasons) if not missed else
                 f"accepted and should be refused: {missed[0]}")
    profile = cells.load("ota_100mhz")
    default = profile["sources"][cs.SOURCE]
    grid, period = profile["carrier"]["grid_size_rb"], len(profile["tdd"]["pattern"])
    said = []
    for item in study["entries"]:
        entry = cs.entry_of(default, item["changes"])
        accepted = refused(lambda: srs.check_entry(entry, grid, period)) is None
        reason = srs.baseline_refusal(entry) if refused(lambda: srs.baseline_input(entry)) is not None else None
        said.append((item["name"], accepted, reason))
    kept = refused(lambda: srs.baseline_input(default))
    bad = [label for label, accepted, reason in said if not accepted or reason is None]
    grader.check(name, "entries", not bad and kept is None and len(said) >= 3,
                 "a configuration with hopping, with a second occasion in a period or with a band that does not start at "
                 "the first block is accepted as an entry and refused as the input of the baseline, and the default "
                 "entry is not refused: " + "; ".join(f"{label}: {reason}" for label, _, reason in said)
                 if not bad and kept is None else f"not accepted as an entry, or not refused as the input: {bad or kept}")
    # A fixture with one changed bit, and one whose mask is not that of the profile: refused before anything is replayed.
    scratch = out / "refusals"
    scratch.mkdir()
    source = setup["fixtures"]["demo_20mhz"]
    small = cells.load("demo_20mhz")
    entry = small["sources"][cs.SOURCE]
    backends = setup["plan"]["backends"]

    def copied(label):
        where = scratch / label
        where.mkdir()
        for path in source.iterdir():
            if path.is_file() and path.name not in ("source.json", "tool.log"):
                shutil.copyfile(path, where / path.name)
        return where

    flipped = copied("changed-bit")
    data = bytearray((flipped / evaluator.X_FILE).read_bytes())
    data[len(data) // 2] ^= 1
    (flipped / evaluator.X_FILE).write_bytes(bytes(data))
    bit = refused(lambda: _bind(evaluator, flipped, small, entry, study, backends))
    moved = copy.deepcopy(entry)
    moved["segments"][0]["first_subcarrier"] = 1
    other = refused(lambda: _bind(evaluator, copied("moved-mask"), small, moved, study, backends))
    loose = refused(lambda: _bind(evaluator, copied("tight"), small, entry, dict(study, tolerance={"sequence": 1e-12}),
                                  backends))
    grader.check(name, "fixture", bit is not None and other is not None and loose is not None,
                 f"a transmit grid with one changed bit is refused ({bit}); a mask that differs from the segments of the "
                 f"cell profile is refused before anything is replayed ({other}); and a sequence is not accepted within a "
                 f"tolerance it does not meet ({loose})" if bit and other and loose else
                 "a seeded fixture was bound: a changed bit, a moved mask or a sequence beyond its tolerance")
    # A run with one changed byte of its archive.
    where = setup["parts"]["demo_20mhz"]["validation"]
    target = scratch / "changed-archive"
    shutil.copytree(where, target)
    archive = target / "out" / evaluator.O2_FILE
    data = bytearray(archive.read_bytes())
    data[len(data) // 3] ^= 1
    archive.write_bytes(bytes(data))
    byte = refused(lambda: _open(evaluator, target))
    shutil.rmtree(scratch)
    grader.check(name, "archive", byte is not None,
                 f"a run with one changed byte of its least squares is refused by its hash ({byte})" if byte else
                 "a run with a changed archive was opened")
    return not grader.failed(name)


def _bind(evaluator, directory, profile, entry, study, backends):
    try:
        return evaluator.bind_fixture(directory, profile, entry, study["tolerance"]["sequence"], backends)
    except evaluator.SourceStageError as error:
        raise ValueError(str(error)) from None


def _open(evaluator, directory):
    try:
        return evaluator.Part(directory, verify=True)
    except evaluator.SourceStageError as error:
        raise ValueError(str(error)) from None


# ---------------------------------------------------------------- cost
def run_cost(setup, grader):
    name, out = "cost", setup["out"]
    whole, study, protocol = tool.resolve(ROOT / setup["config"]["study"], probe=False)
    cost = tool.cost_of(setup["plan"], setup["job"], whole, protocol, study)
    write_json(out / "cost.json", cost)
    fits = {cell: item["measured"]["fit"] for cell, item in cost["cells"].items()}
    grader.check(name, "written", cost["hours"] > 0 and cost["bytes"] > 0,
                 f"cost.json: the job of the plan {whole['sha256'][:16]} is estimated at {60 * cost['hours']:.1f} min and "
                 f"{cost['bytes'] / 1e9:.2f} GB on {cost['host']}, as one process: " + "; ".join(
                     f"{cell}: {item['entries']} entries in {item['runs']} runs, {item['occasions']} occasions, "
                     f"{60 * item['hours']:.1f} min ({item['measured']['seconds_per_run']:.2f} s for a run and "
                     f"{1e3 * (item['measured']['seconds_per_occasion'] + item['measured']['offline_seconds_per_occasion']):.2f} "
                     f"ms for an occasion, from {fits[cell]})" for cell, item in cost["cells"].items())
                 + ". An estimate, measured by the quick job of this run, and no expectation of the gate")
    for cell, how in fits.items():
        if how.startswith("proportional_upper"):
            grader.note(name, f"{cell}: {how}: the whole time of a run was scaled by its occasions, which is an upper "
                              "estimate")
    grader.note(name, ("the cost lies above the bound of the study: review it and record the approval, python "
                       "scripts/source_stage.py approve --cost <this run>/channel_sources/cost.json --by NAME; then "
                       if cost["needs_approval"] else "the cost lies below the bound of the study and needs no recorded "
                       "approval; ")
                + "commit the step and run the job outside the gate: python scripts/source_stage.py run --cost "
                  "<this run>/channel_sources/cost.json; then make accept-i07")
    return not grader.failed(name)


def plan_only(config, args):
    probe = config["mode"] == "probe"
    plan, study, _ = tool.resolve(ROOT / config["study"], probe=probe)
    job = Path(args.job) if args.job else tool.default_job(plan)
    absent = tool.describe(plan, job if not probe else Path("<the run directory>/job"))
    mine = [key for key, cell in planned_cells(config["records"]).items() if cell["run"]["axes"].get("source") == cs.SOURCE]
    print(f"  cell list: {len(mine)} planned cells name {INDEX} with the source {cs.SOURCE}: {', '.join(sorted(mine))}")
    build = ROOT / study["replay"]["adapter_build"]
    print(f"  tool: {tool.shown(build / tool.TOOL)} " + ("exists" if (build / tool.TOOL).is_file() else
                                                         "is not built on this host: the gate rebuilds the adapter"))
    if not probe:
        print("  job: " + ("complete" if tool.complete(plan, job) else "not complete on this host"))
    if len(mine) != len(cs.CELL_SHORT):
        raise ConfigError(f"the cell list does not name {INDEX} once for each cell of the source {cs.SOURCE}")
    print(f"channel_sources: the plan resolves in the mode {config['mode']}; {absent} set(s) are not traced on this host; "
          "nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--job", type=Path, help="mode sources: the directory of the job (default: that of its plan)")
    parser.add_argument("--host-free", action="store_true",
                        help="mode probe outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan_only(config, args)
    except (ConfigError, tool.JobError, cs.SourceMatrixError, ws.WorkshopError, ValueError, OSError) as error:
        parser.exit(2, f"channel_sources: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "channel_sources: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"channel_sources: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, mode = Grader(), config["mode"]
    names = CASES[mode]
    setup = {"config": config, "out": out, "job_arg": args.job, "host_held": not args.host_free}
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
        "acceptance": f"build accepted: the row {cs.SOURCE} of the source matrix is written at both cells; nothing is "
                      "graded" if mode == "sources" else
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
        "launched": "the quick job: srs_stage of the rebuilt adapter, on the host and on the device" if mode == "probe"
                    else "nothing: the records of the job were read and verified",
        "files": {path.name: tool.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"channel_sources: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
