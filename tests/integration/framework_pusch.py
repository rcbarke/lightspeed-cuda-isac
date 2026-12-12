#!/usr/bin/env python3
"""Implementation index I-10 hardware gate (selector framework_pusch): the Framework's receiver on the same grids.

    python tests/integration/framework_pusch.py --config configs/integration/framework_pusch.json --plan
    python tests/integration/framework_pusch.py --config configs/integration/framework_pusch.json --output-dir DIR

The cases follow the card of the step, in its order:

  environment  the copy of the pinned tree against the pin, the recorded patch, the build, the host and its GPU,
               the names that the adapter takes of the runtime bindings, and the tests of the pin by the record
               of their run on this build (python scripts/framework_replay.py verify): the proof that a run of
               the product counts
  unity        the proof of a vector: the unity stimulus of every uplink slot index decodes through the NumPy
               reference receiver of the pin and through its own engine, and each engine agrees with the same
               function without lowering within the declared tolerance
  control      on the reference pair of I-02: the matched filter of the Framework equals O2 of DeepSig-OCUDU on
               the comb within the declared tolerance, after the declared amplitude factor
  comparison   the estimates of the two receivers on the reference pair, under each channel filter, and those of
               the Framework on the smoke set against the least squares of the same grids and the stored channel
  timed        the timed runner: the pipeline tests of the pin, the reference vector in both execution modes, and
               the decode of the grant of the study, which accepts nothing. It is launched by the mode timed
               alone (make framework-timed), for the cells of I-13: the gate of the step records it as not
               launched, and the untimed part is accepted without it
  records      framework_run.json and receiver_parity.json under their checkers, and the cells of family F9

Three modes. The mode gate is the acceptance: the untimed cases at their full size, each blocked where the case
before it did not pass. The mode check of the quick check runs the same cases on the first opportunities of
the pair and of the smoke set, and keeps going: a case is blocked there by the environment alone, or where an
earlier case left it no input, so that one run shows every fault that it can reach. The mode timed runs
environment, unity and the timed runner, and accepts nothing of the step. With --capture DIR the mode check
then runs, by hand and accepting nothing, one kept capture of the matrix of I-06 through the Framework with
the frozen chain of that job.

Nothing here is timed but the timed case, whose rows carry call_timed. A run supports no latency statement
about the replay. The gate holds the host by rule G5: outside a gate, pass --host-free.
"""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ocudu_cuda_isac.evaluation import framework_pusch as records  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

SELECTOR, INDEX, GRADE_SCHEMA = "framework_pusch", "I-10", "integration-grade/v1"
CASES = {"gate": ("environment", "unity", "control", "comparison", "timed", "records"),
         "check": ("environment", "unity", "control", "comparison", "timed", "records"),
         "timed": ("environment", "unity", "timed")}
# In a gate a case waits for the cases it builds on to pass. A quick check and the run of the timed runner keep
# going: there a case waits for the environment alone, and for what an earlier case leaves it in the setup.
NEEDS = {"unity": ("environment",), "control": ("unity",), "comparison": ("control",), "records": ("comparison",),
         "timed": ("environment",)}
INPUTS = {"comparison": ("pair_dir", "pair", "theirs"), "timed": ("build",), "records": ("unity", "control")}
CONFIG_FIELDS = ("study", "records", "mode", "own_tests", "limit", "smoke_limit", "timed")
FAMILY = "F9"


class ConfigError(ValueError):
    """The configuration of the driver is refused."""


def load_tool():
    spec = importlib.util.spec_from_file_location("framework_replay", ROOT / "scripts/framework_replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = load_tool()


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="ascii"))
    if "base" in config:
        base = json.loads((Path(path).parent / config.pop("base")).read_text(encoding="ascii"))
        config = dict(base, **config)
    if set(config) != set(CONFIG_FIELDS) or config["mode"] not in CASES:
        raise ConfigError(f"the configuration names exactly {', '.join(CONFIG_FIELDS)}, with the mode gate, check or timed")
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


def planned_cells(directory):
    cells = [json.loads(text) for text in (ROOT / directory / ws.CELLS_FILE).read_text(encoding="ascii").splitlines()
             if text.strip()]
    return {cell["id"]: cell for cell in cells
            if cell.get("family") == FAMILY and cell["run"]["axes"].get("host") == "aerial_framework"}


def facts_line(found):
    """An error record in a line: the share of the power of the second estimate, and the best factor."""
    if found["error"] is None:
        return "no element"
    def decibel(value):
        return "zero" if value is None else f"{value:.1f} dB"
    return (f"error {decibel(found['error_db'])} of the power of the second, best factor {found['factor_abs']:.5f} at "
            f"{found['factor_phase_rad']:+.4f} rad with a residual of {decibel(found['residual_db'])}, "
            f"{found['elements']} elements")


# ---------------------------------------------------------------- inputs of this host
def reference_capture(setup):
    """The kept replay of the reference pair through DeepSig-OCUDU: its plan and both archives."""
    from ocudu_cuda_isac.episodes import framework_pusch as importer

    item = setup["study"]["stimuli"]["reference_pair"]
    where = Path(setup["reference"]) if setup.get("reference") else tool.kept_run(item["run"], item["below"], "plan.json")
    if where is None or not (Path(where) / "plan.json").is_file():
        raise tool.JobError(f"no kept replay of the reference pair is on this host: results/runs/{item['run']}/"
                            f"{item['below']} with plan.json, consumer-o2 and consumer-o3. Name it with --reference")
    return importer.Capture(Path(where) / "plan.json", Path(where) / "consumer-o2", Path(where) / "consumer-o3"), Path(where)


def renumbered(found):
    """Records as an archive of their own: numbered from zero in one epoch, each otherwise as it is."""
    from ocudu_cuda_isac.sensing import obs
    return [obs.Record(dict(record.header, epoch=1, sequence=number), record.host, record.mask, record.payload)
            for number, record in enumerate(found)]


def write_counterpart(stimulus_dir, stimulus, capture):
    """The records of DeepSig-OCUDU for the opportunities of a stimulus, beside it: O2 as it is, O3 on the comb.

    A host that is handed the stimulus and no set reads the control from here. The directory is
    written once, on the host that holds the kept replay.
    """
    from ocudu_cuda_isac.episodes import framework_pusch as importer
    from ocudu_cuda_isac.episodes import stage_views as views

    where = Path(stimulus_dir) / "counterpart"
    if where.exists():
        return
    wanted = {int(item["opportunity_key"], 16) for item in stimulus.record["opportunities"]}
    o2 = [record for record in capture.archives["o2"].records if record.header["opportunity"] in wanted]
    by = {record.header["opportunity"]: record for record in o2}
    o3 = [views.view_record(by[record.header["opportunity"]], *views.o3_view(record, by[record.header["opportunity"]]),
                            views.steps_of(record))
          for record in capture.archives["o3"].records if record.header["opportunity"] in by]
    importer.write_archive(where / "consumer-o2", renumbered(o2), 1)
    importer.write_archive(where / "consumer-o3", renumbered(o3), 1)
    tool.write_json(where / "counterpart.json", {
        "schema": "framework-counterpart/v1", "host": "deepsig_ocudu", "stimulus_sha256": stimulus.record["sha256"],
        "records": {"o2": len(o2), "o3": len(o3)}, "from": tool.shown(capture.plan_path.parent),
        "o3": "the receiver's estimate at the pilot subcarriers of each DM-RS symbol, widened from FP16 once"})


def read_counterpart(stimulus_dir):
    from ocudu_cuda_isac.sensing import obs
    where = Path(stimulus_dir) / "counterpart"
    if not (where / "counterpart.json").is_file():
        return None
    return {name: obs.open_archive(where / f"consumer-{name}").records for name in ("o2", "o3")}


def ensure_stimulus(setup, name, capture=None, limit=None):
    """The stimulus of one comparison: opened and verified by hash where it exists, exported where it does not."""
    from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli
    from ocudu_cuda_isac.episodes import grid_apply

    study, item = setup["study"], setup["study"]["stimuli"][name]
    identifier = item["id"] + (f"-first{limit}" if limit else "")
    where = setup["stimuli"] / identifier
    if not where.is_dir():
        if capture is None:
            raise tool.JobError(f"the stimulus {identifier} is not on this host, and neither is the kept replay it is "
                                f"exported from. Copy {tool.shown(where)} from the host that exported it")
        if item["kind"] == "unity":
            stores = sorted({str(Path(grant["x"]["path"]).parent) for grant in capture.channel["grants"]})
            stimuli.export_unity(stores, where, identifier, study["cell"], item.get("noise"))
        elif item["kind"] == "capture":
            stimuli.export(capture.channel, where, identifier, study["cell"], limit)
        else:
            source = tool.kept_run(item["run"], item["below"], "manifest.json")
            if source is None:
                raise tool.JobError(f"the smoke set is not on this host: results/runs/{item['run']}/{item['below']}")
            manifest = tool.read_json(source / "manifest.json")
            rows = [row for group in sorted(manifest["episodes"]) for row in manifest["episodes"][group]] \
                if isinstance(manifest.get("episodes"), dict) else list(manifest["episodes"])
            entries = [str((source / row["directory"]).resolve()) for row in rows]
            bindings = {grant["grant_id"]: {"x_sha256": grant["x"]["sha256"], "store": str(Path(grant["x"]["path"]).parent)}
                        for grant in capture.channel["grants"]}
            plan = grid_apply.entry_plan(f"i10-{identifier}", entries, bindings=bindings)
            tool.write_json(setup["out"] / f"channel-plan-{name}.json", plan)
            stimuli.export(plan, where, identifier, study["cell"], limit)
            shutil.copyfile(setup["out"] / f"channel-plan-{name}.json", where / "channel-plan.json")
    stimulus = stimuli.open_stimulus(where)
    if item["kind"] == "capture" and capture is not None:
        write_counterpart(where, stimulus, capture)
    return where, stimulus


def replay_and_import(setup, name, where, stimulus, channel_filter, reference="first"):
    """One replay of a stimulus under one channel filter, imported: (replay summary, lines, import record, archives)."""
    from ocudu_cuda_isac.episodes import framework_pusch as importer

    plan, out = setup["plan"], setup["out"]
    tool.lower(plan, where, channel_filter, out / "logs" / f"lower-{name}-{channel_filter}.log")
    target = out / "replay" / name / channel_filter
    tool.replay(plan, where, channel_filter, target, out / "logs" / f"replay-{name}-{channel_filter}.log", reference)
    summary, lines = importer.read_replay(target, stimulus)
    made = importer.import_replay(stimulus, target, out / "import" / name / channel_filter)
    _, archives = importer.open_import(out / "import" / name / channel_filter)
    kept = where / "platforms" / platform.node() / channel_filter
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out / "import" / name / channel_filter, kept)
    return summary, lines, made, archives


def engine_agreement(lines, tolerance):
    """The lines of a replay that hold a reference: is every engine within the declared tolerance of its reference?"""
    held, worst = 0, []
    for line in lines:
        if not line["reference"]:
            continue
        held += 1
        for output, item in line["reference"]["agreement"].items():
            if output == "llr":
                continue
            rule = tolerance["estimates" if output in ("matched_filter", "filtered", "interpolated") else "receiver"]
            # A difference that is no number is beyond every tolerance: the comparison is written so that it is.
            if "shape_differs" in item or item.get("not_finite") or not (
                    item["largest_absolute"] <= rule["absolute"] + rule["relative"] * item["largest_reference"]):
                worst.append(f"{output} of the slot index {line['slot']}: {item}")
    return held, worst


def measured_agreement(lines):
    """Per output, the largest difference between an engine and its reference over the lines that hold one."""
    made = {}
    for line in lines:
        for output, item in ((line.get("reference") or {}).get("agreement") or {}).items():
            if "shape_differs" in item:
                made[output] = {"shape_differs": item["shape_differs"]}
                continue
            held = made.setdefault(output, {"largest_absolute": 0.0, "largest_reference": 0.0, "not_finite": 0})
            if "shape_differs" in held:
                continue
            for key in ("largest_absolute", "largest_reference"):
                held[key] = item[key] if not (item[key] <= held[key]) else held[key]
            held["not_finite"] += item.get("not_finite", 0)
    return made


def measured_line(found):
    return "; ".join(f"{output} {item}" if "shape_differs" in item else
                     f"{output} {item['largest_absolute']:.3g} where the reference reaches {item['largest_reference']:.3g}"
                     + (f" with {item['not_finite']} elements that are no numbers" if item["not_finite"] else "")
                     for output, item in sorted(found.items())) or "no line holds a reference"


# ---------------------------------------------------------------- cases
def run_environment(setup, grader):
    name, plan = "environment", setup["plan"]
    area = plan["area"]
    if not (area / tool.BUILD_RECORD).is_file():
        return grader.check(name, "build", False, f"{tool.shown(area / tool.BUILD_RECORD)} is absent: run make "
                                                  "framework-env on this host first")
    build = tool.read_json(area / tool.BUILD_RECORD)
    tree = tool.check_tree(plan)
    grader.check(name, "tree", tree["ok"],
                 f"{tree['identical'] + tree['large_files']} of {tree['files'] - 1} files of the pin "
                 f"{plan['lock']['source_ref']} at {plan['lock']['commit'][:12]} are in the copy byte for byte, "
                 f"{tree['large_files']} of them large-file objects held to the hash of their pointer; "
                 f"{tree['differing_count']} differ{(': ' + ', '.join(tree['differing'])) if tree['differing'] else ''}; "
                 f"the one add_subdirectory line is {'there' if tree['patched'] else 'NOT there'} and the directory of "
                 f"the runner {'has' if tree['runner_current'] else 'does NOT have'} the bytes of this commit")
    untimed = [build["parts"].get(part, {}) for part in ("configure", "build-untimed")]
    grader.check(name, "build", all(part.get("status") == 0 for part in untimed),
                 f"configure and the untimed build of the pin, each with status 0, in the image {build.get('image')}; "
                 f"patch {str(build.get('patch_sha256'))[:16]}; fetched at configure: "
                 f"{', '.join(build.get('fetched') or []) or 'not listed'}")
    about = tool.describe_container(plan, setup["out"] / "logs" / "describe.log")
    gpu = about.get("gpu", {})
    grader.check(name, "container", bool(gpu.get("name")) and "sha256" in about.get("plugin", {}),
                 f"the container sees {gpu.get('name')} (compute capability {gpu.get('compute_capability')}, driver "
                 f"{gpu.get('driver')}); plugin library {str(about.get('plugin', {}).get('sha256'))[:16]}; versions "
                 f"{about.get('versions')}")
    bindings = about.get("bindings") or {"problem": "the description of the container names none"}
    grader.check(name, "bindings", bindings.get("missing") == [],
                 f"the runtime bindings of MLIR-TensorRT hold the {bindings.get('checked')} names that the adapter takes "
                 "of them" if bindings.get("missing") == [] else
                 "the runtime bindings of MLIR-TensorRT do not hold what the adapter takes of them: "
                 + (", ".join(bindings.get("missing") or []) or str(bindings.get("problem"))))
    setup.update(build=build, tree_check=tree, container=about)
    if setup["config"]["own_tests"]:
        tests = tool.own_tests(plan, timed=False, say=lambda text: None)
        setup["own_tests"] = tests
        grader.check(name, "tests of the pin", all(item.get("ok", item["status"] == 0) for item in tests.values()),
                     "; ".join(f"{target}: status {item['status']}, {item.get('states', item['last'])[:200]} "
                               f"({item.get('log')})" for target, item in tests.items()))
    else:
        # The tests of the pin are run on a build once, by the command verify, and are read here by their record.
        proof = tool.proven(plan, about)
        setup["own_tests"] = proof["own_tests"]
        if setup["config"]["mode"] == "gate":
            grader.check(name, "tests of the pin", proof["ok"], proof["states"])
        else:
            grader.note(name, ("" if proof["ok"] else "not graded outside a gate: ") + proof["states"])
    return not grader.failed(name)


def run_unity(setup, grader):
    from ocudu_cuda_isac.episodes import framework_pusch as importer

    name, study, plan, out = "unity", setup["study"], setup["plan"], setup["out"]
    try:
        capture, where = reference_capture(setup)
        setup.update(capture=capture, capture_dir=where)
    except (tool.JobError, importer.FrameworkImportError) as error:
        capture = None
        grader.note(name, f"{error}: the stimuli of this host are read as copies, by hash")
    unity_dir, unity = ensure_stimulus(setup, "unity", capture)
    floor_dir, floor = ensure_stimulus(setup, "unity_floor", capture)
    slots, level = unity.record["counts"]["slots"], floor.record["source"]["noise"]["snr_db"]
    grader.check(name, "stimulus", slots == study["slots"] == floor.record["counts"]["slots"],
                 f"{unity.record['stimulus_id']} ({unity.record['sha256'][:16]}) and {floor.record['stimulus_id']} "
                 f"({floor.record['sha256'][:16]}), the unity channel without noise and with a noise floor at {level:g} dB, "
                 f"each hold one grid for each of the slot indices {slots}, where the study names {study['slots']}; cast "
                 f"to half precision with {unity.record['counts']['cast']['inexact']} inexact parts of "
                 f"{unity.record['counts']['cast']['parts']}")
    said = {}
    for label, where in (("unity", unity_dir), ("unity_floor", floor_dir)):
        tool.reference_decode(plan, where, out / "replay" / label / "numpy", out / "logs" / f"reference-{label}.log")
        said[label] = tool.read_json(out / "replay" / label / "numpy" / "reference.json")
    grader.check(name, "reference receiver",
                 all(item["decoded"] == item["opportunities"] == len(slots) for item in said.values()),
                 "the NumPy reference receiver of the pin returned the original transport block for "
                 f"{said['unity']['decoded']} of {said['unity']['opportunities']} grids without noise and for "
                 f"{said['unity_floor']['decoded']} of {said['unity_floor']['opportunities']} with the noise floor: the "
                 "stimulus and its receiver parameters are those of the grant")
    # The proof through the engines is taken on the unity channel with a noise floor. The inner receiver of the pin
    # estimates the noise covariance of its antennas and forms its regularizer in half precision, where the value
    # of its fixture, 1e-8, is zero: without noise that covariance is zero, and its Cholesky plugin is handed it.
    summary, lines, _, _ = replay_and_import(setup, "unity_floor", floor_dir, floor, study["default_filter"], "every")
    by_slot = {line["slot"]: line for line in lines}
    decoded = [slot for slot in slots if by_slot.get(slot, {}).get("decode", {}).get("payload_equal")]
    grader.check(name, "decode", decoded == slots,
                 f"on the unity channel with a noise floor at {level:g} dB the Framework's receiver returned the original "
                 f"transport block on the slot indices {decoded} of {slots}, each through its own engine: "
                 + "; ".join(f"slot {slot} {by_slot[slot]['engine']} CRC {'ok' if by_slot[slot]['decode']['crc_ok'] else 'FAILED'}"
                             f"{soft_bits(by_slot[slot])}" for slot in slots if slot in by_slot)
                 + f" (executor {summary['executor']})")
    held, worst = engine_agreement(lines, study["tolerance"]["engine"])
    measured = measured_agreement(lines)
    grader.check(name, "engine and reference", held == len(lines) and not worst,
                 f"{held} engines against the same function without lowering on their grid: "
                 + (f"all outputs within the declared tolerance {study['tolerance']['engine']}" if not worst else
                    f"{len(worst)} output(s) beyond the declared tolerance {study['tolerance']['engine']}, first: {worst[0]}")
                 + f". Largest difference by output: {measured_line(measured)}")
    clean = None
    try:
        tool.replay(plan, unity_dir, study["default_filter"], out / "replay" / "unity" / study["default_filter"],
                    out / "logs" / f"replay-unity-{study['default_filter']}.log", "none")
        _, clean_lines = importer.read_replay(out / "replay" / "unity" / study["default_filter"], unity)
        clean = {"decoded": sum(bool(line["decode"]["payload_equal"]) for line in clean_lines), "of": len(clean_lines),
                 "soft_bits_not_finite": sum((line.get("llr") or {}).get("not_finite", 0) for line in clean_lines),
                 "soft_bits": sum((line.get("llr") or {}).get("elements", 0) for line in clean_lines)}
        grader.note(name, f"without noise the engines returned the transport block for {clean['decoded']} of {clean['of']} "
                          f"grids, with {clean['soft_bits_not_finite']} of {clean['soft_bits']} soft bits not finite. "
                          "Nothing is graded on it: a grid without noise leaves the receiver a noise covariance of zero")
    except (tool.JobError, importer.FrameworkImportError) as error:
        clean = {"problem": tool.printable(error, 400)}
        grader.note(name, f"without noise the replay through the engines did not end: {clean['problem']}. Nothing is "
                          "graded on it")
    setup["unity"] = {"stimulus": {"id": floor.record["stimulus_id"], "sha256": floor.record["sha256"]},
                      "vector": f"the unity channel with a noise floor at {level:g} dB, independent on every antenna",
                      "noise": floor.record["source"]["noise"],
                      "reference_receiver": {key: {"decoded": item["decoded"], "of": item["opportunities"]}
                                             for key, item in said.items()},
                      "slots": {str(slot): {"engine": by_slot[slot]["engine"],
                                            "payload_equal": bool(by_slot[slot]["decode"]["payload_equal"]),
                                            "crc_ok": bool(by_slot[slot]["decode"]["crc_ok"]),
                                            "reference_payload_equal": bool((by_slot[slot]["reference"] or {}).get(
                                                "decode", {}).get("payload_equal"))}
                                for slot in slots if slot in by_slot},
                      "without_noise": dict(clean, stimulus={"id": unity.record["stimulus_id"],
                                                             "sha256": unity.record["sha256"]}),
                      "engine_reference": {"held": held, "beyond": worst[:6], "tolerance": study["tolerance"]["engine"],
                                           "measured": measured},
                      "executor": summary["executor"], "executor_fallback": summary.get("executor_fallback")}
    setup["unity_dir"] = floor_dir
    if summary.get("executor_fallback"):
        grader.note(name, f"the reused session of the runtime did not serve, and the executor of the pin answered: "
                          f"{summary['executor_fallback']}")
    return not grader.failed(name)


def soft_bits(line):
    """What a line says of its soft bits where some are not finite: the sign of a receiver that divided by zero."""
    found = line.get("llr") or {}
    return f", {found['not_finite']} of {found['elements']} soft bits not finite" if found.get("not_finite") else ""


def run_control(setup, grader):
    from ocudu_cuda_isac.episodes import framework_pusch as importer
    from ocudu_cuda_isac.evaluation import receivers

    name, study = "control", setup["study"]
    pair_dir, pair = ensure_stimulus(setup, "reference_pair", setup.get("capture"), setup["config"]["limit"] or None)
    theirs = read_counterpart(pair_dir)
    if theirs is None:
        return grader.check(name, "counterpart", False, f"{tool.shown(pair_dir)} holds no records of DeepSig-OCUDU for "
                                                        "its opportunities: it is exported on the host that holds the pair")
    summary, lines, made, archives = replay_and_import(setup, "reference_pair", pair_dir, pair, study["default_filter"])
    found = receivers.parity(archives["o2"].records, theirs["o2"], study["tolerance"]["control"])
    coverage, comparison = found["coverage"], found["comparison"]
    scale = sorted(set(made["amplitude"]["declared_scale"].values()))
    grader.check(name, "coverage", coverage["paired"] == coverage["first"] == coverage["second"] == coverage["compared"] > 0,
                 f"{coverage['paired']} of {coverage['second']} O2 records of DeepSig-OCUDU are paired with the "
                 f"{coverage['first']} imported records by episode, opportunity and grant; {coverage['compared']} "
                 f"compared on their whole pilot support, {coverage['no_common_support']} without common support, "
                 f"{coverage['other_grant']} of one opportunity under different grant keys")
    grader.check(name, "matched filter equals O2", found["within"],
                 f"{comparison['beyond_tolerance']} of {comparison['valid_in_both']} elements lie beyond "
                 f"{study['tolerance']['control']} of complex magnitude after the declared factor {scale}; largest "
                 f"relative difference {comparison['largest_relative']:.3g}, largest absolute "
                 f"{comparison['largest_absolute']:.3g}; {comparison['validity_differs']} validity bits apart; "
                 f"{facts_line(found['error'])}; best shift along the comb {found['relation']['shifts']}")
    decoded = sum(line["decode"]["payload_equal"] for line in lines)
    grader.note(name, f"the Framework decoded {decoded} of {len(lines)} grids of the pair with {study['default_filter']}; "
                      "nothing is graded on it: the two receivers are not expected to decide alike")
    setup["control"] = dict(found, stimulus={"id": pair.record["stimulus_id"], "sha256": pair.record["sha256"]},
                            declared_scale=scale, channel_filter=study["default_filter"],
                            decode={"decoded": decoded, "of": len(lines)})
    setup.update(pair_dir=pair_dir, pair=pair, theirs=theirs, imports={study["default_filter"]: archives})
    return not grader.failed(name)


def run_comparison(setup, grader):
    from ocudu_cuda_isac.episodes import framework_pusch as importer
    from ocudu_cuda_isac.episodes import stage_views as views
    from ocudu_cuda_isac.evaluation import receivers

    name, study, pairs = "comparison", setup["study"], []
    setup["pairs"] = pairs  # the pairs that were formed stay in the records where a later part of the case ends in a fault
    pair_dir, pair, theirs = setup["pair_dir"], setup["pair"], setup["theirs"]
    sources = importer.sources_of(pair)
    lattices = {grant: lattice for grant, (_, lattice) in sources.items()}
    grant_of = {int(importer.reference.opaque_key(item["record_sha256"]), 16): grant
                for grant, item in pair.record["grants"].items()}
    channel = None
    if setup.get("capture"):
        try:
            channel = importer.Channel(setup["capture"].channel)
        except importer.FrameworkImportError as error:
            grader.note(name, f"the stored channel of the pair is not read on this host, and no fidelity is stated for it: {error}")

    def stored(found):
        return None if channel is None else receivers.fidelity(found, channel, lattices,
                                                               lambda record: grant_of[record.header["grant"]])
    for channel_filter in study["filters"]:
        if channel_filter not in setup["imports"]:
            setup["imports"][channel_filter] = replay_and_import(setup, "reference_pair", pair_dir, pair, channel_filter)[3]
        mine = setup["imports"][channel_filter]
        for estimate, tolerance in (("o2", study["tolerance"]["control"]), ("o3", None)):
            found = receivers.parity(mine[estimate].records, theirs[estimate], tolerance)
            pairs.append(dict(found, id=f"reference_pair-{estimate}-{channel_filter}", stimulus=pair.record["stimulus_id"],
                              channel_filter=channel_filter, factor="host",
                              rows=[receivers.cell_id("aerial_framework", estimate, channel_filter),
                                    receivers.cell_id("deepsig_ocudu", estimate)],
                              fidelity={"aerial_framework": stored(mine[estimate].records),
                                        "deepsig_ocudu": stored(theirs[estimate])}))
            grader.note(name, f"reference pair, {channel_filter}, {estimate}: Framework against DeepSig-OCUDU "
                              f"{facts_line(found['error'])}; {found['coverage']['compared']} of "
                              f"{found['coverage']['second']} records")
        other = pair_dir / "platforms"
        for host in sorted(path.name for path in other.iterdir() if path.name != platform.node()) if other.is_dir() else []:
            if (other / host / channel_filter / importer.IMPORT_FILE).is_file():
                _, theirs_fw = importer.open_import(other / host / channel_filter)
                for estimate in ("o2", "o3"):
                    found = receivers.parity(mine[estimate].records, theirs_fw[estimate].records, study["tolerance"]["platforms"])
                    pairs.append(dict(found, id=f"platform-{host}-{estimate}-{channel_filter}", factor="placement",
                                      stimulus=pair.record["stimulus_id"], channel_filter=channel_filter,
                                      rows=[f"{platform.node()}:{receivers.cell_id('aerial_framework', estimate, channel_filter)}",
                                            f"{host}:{receivers.cell_id('aerial_framework', estimate, channel_filter)}"],
                                      fidelity=None))
                    grader.check(name, f"platforms {estimate} {channel_filter}", found["within"],
                                 f"the estimates of this host and of {host} on the same bytes: "
                                 f"{found['comparison']['beyond_tolerance']} of {found['comparison']['valid_in_both']} "
                                 f"elements beyond {study['tolerance']['platforms']}; {facts_line(found['error'])}")
    o2_pairs = [item for item in pairs if item["id"].startswith("reference_pair-o2-")]
    grader.check(name, "matched filter under every filter", all(item["within"] for item in o2_pairs) and len(o2_pairs) == 3,
                 "the matched filter does not depend on the channel filter of the row: against O2 it lies within the "
                 "tolerance of the control under " + ", ".join(item["channel_filter"] for item in o2_pairs if item["within"]))
    # The smoke set was traced and never replayed through DeepSig-OCUDU: its counterpart is the least squares of the
    # same grid, formed offline by the arithmetic of the observer, and the stored channel.
    try:
        smoke_dir, smoke = ensure_stimulus(setup, "smoke_set", setup.get("capture"), setup["config"]["smoke_limit"] or None)
    except Exception as error:  # noqa: BLE001 - whatever stops the export is the line of this check
        grader.check(name, "smoke set", False, f"the smoke set of I-02 could not be exported: {type(error).__name__}: {error}")
        smoke = None
    if smoke is not None:
        smoke_sources = importer.sources_of(smoke)
        plan_path = smoke_dir / "channel-plan.json"
        smoke_channel = importer.Channel(tool.read_json(plan_path)) if plan_path.is_file() else None
        for channel_filter in study["filters"]:
            _, lines, _, archives = replay_and_import(setup, "smoke_set", smoke_dir, smoke, channel_filter)
            least = []
            for record, item in zip(archives["o2"].records, [smoke.record["opportunities"][line["sequence"]] for line in lines]):
                source, lattice = smoke_sources[item["grant_id"]]
                grid = smoke.grid(item["sequence"])
                values, valid = views.least_squares(lattice.take(grid), lattice.pilots()[None])
                valid = valid & lattice.filled[None]
                least.append(views.view_record(record, values, valid, views.steps_of(record)))
            found = receivers.parity(archives["o2"].records, least, study["tolerance"]["control"])
            smoke_grants = {int(importer.reference.opaque_key(value["record_sha256"]), 16): grant
                            for grant, value in smoke.record["grants"].items()}
            fidelity = {estimate: None if smoke_channel is None else receivers.fidelity(
                archives[estimate].records, smoke_channel, {grant: lattice for grant, (_, lattice) in smoke_sources.items()},
                lambda record: smoke_grants[record.header["grant"]]) for estimate in ("o2", "o3")}
            pairs.append(dict(found, id=f"smoke_set-o2-{channel_filter}", stimulus=smoke.record["stimulus_id"],
                              channel_filter=channel_filter, factor="host",
                              rows=[receivers.cell_id("aerial_framework", "o2", channel_filter),
                                    "the least squares of the same grid, formed offline by the arithmetic of the observer"],
                              fidelity={"aerial_framework": fidelity}))
            grader.check(name, f"smoke set {channel_filter}", found["within"],
                         f"{found['coverage']['compared']} grids of the smoke set: the matched filter against the least "
                         f"squares of the same grid, {found['comparison']['beyond_tolerance']} of "
                         f"{found['comparison']['valid_in_both']} elements beyond the tolerance of the control; "
                         f"{sum(line['decode']['payload_equal'] for line in lines)} of {len(lines)} decoded")
            for estimate in ("o2", "o3"):
                if fidelity[estimate]:
                    grader.note(name, f"smoke set, {channel_filter}, {estimate} against the stored channel: "
                                      + "; ".join(f"{level} {facts_line(item)}" for level, item in fidelity[estimate]["by"].items()))
        if smoke_channel is not None:
            smoke_channel.close()
    if channel is not None:
        channel.close()
    setup["pairs"] = pairs
    return not grader.failed(name)


def run_timed(setup, grader):
    name, study, plan, out = "timed", setup["study"], setup["plan"], setup["out"]
    timed = study["timed"]
    made = {"built": False, "rows": [], "grant": None, "beside_sensor": timed["beside_sensor"]["states"]}
    setup["timed"] = made
    part = setup["build"]["parts"].get("build-timed")
    if not setup["config"]["timed"]:
        made.update(launched=False, states="not launched by this configuration: the timed runner has a run of its own, "
                                           "make framework-timed, for the cells of I-13")
        grader.note(name, "the timed runner is not launched by this configuration: it has a run of its own, make "
                          "framework-timed, whose evidence the cells of I-13 wait for. The untimed part of the step is "
                          "accepted without it")
        return True
    made["launched"] = True
    if not part or part.get("status") != 0:
        made["problem"] = " / ".join((part or {}).get("excerpt") or [])[:600] or (part or {}).get("last") \
            or "the C++ pipeline was not built: make framework-env"
        grader.note(name, f"the PUSCH pipeline of the pin is not built on this host: {made['problem']} "
                          f"({(part or {}).get('log')}). The untimed part of the step is accepted without it")
        return True
    runner = setup["build"]["parts"].get("build-runner")
    if not runner or runner.get("status") != 0:
        made["problem"] = " / ".join((runner or {}).get("excerpt") or [])[:600] or (runner or {}).get("last") \
            or "the runner was not built: make framework-env"
        return grader.check(name, "runner", False,
                            f"the pipeline of the pin is built and the runner of this step is not: {made['problem']} "
                            f"({(runner or {}).get('log')}). That is a fault of this step and of no host")
    made["built"] = True
    own = tool.own_tests(plan, timed=True, say=lambda text: None, untimed=False)[
        plan["study"]["framework"]["own_tests"]["timed"]]
    made["own_tests"] = own
    if own["status"] != 0:
        made["problem"] = f"the pipeline tests of the pin ended with status {own['status']}: {own['last']}"
        grader.note(name, f"{made['problem']} ({own['log']}). The pipeline does not run on this host, and the untimed part "
                          "of the step is accepted without it")
        return True
    grader.check(name, "tests of the pin", True, f"{plan['study']['framework']['own_tests']['timed']} of the pin passed: "
                                                  f"{own.get('states', 'status 0')[:600]}")
    tool.lower_vector(plan, out / "logs" / "lower-vector.log")
    engines = [engine for engine in tool.engines_of(plan, "vector") if engine["builder_level"] == study["levels"]["timed"]]
    if not engines:
        return grader.check(name, "engine", False, "no engine of the reference vector at builder level 5 was lowered")
    engine = engines[-1]
    schedule = records.offered(study["slots"], timed["tdd"]["frame_slots"], timed["tdd"]["slot_ns"], timed["releases"])
    for mode in timed["modes"]:
        where = out / "timed" / f"vector-{mode}"
        status, last = tool.timed(plan, "vector", mode, schedule, where, out / "logs" / f"timed-vector-{mode}.log",
                                  engine=str(ROOT / engine["directory"] / engine["tensorrt_engine"]))
        if status != 0:
            grader.check(name, f"vector {mode}", False, f"the runner ended with status {status}: {last}")
            continue
        calls, said = records.read_calls(where / "calls.jsonl", len(schedule)), tool.read_json(where / "timed.json")
        row = {"workload": "vector", "vector": timed["vector"], "mode": mode, "labels": timed["labels"],
               "fronthaul": {"layout": "tv_direct"}, "engines": [engine], "calls": calls, "summary": said}
        refusal = records.timed_row_refusal(row)
        made["rows"].append(row)
        grader.check(name, f"vector {mode}", refusal is None and calls["crc_failed"] == 0 and said["first_payload_equal"]
                     and said["last_payload_equal"],
                     f"{calls['calls']} calls in the order of {len(schedule)} releases, {calls['samples']} samples, "
                     f"{calls['crc_failed']} with a failed CRC, {calls['late']} late; the payload of the first and of the "
                     f"last call {'equal' if said['first_payload_equal'] and said['last_payload_equal'] else 'DIFFER from'} "
                     f"the bytes of the vector; engine {engine['name']} at builder level {engine['builder_level']}"
                     + (f"; refused as a timed row: {refusal}" if refusal else ""))
    grader.note(name, f"beside the sensor under MPS: not run by this gate. {timed['beside_sensor']['states']}")
    try:
        made["grant"] = decode_grant(setup, schedule)
        grader.note(name, f"workload (b), the grant of the study through the C++ pipeline: {made['grant']['states']}. It "
                          "accepts nothing")
    except Exception as error:  # noqa: BLE001 - (b) is recorded as passed or failed and accepts nothing
        made["grant"] = {"passed": False, "states": f"not decoded: {type(error).__name__}: {error}"}
        grader.note(name, f"workload (b): {made['grant']['states']}. It accepts nothing")
    return not grader.failed(name)


def decode_grant(setup, schedule):
    """Workload (b): the unity vector of each slot index through the C++ pipeline with the engine of its slot."""
    from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli

    study, plan, out, unity_dir = setup["study"], setup["plan"], setup["out"], setup["unity_dir"]
    unity = stimuli.open_stimulus(unity_dir)
    slots = {}
    for item in unity.record["opportunities"]:
        grant, slot = unity.record["grants"][item["grant_id"]], item["slot"]
        where = out / "timed" / f"grant-s{slot:02d}"
        where.mkdir(parents=True)
        parameters = dict(grant["receiver"]["runtime"], n_prb=grant["receiver"]["inner"]["n_prb"])
        (where / "parameters.txt").write_text("".join(f"{key} {value}\n" for key, value in sorted(parameters.items())))
        # One engine at builder level 5 is lowered for a slot index before its decode, and the slot indices after
        # the first that does not decode are not lowered: the module of the pin carries the engine of this grant
        # or it does not, and a lowering at that level is long.
        tool.lower(plan, unity_dir, study["default_filter"], out / "logs" / f"lower-receiver-s{slot:02d}.log", "receiver",
                   study["levels"]["timed"], slots=[slot])
        engine = [engine for engine in tool.engines_of(plan, study["cell"]) if engine["slot"] == slot
                  and engine["kind"] == "receiver" and engine["builder_level"] == study["levels"]["timed"]][-1]
        (where / "engines.txt").write_text(f"{slot} {ROOT / engine['directory'] / engine['tensorrt_engine']}\n")
        (where / "grids.txt").write_text(f"0 {unity_dir / item['file']}\n")
        releases = [dict(release, slot=slot, grid=0) for release in schedule]
        status, last = tool.timed(plan, "grant", "stream", releases, where, out / "logs" / f"timed-grant-s{slot:02d}.log",
                                  grant={"parameters": where / "parameters.txt", "engines": where / "engines.txt",
                                         "grids": where / "grids.txt", "payload": unity_dir / grant["tb_file"],
                                         "stimulus": unity_dir})
        said = tool.read_json(where / "timed.json") if status == 0 else None
        slots[str(slot)] = {"status": status, "last": last, "engine": engine["name"],
                            "decoded": bool(said and said["crc_failed"] == 0 and said["first_payload_equal"]
                                            and said["last_payload_equal"]),
                            "crc_failed": said["crc_failed"] if said else None}
        if not slots[str(slot)]["decoded"]:
            break
    passed = len(slots) == len(unity.record["opportunities"]) and all(item["decoded"] for item in slots.values())
    return {"passed": passed, "slots": slots, "open": stimuli.runtime_open(next(iter(unity.record["grants"].values()))["receiver"]),
            "states": ("the transport block returned on every slot index: the module of the pin carries the engine of "
                       "this grant" if passed else
                       "the transport block did not return on " + ", ".join(
                           f"slot {slot} ({item['last'][:120]})" for slot, item in slots.items() if not item["decoded"])
                       + f", after which no further slot index was tried ({len(slots)} of "
                         f"{len(unity.record['opportunities'])} tried): the cells of (b) stay planned cells and are struck at the freeze of I-15 with this reason")}


def run_records(setup, grader):
    name, study, plan, out = "records", setup["study"], setup["plan"], setup["out"]
    build, about = setup["build"], setup["container"]
    engines = [engine for cell in (study["cell"], "vector") for engine in tool.engines_of(plan, cell)]
    tree = tool.read_json(plan["area"] / tool.TREE_RECORD)
    run = records.sealed({
        "schema": records.RUN_SCHEMA, "run_id": out.parent.name,
        "host": {"name": platform.node(), "machine": platform.machine(), "gpu": about.get("gpu", {})},
        "label": records.LABEL, "labels": study["labels"],
        "framework": {"revision": plan["lock"]["commit"], "source_ref": plan["lock"]["source_ref"],
                      "patch": tree["patch"], "fetched": build.get("fetched") or [], "large_files": tree["large_files"],
                      "image": build.get("image"), "image_id": build.get("image_id"), "tree": setup["tree_check"],
                      "own_tests": setup.get("own_tests")},
        "container": about, "engines": engines,
        "stimuli": {key: setup[key]["stimulus"] for key in ("unity", "control")},
        "unity": setup["unity"],
        "control": {key: setup["control"][key] for key in ("within", "coverage", "comparison", "tolerance", "error",
                                                           "relation", "declared_scale", "channel_filter", "stimulus")},
        "comparisons": [pair["id"] for pair in setup["pairs"]], "timed": setup.get("timed"),
        "timing": "the replay is untimed: this record supports no latency statement",
        "notes": ["the smoke set of I-02 was never replayed through DeepSig-OCUDU: its counterpart is the least squares "
                  "of the same grids, formed offline",
                  "the rows of F9 on the research set, and the mirror rows of F13 and F14, are planned cells"]})
    stacks = {"aerial_framework": {"revision": plan["lock"]["commit"], "source_ref": plan["lock"]["source_ref"],
                                   "patch_sha256": tree["patch"]["sha256"]},
              "deepsig_ocudu": {"revision": load_lock("ocudu"),
                                "records": tool.shown(setup["capture_dir"]) if setup.get("capture_dir") else
                                "the counterpart beside the stimulus"}}
    parity = records.sealed({
        "schema": records.PARITY_SCHEMA, "run_id": out.parent.name,
        "host": {"name": platform.node(), "gpu": about.get("gpu", {})}, "label": records.LABEL, "labels": study["labels"],
        "stacks": stacks, "pairs": setup["pairs"],
        "fidelity": "each pair holds, for each receiver, the error and the best complex factor of its estimates against "
                    "the stored channel by noise level, where the host holds the set",
        "rows": {"planned": sorted(planned_cells(setup["config"]["records"])),
                 "states": "the rows of the frozen chain are planned cells of F9: python scripts/framework_replay.py "
                           "research forms them by hand on a kept capture of I-06, and the rehearsal of I-15 launches them"},
        "timing": "the replay is untimed: this record supports no latency statement"})
    tool.write_json(out / "framework_run.json", run)
    tool.write_json(out / "receiver_parity.json", parity)
    problems = []
    for check, value in ((lambda: records.check_run(run, study), "framework_run.json"),
                         (lambda: records.check_parity(parity), "receiver_parity.json")):
        try:
            check()
        except records.FrameworkRecordError as error:
            problems.append(f"{value}: {error}")
    grader.check(name, "checkers", not problems,
                 "framework_run.json and receiver_parity.json pass their checkers" if not problems else "; ".join(problems))
    grader.check(name, "run", not problems and records.run_passed(run),
                 f"framework_run.json ({run['sha256'][:16]}): revision {run['framework']['revision'][:12]}, patch "
                 f"{run['framework']['patch']['sha256'][:16]}, {len(engines)} engines by hash lowered on "
                 f"{sorted({str(engine['gpu'].get('name')) for engine in engines})}, the unity vector decoded on "
                 f"{sorted(run['unity']['slots'])}, the control held, label {run['label']}")
    grader.check(name, "parity", not problems,
                 f"receiver_parity.json ({parity['sha256'][:16]}): {len(parity['pairs'])} pairs of rows with their "
                 "coverage, their error and the revision of each stack")
    seeded = dict(run, control=dict(run["control"], latency_us=4.0))
    refused = None
    try:
        records.check_run(records.sealed(seeded), study)
    except records.FrameworkRecordError as error:
        refused = str(error)
    grader.check(name, "no latency", refused is not None and "latency" in refused,
                 f"the record of this run with a latency added is refused: {refused}")
    cells = planned_cells(setup["config"]["records"])
    grader.check(name, "cells", len(cells) == 8 and all(INDEX in cell["built_in"] for cell in cells.values()),
                 f"the cell list holds {len(cells)} cells of {FAMILY} for the Framework, four on each platform, each "
                 f"naming {INDEX}: {', '.join(sorted(cells))}")
    return not grader.failed(name)


def load_lock(name):
    spec = importlib.util.spec_from_file_location("check_pins", ROOT / "scripts/check_pins.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_lock(ROOT)[name]["commit"]


def plan_only(config, args):
    plan = tool.resolve(ROOT / config["study"])
    absent = tool.describe(plan)
    cells = planned_cells(config["records"])
    print(f"  cell list: {len(cells)} planned cells of {FAMILY} for the Framework name {INDEX}: {', '.join(sorted(cells))}")
    stimuli_root = Path(args.stimuli) if args.stimuli else plan["stimuli"]
    for name, item in plan["study"]["stimuli"].items():
        if isinstance(item, dict):
            where = stimuli_root / item["id"]
            print(f"  stimulus {name}: {tool.shown(where)} " + ("exists and is read by hash" if where.is_dir() else
                                                                 "is exported by the gate on the host that holds its source"))
    print(f"  cases of the mode {config['mode']}: {', '.join(CASES[config['mode']])}")
    if len(cells) != 8 or any(INDEX not in cell["built_in"] for cell in cells.values()):
        raise ConfigError(f"the cell list does not hold eight cells of {FAMILY} for the Framework that name {INDEX}")
    print(f"framework_pusch: the plan resolves in the mode {config['mode']}; {absent} kept input(s) are not on this host; "
          "nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--reference", type=Path, help="the kept replay of the reference pair: plan.json and both consumers")
    parser.add_argument("--stimuli", type=Path, help="where the stimuli are kept (default: that of the study)")
    parser.add_argument("--capture", type=Path, help="mode check, by hand: a kept capture of I-06 for the frozen chain")
    parser.add_argument("--host-free", action="store_true",
                        help="outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan_only(config, args)
    except (ConfigError, tool.JobError, records.FrameworkRecordError, ws.WorkshopError, ValueError, OSError) as error:
        parser.exit(2, f"framework_pusch: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "framework_pusch: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"framework_pusch: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    plan = tool.resolve(ROOT / config["study"])
    grader, mode = Grader(), config["mode"]
    names = CASES[mode]
    setup = {"config": config, "out": out, "plan": plan, "study": plan["study"], "reference": args.reference,
             "stimuli": (Path(args.stimuli).resolve() if args.stimuli else
                         plan["stimuli"] if mode == "gate" else out / "stimuli"), "imports": {}, "pairs": []}
    runners = {"environment": run_environment, "unity": run_unity, "control": run_control, "comparison": run_comparison,
               "timed": run_timed, "records": run_records}
    ran = {}
    with tool.Host(out.parent.name, not args.host_free, out / "lock.log"):
        for case in names:
            before = len(grader.results)
            waits = NEEDS.get(case, ()) if mode == "gate" else tuple(name for name in ("environment",) if name != case)
            lacking = [other for other in waits if not ran.get(other)]
            absent = [key for key in INPUTS.get(case, ()) if key not in setup]
            if lacking or absent:
                grader.check(case, "blocked", False,
                             f"the case {lacking[0]} did not pass: the case was not run" if lacking else
                             f"an earlier case left no {', '.join(absent)} for it: the case was not run")
                ran[case] = False
                continue
            try:
                passed = runners[case](setup, grader)
            except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
                (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
                grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
                passed = False
            if len(grader.results) == before and not passed:
                grader.check(case, "driver", False, "the case produced no check")
            ran[case] = bool(passed)
        if mode == "check" and args.capture:
            status = tool.main(["research", "--capture", str(args.capture), "--output", str(out / "research"), "--host-held"])
            grader.note("research", f"the kept capture {args.capture} through the Framework with the frozen chain ended with "
                                    f"status {status}: research/research.json. It accepts nothing")
    failed = grader.failed()
    cases_passed = [case for case in names if not grader.failed(case)]
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "mode": mode, "run_id": out.parent.name,
        "cases": len(names), "cases_passed": len(cases_passed), "cases_failed": len(names) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: a case of this host did not pass",
        "acceptance": "build accepted with the label functional: the Framework's receiver decodes the unity vector on "
                      "every uplink slot index and its matched filter equals O2 of DeepSig-OCUDU; nothing is timed and "
                      "nothing is graded between the receivers" if mode == "gate" else
                      "no acceptance: the quick check runs the cases of the gate on the first opportunities" if mode == "check"
                      else "no acceptance of the step: the timed runner on the pipeline of the pin, for the cells of I-13",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(names)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    tool.write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (ROOT / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    tool.write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "mode": mode,
        "run_id": out.parent.name, "host": platform.node(),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": tool.digest(args.config)},
        "launched": "the container of the pinned Aerial Framework: the replay of the stimuli through its engines"
                    + (", and the timed runner" if config["timed"] else ""),
        "files": {path.name: tool.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"framework_pusch: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
