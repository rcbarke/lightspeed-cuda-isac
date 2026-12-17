#!/usr/bin/env python3
"""Implementation index I-18 hardware gate (selector trained_filter): the trained channel filter of the Framework.

    python tests/integration/trained_filter.py --config configs/integration/trained_filter_check.json --plan
    python tests/integration/trained_filter.py --config configs/integration/trained_filter_check.json --output-dir DIR
    python tests/integration/trained_filter.py --config configs/integration/trained_filter.json --output-dir DIR

The step runs on two hosts, and this driver runs the half of the host it is started on, by the
profile of that host. Its job runs outside every gate (rule 7), by scripts/trained_filter.py.

The mode check is the quick check, and it writes what the job costs:

  on the host of the fits   seal, environment, probe, cost. The environment asks the container, before
                            anything long, whether JAX computes on the device and whether the DM-RS plugin
                            of the pin answers the one call that the trainer makes of it. The probe is the
                            fit of the configuration of the tutorial of the pin, with the generator and the
                            trainer on a second size: the peak memory and the rate of each
  on the Spark              seal, environment, probe, level, entry, unit, cost. The probe is the same fit on
                            the channels that the host of the fits generated, held against its loss epoch by
                            epoch. The level states the inputs of the model on validation opportunities, by
                            the trainer's own function and by the arithmetic of the wrapper. The entry takes
                            the model of the probe of the other host, lowers it and proves it on one slot
                            index. The unit holds the lists and the cells of the addendum to the sealed
                            checkers. cost.json states the hours of every fit and of the validation rows

The mode gate is the acceptance, on the Spark, and launches nothing: it reads what the two halves
of the job left. seal, fits, proof, rows, unit, timed, records.

Every count of detections, every error and every service time is stated and is no condition.
Nothing is graded, and nothing here opens a held-out or a reserve entry. The gate holds the host by
rule G5: outside a gate, pass --host-free.
"""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as records  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

SELECTOR, INDEX, GRADE_SCHEMA = "trained_filter", "I-18", "integration-grade/v1"
CONFIG_SCHEMA = "integration-config/trained_filter/v1"
CONFIG_FIELDS = ("schema", "study", "records", "mode")
CASES = {("check", "fits"): ("seal", "environment", "probe", "cost"),
         ("check", "rows"): ("seal", "environment", "probe", "level", "entry", "unit", "cost"),
         ("gate", "rows"): ("seal", "fits", "proof", "rows", "unit", "timed", "records"),
         ("gate", "fits"): ("seal", "fits")}
# In a quick check a case waits for the environment alone, so that one run shows every fault that it can reach.
NEEDS = {"probe": ("environment",), "level": ("environment",), "entry": ("environment",)}


class ConfigError(ValueError):
    """The configuration of the driver is refused."""


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = load_script("trained_filter")
addendum = load_script("ws_addendum")
fr = tool.fr


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="ascii"))
    if "base" in config:
        base = json.loads((Path(path).parent / config.pop("base")).read_text(encoding="ascii"))
        config = dict(base, **config)
    if set(config) != set(CONFIG_FIELDS) or config["schema"] != CONFIG_SCHEMA or config["mode"] not in ("check", "gate"):
        raise ConfigError(f"the configuration is a {CONFIG_SCHEMA} object of exactly {', '.join(CONFIG_FIELDS)}, with the "
                          "mode check or gate")
    return config


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        detail = fr.printable(detail, 1200)
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {fr.printable(detail, 1200)}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def half_of(ctx):
    """Which half of the step this host runs: that of the fits, or that of the engines and the rows."""
    return "rows" if ctx["host"]["protocol_host"] == ctx["study"]["hosts"]["rows"] else "fits"


def hours(value):
    return "not measured" if value is None else f"{value:.1f} h"


def gib(value):
    return "not measured" if value is None else f"{value / 2 ** 30:.1f} GiB"


# ---------------------------------------------------------------- cases of both modes
def held_files(root=ROOT):
    """Every file that version 1 holds by hash and that this tree can be asked for, against that hash:
    (count, [the files with other bytes])."""
    directory = Path(root) / "experiments/infocom_ws"
    protocol = ws.Records(directory).protocol
    wanted = dict(protocol["runner"]["files"])
    wanted[protocol["campaign"]["lists"]["path"]] = protocol["campaign"]["lists"]["sha256"]
    for item in protocol["records"].values():
        wanted[f"experiments/infocom_ws/{item['path']}"] = item["sha256"]
    changed = [name for name, digest in sorted(wanted.items())
               if not (Path(root) / name).is_file() or cp.file_sha256(Path(root) / name) != digest]
    # The slot of the reduction holds its files by one hash of all of them, formed by the function of its tool.
    reduce = load_script("ws_reduce")
    try:
        whole = reduce.code_sha256(root) == protocol["reduction"]["sha256"]
    except OSError:
        whole = False
    if not whole:
        changed.append("the reduction, one of " + ", ".join(reduce.CODE))
    return len(wanted) + len(reduce.CODE), changed


def run_seal(setup, grader):
    name = "seal"
    try:
        seal = tool.seal_of()
    except cp.CampaignError as error:
        return grader.check(name, "protocol", False, f"the protocol of this tree is not frozen under its seal: {error}")
    setup["seal"] = seal
    grader.check(name, "protocol", seal.startswith(tool.SEAL_OF_VERSION_1),
                 f"the seal of the protocol, formed again from the records of the tree by the function of the campaign, "
                 f"is {seal[:16]}, and that of version 1 is {tool.SEAL_OF_VERSION_1}")
    count, changed = held_files()
    grader.check(name, "files of version 1", not changed,
                 f"{count - len(changed)} of {count} files that version 1 holds by hash have the bytes of that hash: the "
                 "cell list, the levels and the claims of the protocol, the lists of the campaign, the four files of the "
                 "runner and the files of the reduction. This step touched none of them"
                 if not changed else f"other bytes than version 1 holds: {', '.join(changed)}")
    return not grader.failed(name)


def run_environment(setup, grader):
    name, ctx, out = "environment", setup["ctx"], setup["out"]
    fw, half = ctx["fw"], setup["half"]
    missing = [path for path, digest in ctx["plan"]["pin"]["files"].items() if digest is None]
    grader.check(name, "pin", not missing,
                 f"the trainer, its file and the file of its generator are in the checkout of the pin at "
                 f"{ctx['plan']['pin']['commit'][:12]}, with the two files of its tutorial"
                 if not missing else f"not in the checkout of the pin on this host: {', '.join(missing)}")
    if not (fw["area"] / fr.BUILD_RECORD).is_file():
        return grader.check(name, "build", False, f"{fr.shown(fw['area'] / fr.BUILD_RECORD)} is absent: run make "
                                                  "framework-env on this host first")
    build = fr.read_json(fw["area"] / fr.BUILD_RECORD)
    untimed = [build["parts"].get(part, {}) for part in ("configure", "build-untimed")]
    grader.check(name, "build", all(part.get("status") == 0 for part in untimed),
                 f"configure and the untimed build of the pin, each with status 0, in the image {build.get('image')}")
    about = tool.describe(ctx, out / "logs" / "describe.log")
    setup["container"] = about
    gpu, jax, sionna, dmrs = about.get("gpu", {}), about.get("jax", {}), about.get("sionna", {}), about.get("dmrs", {})
    platform = tool.jax_platform(ctx, about)
    setup["platform"] = ctx["platform"] = platform
    asked = ", ".join((jax.get("operations") or {}).get("cpu") or {}) or "none"
    for other in records.PLATFORMS:
        if platform is not None and other != platform and other not in (jax.get("platforms") or []) \
                and records.PLATFORMS.index(other) < records.PLATFORMS.index(platform):
            grader.note(name, f"on the platform {other} of JAX, {gpu.get('name')} (compute capability "
                              f"{gpu.get('compute_capability')}), these operations of the trainer do not pass: "
                              f"{tool.operations_said(about, other)}")
    grader.check(name, "jax", platform is not None,
                 f"JAX {jax.get('version')} passes every operation that the trainer asks of it on the platform {platform} "
                 f"of this host ({(jax.get('devices') or {}).get(platform)}), each in a process of its own and within "
                 f"{jax.get('tolerance')} of NumPy: {asked}. By the rule of the study the fits and the predictions of this "
                 "host are made on it, and the approval names it"
                 if platform is not None else
                 "the operations of the trainer pass on no platform of JAX on this host. "
                 + " ".join(f"On {other}: {tool.operations_said(about, other)}." for other in records.PLATFORMS))
    grader.check(name, "generator", bool(sionna.get("found")),
                 f"the generator of the pin finds Sionna {sionna.get('version')}, in a process of its own"
                 if sionna.get("found") else f"the environment of the pin holds no Sionna: {sionna.get('problem')}")
    route, handed = tool.dmrs_route(ctx, about)
    setup["route"] = route
    if dmrs.get("answered"):
        grader.check(name, "dmrs", True, f"the DM-RS plugin of the pin answers the one call that the trainer makes of it, "
                                         f"dmrs_3276 of {dmrs.get('call')}, on this GPU: the route plugin")
        if half == "rows":
            made = tool.form_dmrs(ctx, out / "logs" / "dmrs.log")
            grader.note(name, f"the two tensors of that call are kept in {fr.shown(ctx['probe_root'] / 'dmrs')} "
                              f"({made['files']}), for a host whose GPU the TensorRT of the pin builds no engine for")
    else:
        said = "; ".join(dmrs.get("tensorrt") or []) or dmrs.get("problem")
        grader.note(name, f"the DM-RS plugin of the pin does not answer the call of the trainer on this GPU. TensorRT "
                          f"said: {said}. The wrappers of the plugins of the pin compute outside a lowered engine by "
                          "building a TensorRT engine of one layer, and the trainer makes one such call")
        grader.check(name, "dmrs", route == "handed_over",
                     f"the two tensors of that call, formed by the same plugin where it answers and held by hash, are in "
                     f"{fr.shown(handed)}: the route handed_over, which the approval of the cost names"
                     if route == "handed_over" else
                     f"{fr.shown(handed)} holds no DM-RS that was handed over. On the Spark: python "
                     "scripts/trained_filter.py dmrs, then bring that directory here")
    if half == "rows":
        # The tests of the pin are run on a build once, by the command verify of the accepted tool, and read here.
        proof = fr.proven(fw, fr.describe_container(fw, out / "logs" / "container.log"))
        grader.note(name, ("" if proof["ok"] else "not graded by a quick check: ") + proof["states"])
    return not grader.failed(name)


def run_probe(setup, grader):
    name, ctx, out = "probe", setup["ctx"], setup["out"]
    study = ctx["study"]
    record = tool.run_probe(ctx, out / "logs", say=lambda text: None)
    setup["probe"] = record
    made = record["fit"]
    losses = made["history"]["train_loss"] + made["history"]["val_loss"]
    grader.check(name, "fit", all(math.isfinite(value) for value in losses) and len(losses) == 2 * made["epochs"],
                 f"the fit of the probe, the configuration of the tutorial of the pin under the seed {made['seed']}, on "
                 f"{record['channels']['counts']['train']} training channels"
                 + (" that this host generated" if record["channels"]["generated_here"] else
                    f" that {record['channels']['from_host']} generated, read by hash")
                 + f": {made['epochs']} epochs and {made['steps']} steps in {made['seconds']:.0f} s on "
                 f"{made['gpu'].get('name')} by JAX on the platform {record['jax']['platform']}, the DM-RS of the trainer by "
                 f"the route {record['dmrs']['route']}; validation "
                 "loss by epoch " + ", ".join(f"{value:.5f}" for value in made["history"]["val_loss"])
                 + f"; the model of the trainer is that of epoch {made['best_epoch']}")
    for index, size in enumerate(record["sizes"]):
        trainer, generator = size["trainer"], size["generator"]
        grader.note(name, f"size {index + 1}: the trainer on {trainer['channels']} channels, {trainer['epochs']} epochs of "
                          + ", ".join(f"{value:.0f}" for value in trainer["epoch_seconds"]) + " s, peak memory "
                          + gib(trainer["peak_bytes"])
                          + ("" if generator is None else f"; the generator, {generator['channels']} channels in "
                             f"{generator['seconds']:.0f} s, peak memory {gib(generator['peak_bytes'])}"))
    other = tool.other_probe(ctx)
    if other is None and record["channels"]["from_host"] is not None:
        other = (tool.read_json(ctx["probe_root"] / record["channels"]["from_host"] / tool.PROBE_RECORD), None)
    if other is None:
        grader.note(name, f"no other host has left its probe below {fr.shown(ctx['probe_root'])} yet: the loss of this fit "
                          "is held against that of the other host by the quick check of the host that fits second")
        return not grader.failed(name)
    found = tool.probe_parity(record, other[0], study["probe"]["loss_tolerance"])
    setup["parity"] = found
    first = ", ".join(f"{row['loss']} {row['here']:.5f} here and {row['there']:.5f} there" for row in found.get("first_epoch", []))
    grader.check(name, "two hosts", found["within"],
                 f"the fit of the probe on {found.get('hosts')}, by JAX on {record['jax']['platform']} here and on "
                 f"{(other[0].get('jax') or {}).get('platform')} there, on the same channels by hash and under one seed: the "
                 f"loss of every one of {found.get('epochs')} epochs lies within {found.get('tolerance')}, the largest "
                 f"difference {found.get('largest', float('nan')):.2e}; at the first epoch {first}; the two models "
                 + ("have the same bytes" if found.get("same_model") else "differ in their bytes, as two devices do")
                 if "problem" not in found else found["problem"])
    return not grader.failed(name)


def levels_said(level):
    """The levels of some entries in a few words: how many they are, and from where to where."""
    factor = level["factor"]
    if level["distinct"] == 1:
        return f"one factor of {factor['min']:.6g} on {level['entries']} entries"
    return (f"{level['distinct']} factors from {factor['min']:.6g} to {factor['max']:.6g} on {level['entries']} entries, "
            f"{level['spread_db']:.2f} dB apart")


def run_level(setup, grader):
    name, ctx, out = "level", setup["ctx"], setup["out"]
    study = ctx["study"]
    probe = setup.get("probe")
    bodies = []
    if probe is not None:
        bodies.append({"name": "probe_channels", "directory": str(ROOT / probe["channels"]["directory"]),
                       "count": study["probe"]["level"]["body_channels"], "snr_db": study["noise_levels_db"]})
    found = tool.inputs_check(ctx, out / "level", out / "logs" / "level.log", bodies=bodies)
    setup["level"] = found
    fr.write_json(out / "level.json", found)
    wanted = {f"{level:g}" for level in study["noise_levels_db"]}
    grader.check(name, "formed", found["compared"] > 0 and wanted <= set(found["by_noise_level"]),
                 f"the three inputs of the model on {found['compared']} validation opportunities of {study['set']}, formed "
                 "twice: by the trainer's own function on the stored channel at the level of the tap, with the noise "
                 "power that its entry holds on a resource element of the grid, and by the arithmetic of the wrapper of "
                 f"the pin on the replayed grid of the same opportunity; noise levels "
                 f"{sorted(found['by_noise_level'], key=float)} dB")
    grader.note(name, "by noise level: " + tool.inputs_said(found))
    beyond = [row for row in found["rows"] if not row["within"]]
    grader.check(name, "inputs", found["within"],
                 f"the two lie within the declared tolerance of the sixth point of the proof on every one of the "
                 f"{found['compared']} opportunities ({found['tolerance']}): an entry of the study is held to it after its "
                 "fit, under its gain" if found["within"] else
                 f"the two lie beyond the declared tolerance of the sixth point of the proof ({found['tolerance']}) on "
                 f"{len(beyond)} of {found['compared']} opportunities, first {beyond[0]['key']} at {beyond[0]['snr_db']:g} dB "
                 f"with {beyond[0]['apart']}: every entry would fail that point after its fit, so no cost is approved "
                 "on this run. Read the differences above for a convention, an axis or the level" if beyond else
                 "no opportunity was compared")
    for body, by_level in found["bodies_of_a_fit"].items():
        grader.note(name, f"beside them, the channels of a fit ({body}, generated by the pin) by the trainer's function: "
                    + "; ".join(f"{level} dB: total energy {item['total_energy_db']:.1f} dB, noise {item['noise_db']:.1f} dB "
                                f"on {item['channels']} channels" for level, item in sorted(by_level.items(), key=lambda kv: float(kv[0]))))
    sample = tool.site_sample(ctx, out / "level", out / "logs" / "site-sample.log")
    setup["site_sample"] = sample
    fr.write_json(out / "site_sample.json", sample)
    grader.check(name, "channels of the room", sample["agree"],
                 f"the channels of the first training and the first validation entry of {study['set']}, written as the "
                 f"fits read them ({sample['counts']['train']} and {sample['counts']['val']} channels, each at the level "
                 f"of the tap for its entry, {levels_said(sample['level'])}), are read back by the reader of the trainer "
                 "of the pin with the shape, the type and the power that were written: "
                 + "; ".join(f"{part} {item['read']['shape']} {item['read']['dtype']}" for part, item in sample["parts"].items())
                 if sample["agree"] else f"the reader of the trainer does not read what was written: {sample['parts']}")
    # The first entries are not the set: a fit reads every training and validation entry, each at its own level.
    whole = sample.get("set_levels") or {"found": None, "problem": "the levels of the set were not formed"}
    found = whole["found"]
    grader.check(name, "levels of the set", found is not None,
                 f"every entry that a fit on {study['set']} reads gives the level at which the tap presents it, from its "
                 f"manifest: {found['counts']['train']} training and {found['counts']['val']} validation entries, "
                 f"{levels_said(found['level'])}. A channel is written at the level of its own entry"
                 if found is not None else
                 f"an entry that a fit on {study['set']} reads gives no level, and the job of the fits would stop at it: "
                 f"{whole['problem']}")
    low, high = study["recipes"]["package"]["snr_db"]
    outside = [level for level in study["noise_levels_db"] if not low <= level <= high]
    grader.note(name, f"the recipe of the package is fitted at {low:g} to {high:g} dB: the noise level(s) {outside} dB of the "
                      "set lie outside the range of its fit, and its rows there say so" if outside else
                      f"every noise level of the set lies inside the {low:g} to {high:g} dB of the recipe of the package")
    return not grader.failed(name)


def decode_outcome(line):
    """What the decoder returned of one replayed opportunity through the engine and through the same function without
    lowering: {"engine", "reference", "agree", "states"}.

    The outcome is whether the original transport block came back, which is payload_equal of each
    side. Where both return it the two hold the same bytes, those of the block. Where neither
    does, what the decoder leaves is no block: its bytes follow the last bits of two estimates
    that agree within their tolerance, and they are compared by nothing.
    """
    mine = (line or {}).get("decode") or {}
    theirs = ((line or {}).get("reference") or {}).get("decode") or {}
    if "payload_equal" not in mine or "payload_equal" not in theirs:
        return {"engine": None, "reference": None, "agree": False,
                "states": "the replay left no decode of the engine and of the function without lowering to compare"}
    engine, reference = bool(mine["payload_equal"]), bool(theirs["payload_equal"])
    if engine and reference:
        states = ("the engine and the function without lowering both return the transport block of the unity vector: "
                  "the path holds from a fit on the host of the fits to a decode on the Spark")
    elif not engine and not reference:
        states = ("the engine and the function without lowering agree on the decode of the unity vector: neither returns "
                  "the transport block under this model. The path holds from a fit on the host of the fits to the "
                  "decoder of the Spark, and what this model leaves of a unity channel is stated below")
    else:
        states = (f"the engine {'returns' if engine else 'does not return'} the transport block of the unity vector and "
                  f"the function without lowering {'returns' if reference else 'does not return'} it: the two do not "
                  "decode alike")
    return {"engine": engine, "reference": reference, "agree": engine == reference, "states": states}


def probe_decode_note(line, outcome, hyper):
    """What the model of the probe leaves of the unity vector, in one line. Stated and never graded. hyper is what the
    replay recorded of the hyperparameters of the entry."""
    if outcome["engine"]:
        return ("under the model of the probe the transport block of the unity vector returned. Stated and not graded: "
                "the decode of an entry of the study is the third point of its proof")
    sinr = ((line or {}).get("post_eq") or {}).get("sinr_db") or []
    agreement = ((line or {}).get("reference") or {}).get("agreement") or {}
    filtered = (agreement.get("filtered") or {}).get("largest_reference")
    matched = (agreement.get("matched_filter") or {}).get("largest_reference")
    compensation = (hyper or {}).get("delay_compensation_samples")
    measured = []
    if sinr:
        measured.append("the SINR behind the equalizer is " + ", ".join(f"{value:.2f}" for value in sinr) + " dB")
    if filtered is not None and matched is not None:
        measured.append(f"the largest filtered estimate is {filtered:.3f} where that of the matched filter is {matched:.3f}")
    decode = (line or {}).get("decode") or {}
    flags = ""
    if decode.get("crc_ok"):
        # The CRC flag of the outer receiver of the pin was set on a block that is not the block. Stated as read.
        flags = (f". The outer receiver of the pin flags the CRC of this block as passed, with "
                 f"{decode.get('code_block_errors')} code blocks in error: its flags are no proof of a decode, and the "
                 "payload is")
    return ("under the model of the probe the transport block of the unity vector did NOT return"
            + (": " + " and ".join(measured) if measured else "") + flags
            + ". Stated and not graded: the model of the tutorial is fitted "
            + (f"with a delay compensation of {compensation:g} samples"
               if isinstance(compensation, (int, float)) and not isinstance(compensation, bool)
               else "with a delay compensation that the replay did not record")
            + ", and the window of the pin holds no delay below zero and rises from zero at its first tap, where a unity "
              "channel has its energy without a compensation. The recipes of the study compensate 50 samples. The "
              "decode of an entry of the study is the third point of its proof")


def run_entry(setup, grader):
    """The model of the probe of the other host, taken, made an entry, lowered and proven on one slot index."""
    name, ctx, out = "entry", setup["ctx"], setup["out"]
    study, fw = ctx["study"], ctx["fw"]
    other = tool.other_probe(ctx)
    if other is not None:
        record, source = other
    else:
        # Where the fits fall back to this host there is no probe of another one: the model of its own probe is the
        # entry, and the path that is shown is from a fit to a decode on one host.
        source = ctx["probe_root"] / ctx["host"]["name"]
        record = tool.read_json(source / tool.PROBE_RECORD) if (source / tool.PROBE_RECORD).is_file() else None
        if record is not None and not record["channels"]["generated_here"]:
            source = ctx["probe_root"] / record["channels"]["from_host"]
            record = tool.read_json(source / tool.PROBE_RECORD) if (source / tool.PROBE_RECORD).is_file() else None
        if record is not None:
            grader.note(name, f"no other host has left its probe below {fr.shown(ctx['probe_root'])}: the entry is the "
                              f"model that {record['host']['name']} fitted itself, as it is where the fits fall back")
    if record is None:
        return grader.check(name, "taken", False, f"no probe with its model is below {fr.shown(ctx['probe_root'])}: the "
                                                  "case probe of this run left none, and neither did the host of the fits")
    model = source / "fit" / "checkpoints"
    held = {item: fr.digest(model / item) for item in records.MODEL_FILES if (model / item).is_file()}
    grader.check(name, "taken", held == record["fit"]["model"]["files"],
                 f"the model of the probe that {record['host']['name']} fitted is here, both files with the hashes of its "
                 f"record: {held.get('model_params.flax', 'absent')[:16]} and {held.get('model_config.yaml', 'absent')[:16]}")
    if grader.failed(name):
        return False
    fit_record = tool.probe_entry(ctx, record)
    # The entry of the probe is no entry of the study: where an earlier quick check left the model of another probe
    # under its name, that entry and its engines are set aside, so that no engine of one model meets another.
    known = ctx["entry_area"] / records.PROBE
    if (known / "entry.json").is_file() and tool.read_json(known / "entry.json")["model"]["files"] != held:
        moved = tool.set_aside([known] + sorted((fw["engines"] / study["cell"]).glob(f"*-{records.PROBE}-s*")))
        grader.note(name, f"the entry of an earlier probe and its engines were set aside: {', '.join(moved)}")
    entry = tool.make_entry(ctx, records.PROBE, fit_record, model)
    slot = study["probe"]["entry_slot"]
    base = tool.accepted_driver()
    driver = tool.driver_setup(ctx, base, out / "entry", setup.get("stimuli"))
    floor_dir, floor = base.ensure_stimulus(driver, "unity_floor", driver.get("capture"))
    fr.lower(fw, floor_dir, records.PROBE, out / "logs" / "lower-probe.log", slots=[slot])
    counted = tool.engine_count(ctx, records.PROBE, [slot], fw["study"]["levels"]["tap"])[str(slot)]
    engines = [engine for engine in fr.engines_of(fw, study["cell"]) if engine.get("channel_filter") == records.PROBE
               and engine.get("slot") == slot]
    grader.check(name, "lowering", counted["recorded"] and bool(engines),
                 f"the tap with the entry {records.PROBE}, the model {entry['model']['files']['model_params.flax'][:16]}, "
                 f"lowers by the route of the pin for the slot index {slot} at builder level "
                 f"{fw['study']['levels']['tap']}"
                 + (f" in {engines[-1]['seconds']} s on {engines[-1]['gpu'].get('name')}" if engines else "")
                 + f", into {counted['engines']} TensorRT engine file(s): the runtime of the pin integrates one")
    target = out / "entry" / "replay"
    fr.replay_tool(fw, "replay", ["--stimulus", floor_dir, "--engines", fw["engines"], "--filter", records.PROBE,
                                  "--output", target, "--level", fw["study"]["levels"]["tap"], "--reference", "every",
                                  "--slot", slot], out / "logs" / "replay-probe.log",
                   fw["study"]["framework"]["timeouts_s"]["replay"], [floor_dir, fw["engines"], target.parent])
    lines = [json.loads(text) for text in (target / "replay.jsonl").read_text(encoding="ascii").splitlines() if text.strip()]
    tolerance = study["proof"]["tolerance"]["engine"]
    held, worst = base.engine_agreement(lines, tolerance)
    measured = base.measured_agreement(lines)
    grader.check(name, "engine and reference", held == len(lines) == 1 and not worst,
                 f"the engine against the same function without lowering on the unity vector of the slot index {slot}: "
                 + (f"every output within the declared tolerance {tolerance}" if not worst else f"beyond it: {worst[0]}")
                 + f". Largest difference by output: {base.measured_line(measured)}")
    line = lines[0] if lines else {}
    outcome = decode_outcome(line)
    grader.check(name, "decode", outcome["agree"], outcome["states"])
    summary = tool.read_json(target / "replay.json") if (target / "replay.json").is_file() else {}
    grader.note(name, probe_decode_note(line, outcome, (summary.get("channel_filter_config") or {}).get("hyperparameters")))
    setup["entry"] = {"entry": entry, "slot": slot, "engines": counted, "measured": measured,
                      "lower_seconds": engines[-1]["seconds"] if engines else None}
    return not grader.failed(name)


def run_unit(setup, grader):
    name, ctx = "unit", setup["ctx"]
    said = []
    try:
        found = addendum.plan(say=said.append, host=ctx["host"]["name"])
    except (addendum.AddendumError, cp.CampaignError, ws.WorkshopError) as error:
        return grader.check(name, "lists", False, f"the lists of the addendum are refused: {error}")
    grader.check(name, "lists", found["units"] >= 1,
                 f"{addendum.LISTS_FILE} passes the sealed checker of lists, and every step of its {found['units']} unit(s) "
                 f"resolves against the sealed stage tool and the kept jobs; {found['cells']} cells of the addendum under "
                 "the sealed checker of a cell and the label addendum")
    for line in said:
        if "kept job" in line or "link" in line or "launch would start" in line:
            grader.note(name, line.strip())
    refused = None
    try:
        addendum.require_frozen()
    except addendum.AddendumError as error:
        refused = str(error)
    if refused is not None:
        grader.check(name, "no launch before the freeze", True,
                     f"a launch of the unit on held-out entries is refused: {refused}")
    else:
        grader.note(name, "the record of the addendum is frozen and stands behind the seal of version 1: the unit is run "
                          "once, by I-20")
    entries = [fit["entry"] for fit in ctx["study"]["fits"]]
    lists = cp.load_json(ROOT / addendum.LISTS_FILE)
    wanted = ctx["study"]["unit"]["id"]
    filters = [step["filters"] for unit in lists["units"] if unit["id"] == wanted for step in unit["steps"]
               if step.get("adapter") == "framework_replay"]
    grader.check(name, "entries", filters == [entries],
                 f"the unit {wanted} replays the entries of the study, {', '.join(entries)}, and no filter of version 1")
    return not grader.failed(name)


def kept_replay_rate(ctx):
    """The seconds of a grid under one filter that the collection of version 1 measured on this host, or None:
    the second figure of a cost, from an accepted run of the same tool (rule 16)."""
    root = ROOT / cp.RESULTS_ROOT / f"w{ctx['protocol']['version']}" / "hosts" / ctx["host"]["name"] / "units" \
        / "framework-100" / "job" / ctx["study"]["cell"] / "records"
    seconds = grids = 0.0
    for path in sorted(root.glob("*/capture.json")) if root.is_dir() else []:
        record = fr.read_json(path)
        filters = len(record.get("filters") or {}) or 1
        seconds += float(record["seconds"]["replay"])
        grids += float(record["opportunities"]) * filters
    return (seconds / grids, fr.shown(root)) if grids else (None, fr.shown(root))


def peak_of(probe):
    """count -> the larger measured peak, in bytes, of the generator and of the trainer of one probe at that count
    of channels. Each part is a line through its two sizes. A part that this host measured at one size alone, the
    generator where the first channels were those of another host, is a line through the origin: it overstates the
    peak where the process has a fixed part, and so the count that it allows is the smaller one."""
    lines = []
    for part in ("generator", "trainer"):
        points = [(size[part]["channels"], size[part]["peak_bytes"]) for size in probe["sizes"] if size.get(part)]
        if len(points) >= 2:
            lines.append(tool.line_through(points[0], points[-1]))
        elif points:
            lines.append((points[0][1] / points[0][0], 0.0))
    return lambda count: max(slope * count + offset for slope, offset in lines)


def run_cost(setup, grader):
    name, ctx, out = "cost", setup["ctx"], setup["out"]
    study, mine = ctx["study"], setup.get("probe")
    if mine is None:
        return grader.check(name, "written", False, "the probe of this host did not end: there is no rate to scale")
    hosts = {}
    probes = {ctx["host"]["protocol_host"]: mine}
    other = tool.other_probe(ctx)
    if other is None and mine["channels"]["from_host"]:
        other = (tool.read_json(ctx["probe_root"] / mine["channels"]["from_host"] / tool.PROBE_RECORD), None)
    if other is not None:
        probes[other[0]["host"]["protocol_host"]] = other[0]
    fallback = study["hosts"]["fallback"]
    count = None
    for role, probe in probes.items():
        if role == study["hosts"]["fits"]:
            hosts[role] = tool.host_cost(study, probe)
            continue
        free = tool.free_memory_bytes() if role == ctx["host"]["protocol_host"] else None
        if free:
            peak = peak_of(probe)
            try:
                count = records.fallback_count(lambda channels: peak(channels + tool.TEST_CHANNELS), free,
                                               fallback["memory_share"], fallback["package_channels_at_most"])
            except records.FilterRecordError as error:
                grader.note(name, f"the {role} holds no body of the package under its bound of memory: {error}")
        hosts[role] = tool.host_cost(study, probe, count or fallback["package_channels_at_most"])
        hosts[role]["fallback"] = {"package_channels": count, "free_memory_bytes": free, "rule": fallback["rule"],
                                   "peak_bytes_at_that_count": None if count is None else
                                   int(peak_of(probe)(count + tool.TEST_CHANNELS))}
    rate, where = kept_replay_rate(ctx)
    captures = None
    try:
        _, found = tool.kept_captures(ctx)
        captures = {"captures": len(found), "opportunities": sum(int(item[0].get("opportunities") or 0) for item in found)}
    except (tool.JobError, fr.JobError, OSError):
        pass
    entries = len(study["fits"])
    rows = {"entries": entries, "validation": captures, "seconds_per_grid_and_filter": rate, "measured_by": where,
            "hours": None if rate is None or captures is None else rate * captures["opportunities"] * entries / 3600,
            "lower_seconds_per_engine": (setup.get("entry") or {}).get("lower_seconds"),
            "basis": "the replay of the three filters of version 1 in the collection on this host, as its unit recorded "
                     "it, scaled by the validation opportunities and the entries: an accepted run of the same tool"}
    cost = {"schema": tool.COST_SCHEMA, "index": INDEX, "label": records.LABEL, "plan_sha256": ctx["plan"]["sha256"],
            "written_by": {"host": ctx["host"], "run": out.parent.name, "utc": fr.utc_now()}, "hosts": hosts, "rows": rows,
            "fallback_package_channels": count, "parity": setup.get("parity"),
            "level_within_declared_tolerance": (setup.get("level") or {}).get("within"),
            "states": "what the job of I-18 costs, measured by the quick check on each host. An estimate of a quick job is "
                      "no figure of the job (rule 29): the fits are stated one behind the other, and a second attempt of "
                      "a fit that has not converged is counted apart"}
    fr.write_json(out / "cost.json", cost)
    setup["cost"] = cost
    grader.check(name, "written", True, f"cost.json states the cost of the job for the plan {ctx['plan']['sha256'][:16]}, "
                                        f"from the probes of {sorted(hosts)}")
    for role, item in sorted(hosts.items()):
        said = "; ".join(f"{fit} {hours(found['hours'])} at {found['epochs']} epochs on {found['channels']} channels, peak "
                         f"{gib(found['peak_bytes'])}" for fit, found in item["fits"].items())
        grader.note(name, f"the fits on the {role} ({item['host']['name']}, {item['gpu']}, JAX on "
                          f"{item['jax_platform']}), one behind the other: "
                          f"{hours(item['hours']['fits_one_behind_the_other'])}, and "
                          f"{hours(item['hours']['with_every_fit_made_once_more'])} where every fit is made once more with "
                          f"twice the epochs; the generator {hours(item['hours']['generator'])}"
                          + (f" at a peak of {gib(item['generator']['peak_bytes'])}" if item["generator"] else "")
                          + f". {said}. Measured by one process at a time on a quick job of two sizes")
        if item.get("fallback"):
            grader.note(name, f"where the fits fall back to the {role}: {item['fallback']['package_channels']} channels of "
                              f"the package under {fallback['memory_share']:g} of {gib(item['fallback']['free_memory_bytes'])} "
                              "that are free")
    grader.note(name, f"the validation rows on the Spark: {hours(rows['hours'])} for {entries} entries on "
                      f"{(captures or {}).get('opportunities')} opportunities of {(captures or {}).get('captures')} captures, "
                      f"at the {rate if rate is None else round(rate, 4)} s a grid and filter of the collection of version 1 "
                      f"({where})")
    if study["hosts"]["fits"] not in hosts:
        grader.note(name, f"the probe of the {study['hosts']['fits']} is not on this host: its cost is not in this record. "
                          "The approval of the cost is given on the record that holds both hosts")
    return not grader.failed(name)


# ---------------------------------------------------------------- cases of the gate
def run_fits(setup, grader):
    name, ctx = "fits", setup["ctx"]
    study = ctx["study"]
    try:
        tool.approval_of(ctx)
        fits, held = tool.taken(ctx)
    except (tool.JobError, records.FilterRecordError) as error:
        return grader.check(name, "taken", False, str(error))
    setup["fits"] = fits
    grader.check(name, "taken", len(fits) == len(study["fits"]),
                 f"{len(fits)} fits of {held['host']} are in {fr.shown(ctx['fits_dir'])}: {held['files']} files with the "
                 f"hashes of the list that the host wrote ({held['list_sha256'][:16]}), each record trained-filter/v1 under "
                 "its checker and the study")
    for entry, record in fits.items():
        stated = "converged" if record["converged"]["converged"] else \
            "did NOT converge by the rule of the study after its attempts, and is stated as that"
        grader.note(name, f"{record['fit']} ({entry}): the recipe {record['recipe']} on {record['host']['name']}, "
                          f"{record['channels']['counts']['train']} training channels, {record['epochs']} epochs and "
                          f"{record['steps']} steps in {record['seconds']['fit'] / 3600:.2f} h, the model of epoch "
                          f"{record['model_epoch']} at a validation loss of {record['model'].get('best_validation_loss')}, "
                          f"by JAX on {record['host']['jax']['platform']}; "
                          f"{stated}; gain {record['gain']['value']:.4f}; the DM-RS of the trainer by the route "
                          f"{record['dmrs']['route']}; differs from the file of the package in "
                          f"{sorted(record['config']['differs'])}")
    least = study["recipes"]["package"]["steps"]
    grader.check(name, "steps", all(record["steps"] >= least for record in fits.values()),
                 f"every fit made at least the {least} steps of the optimizer of the recipe of the package")
    probes = {path.parent.name: tool.read_json(path) for path in sorted(ctx["probe_root"].glob(f"*/{tool.PROBE_RECORD}"))}
    hosts = sorted({record["host"]["name"] for record in fits.values()} | {ctx["host"]["name"]})
    if len(hosts) > 1:
        have = [probes.get(host) for host in hosts]
        if all(have):
            found = tool.probe_parity(have[0], have[1], study["probe"]["loss_tolerance"])
            grader.check(name, "a fit there is a fit here", found["within"],
                         f"the fit of the probe on {hosts}, on the same channels and under one seed: the loss of every "
                         f"epoch within {study['probe']['loss_tolerance']}, largest difference {found.get('largest')}")
        else:
            grader.check(name, "a fit there is a fit here", False,
                         f"the fits were made on another host, and {fr.shown(ctx['probe_root'])} does not hold the probe "
                         f"of both of {hosts}")
    return not grader.failed(name)


def read_run(setup):
    ctx = setup["ctx"]
    path = ctx["job_dir"] / "filter_run.json"
    if "run" not in setup:
        if not path.is_file():
            raise tool.JobError(f"{fr.shown(path)} is absent: the half of the job on the Spark has not ended. python "
                                "scripts/trained_filter.py run")
        run = tool.read_json(path)
        if run.get("sha256") != records.sha256_of({key: value for key, value in run.items() if key != "sha256"}):
            raise tool.JobError(f"{fr.shown(path)} does not have the hash it names")
        setup["run"] = run
    return setup["run"]


def run_proof(setup, grader):
    name, ctx = "proof", setup["ctx"]
    study = ctx["study"]
    try:
        run = read_run(setup)
    except tool.JobError as error:
        return grader.check(name, "record", False, str(error))
    proofs, passed = run["proof"], run["entries_with_a_row"]
    grader.check(name, "every entry", sorted(proofs) == sorted(fit["entry"] for fit in study["fits"]),
                 f"the record holds the proof of every entry of the study, on the slot indices {study['proof']['slots']}: "
                 f"{', '.join(sorted(proofs))}")
    for entry, proof in sorted(proofs.items()):
        said = "; ".join(f"{key} {'passed' if item.get('passed') else 'FAILED'}" for key, item in proof["points"].items())
        grader.note(name, f"{entry}: {said}" + ("" if proof["passed"] else f". It has no row: {', '.join(proof['failed'])}"))
        lowering = proof["points"].get("lowering") or {}
        counts = sorted({item["engines"] for item in (lowering.get("engines") or {}).values()})
        measured = (proof["points"].get("engine_and_reference") or {}).get("measured")
        grader.note(name, f"{entry}: a lowering went into {counts} TensorRT engine file(s) by slot index; engine against "
                          f"reference {measured}")
    grader.check(name, "functional", bool(passed),
                 f"{len(passed)} of {len(proofs)} entries passed every point of their proof, under the label functional: "
                 f"{', '.join(passed) or 'none'}")
    engines = run["engines"]
    grader.check(name, "engines", all(records._hash(digest) for engine in engines for digest in engine["files"].values())
                 and bool(engines),
                 f"{len(engines)} engines of the entries by hash, lowered on "
                 f"{sorted({str(engine['gpu'].get('name')) for engine in engines})}")
    return not grader.failed(name)


def run_rows(setup, grader):
    name = "rows"
    try:
        run = read_run(setup)
    except tool.JobError as error:
        return grader.check(name, "record", False, str(error))
    problems = []
    for row in run["rows"]:
        try:
            records.check_row(row)
            records.check_point(row["point"], row["channel_filter"])
        except records.FilterRecordError as error:
            problems.append(str(error))
    grader.check(name, "checker", not problems and bool(run["rows"]),
                 f"{len(run['rows'])} rows on validation windows of {len(run['captures'])} captures, each under the label "
                 "addendum, with its trained configuration by the hashes of its model, its gain and the host of its fit, "
                 "and a point of its own frozen on the validation negatives of the same filter"
                 if not problems else problems[0])
    for row in run["rows"]:
        first, own = row["at_version_1"], row["at_own_point"]
        grader.note(name, f"{row['channel_filter']} {row['artifact']['seed']}: "
                    + ("" if first is None else f"at the threshold of version 1, {first['target_present']['detected']} of "
                       f"{first['target_present']['of']} detected and {first['target_absent']['alerts']} of "
                       f"{first['target_absent']['of']} alerts; ")
                    + f"at the point of its own, {own['target_present']['detected']} of {own['target_present']['of']} and "
                    f"{own['target_absent']['alerts']} of {own['target_absent']['of']}; area under the curve "
                    f"{row['area_under_curve']}. Stated and no condition")
    for entry, by in sorted(run["radio"].items()):
        grader.note(name, f"{entry}, the radio by noise level: " + "; ".join(
            f"{level}: {item['decoded']} of {item['grids']} decoded, SINR behind the equalizer "
            f"{item['post_eq_sinr_db_mean']}" for level, item in sorted(by.items())))
    beside = run.get("version_1_beside")
    if beside:
        for entry, by in sorted(beside["radio"].items()):
            grader.note(name, f"beside them, {entry} of version 1 as its dataset holds it: " + "; ".join(
                f"{level}: {item['decoded']} of {item['grids']} decoded, SINR {item['post_eq_sinr_db_mean']}"
                for level, item in sorted(by.items())))
    else:
        grader.note(name, "the records of the collection of version 1 are not on this host: the three filters are set "
                          "beside the entries by the reduction of I-20, from the dataset by its index")
    return not grader.failed(name)


def run_timed(setup, grader):
    name = "timed"
    try:
        pair = read_run(setup)["timed_pair"]
    except tool.JobError as error:
        return grader.check(name, "record", False, str(error))
    if pair.get("status") != "executed":
        grader.note(name, f"the timed pair is a {pair.get('status')} cell: {pair.get('reason')}. The step is accepted on "
                          "its untimed part")
        return True
    refusal = records.pair_refusal(pair)
    grader.check(name, "pair", refusal is None,
                 f"the default filter of the pin and the entry {pair['entry']} in one session, {pair['session']}, each with "
                 "engines of the kind module at builder level 5, in both execution modes" if refusal is None else refusal)
    for arm, item in pair["arms"].items():
        for row in item["rows"]:
            calls = row["calls"]
            grader.note(name, f"{arm} {row['mode']}: {calls['samples']} samples of {calls['calls']} calls, "
                              f"{calls['crc_failed']} with a failed CRC and no sample; service time p50 "
                              f"{calls['service_ns']['p50']} ns, p99 {calls['service_ns']['p99']} ns. The figure of a build "
                              "acceptance under call_timed beside tv_direct: no cell of a timed list, no slot timing of "
                              "the Framework, and read against no deadline")
    return not grader.failed(name)


def run_records(setup, grader):
    name, ctx = "records", setup["ctx"]
    try:
        run = read_run(setup)
    except tool.JobError as error:
        return grader.check(name, "record", False, str(error))
    grader.check(name, "record", run["schema"] == records.RUN_SCHEMA and run["label"] == records.LABEL
                 and run["plan_sha256"] == ctx["plan"]["sha256"],
                 f"filter_run.json ({run['sha256'][:16]}) is the record of the plan {ctx['plan']['sha256'][:16]} that the "
                 f"tree holds, under the label {records.LABEL}, with the commit {str(run['framework']['commit'])[:12]} of the "
                 "Framework")
    grader.check(name, "seal", str(run["protocol_seal"]).startswith(tool.SEAL_OF_VERSION_1),
                 f"the job ran under the seal of version 1, {str(run['protocol_seal'])[:16]}, and read validation captures "
                 "alone")
    job = tool.read_json(ctx["job_dir"] / "job.json")
    commit, _ = tool.git_state()
    if job.get("commit") != commit:
        grader.note(name, f"the job ran at the commit {str(job.get('commit'))[:12]}, and this gate runs at "
                          f"{str(commit)[:12]}: the plan binds the study and the inputs, and no code (rule 27)")
    if job.get("uncommitted"):
        grader.note(name, f"the job started on a tree that Git reported changes of: {job['uncommitted'][:4]}")
    cells = records.cell_ids([fit["entry"] for fit in ctx["study"]["fits"]])
    grader.check(name, "cells", {row["cell"] for row in run["rows"]} <= set(cells.values()),
                 f"every row names a cell of the addendum: {sorted({row['cell'] for row in run['rows']})}")
    return not grader.failed(name)


RUNNERS = {"seal": run_seal, "environment": run_environment, "probe": run_probe, "level": run_level, "entry": run_entry,
           "unit": run_unit, "cost": run_cost, "fits": run_fits, "proof": run_proof, "rows": run_rows, "timed": run_timed,
           "records": run_records}


def plan_only(config, args):
    ctx = tool.resolve(ROOT / config["study"], tool.host_profile(args.host) if args.host else None)
    tool.command_plan(ctx, args)
    found = addendum.plan(say=print, host=ctx["host"]["name"])
    half = half_of(ctx)
    print(f"  cases of the mode {config['mode']} on the {ctx['host']['protocol_host']}: "
          + ", ".join(CASES[(config["mode"], half)]))
    print(f"trained_filter: the plan resolves in the mode {config['mode']}: {found['units']} unit(s) of the addendum on "
          f"{found['cells']} cells; nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--host", help="the name of the host profile to read (default: the name of this host)")
    parser.add_argument("--station", help="USER@HOST:CHECKOUT of the host of the fits, for the commands of the plan")
    parser.add_argument("--stimuli", type=Path, help="where the stimuli are kept (default: that of the study of I-10)")
    parser.add_argument("--host-free", action="store_true",
                        help="outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan_only(config, args)
        ctx = tool.resolve(ROOT / config["study"], tool.host_profile(args.host) if args.host else None)
    except (ConfigError, tool.JobError, fr.JobError, records.FilterRecordError, addendum.AddendumError, cp.CampaignError,
            ws.WorkshopError, ValueError, OSError) as error:
        parser.exit(2, f"trained_filter: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "trained_filter: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"trained_filter: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, mode, half = Grader(), config["mode"], half_of(ctx)
    names = CASES[(mode, half)]
    setup = {"config": config, "out": out, "ctx": ctx, "half": half, "stimuli": args.stimuli}
    ran = {}
    launches = mode == "check"
    with fr.Host(out.parent.name, not args.host_free or not launches, out / "lock.log"):
        for case in names:
            before = len(grader.results)
            lacking = [other for other in NEEDS.get(case, ()) if not ran.get(other)]
            if lacking:
                grader.check(case, "blocked", False, f"the case {lacking[0]} did not pass: the case was not run")
                ran[case] = False
                continue
            try:
                passed = RUNNERS[case](setup, grader)
            except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
                (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
                grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
                passed = False
            if len(grader.results) == before and not passed:
                grader.check(case, "driver", False, "the case produced no check")
            ran[case] = bool(passed)
    failed = grader.failed()
    cases_passed = [case for case in names if not grader.failed(case)]
    complete = not failed
    if mode == "check":
        grader.note("next", "review cost.json, record the approval with python scripts/trained_filter.py approve, commit, "
                            "and start the job: the fits on their host, then python scripts/trained_filter.py run on the "
                            "Spark" if half == "rows" else
                            f"bring {fr.shown(ctx['probe_root'] / ctx['host']['name'])} to the Spark and run its quick check: "
                            "it holds this fit of the probe against its own and writes the cost of both hosts")
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "mode": mode, "half": half, "run_id": out.parent.name,
        "cases": len(names), "cases_passed": len(cases_passed), "cases_failed": len(names) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: a case of this host did not pass",
        "acceptance": "build accepted with the label functional: the trained filter of the pin is fitted, each fit is an "
                      "entry of the adapter by the hash of its model, and its rows are those of validation entries; "
                      "nothing is graded and no held-out entry was read" if mode == "gate" else
                      "no acceptance: the quick check measures what the job costs",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(names)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    fr.write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (ROOT / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    fr.write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "mode": mode, "half": half,
        "run_id": out.parent.name, "host": platform.node(),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": fr.digest(args.config)},
        "launched": "the container of the pinned Aerial Framework: the probe of the quick check" if launches else "nothing",
        "files": {path.name: fr.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"trained_filter: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
