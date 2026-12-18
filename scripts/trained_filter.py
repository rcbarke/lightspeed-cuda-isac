#!/usr/bin/env python3
"""The trained channel filter of the pinned Aerial Framework (implementation index I-18, selector trained_filter).

The fourth channel filter of the pin, ai_tukey_filter, needs a trained model, and the release
holds none. This tool fits it with the trainer of the pin, by two recipes, makes each fit an
entry of the adapter, proves each entry by a decode, and forms its rows on validation entries.
The Framework runs in its own container on the copy of the pinned tree (rule G7): this tool
starts that container and reads what it wrote. Nothing of the Framework is imported here.

    python scripts/trained_filter.py plan
        resolve the study, the pin, the two job directories and the commands that carry files between
        the two hosts. Launch nothing
    python scripts/trained_filter.py dmrs
        on the Spark, before the quick check of the station: the DM-RS of the one call that the trainer
        makes of the DM-RS plugin of the pin, as two files by hash, for a host whose GPU the TensorRT of
        the pin builds no engine for
    python scripts/trained_filter.py approve --by NAME --cost FILE --fits-host station --dmrs-route ROUTE
        record the approval of what the job costs, for the plan that the tree holds (rule 8)
    python scripts/trained_filter.py fits [--jobs N]
        on the host of the fits: the two bodies of channels, each fit with its record trained-filter/v1,
        the window that each model predicts on a fixed set of inputs, and the list of the files by hash,
        in results/runs/i18-fits-<plan hash>. A night
    python scripts/trained_filter.py take --source HOST:DIR
        on the Spark: the directory of the fits over SSH, without its channels, held to the list that
        the host of the fits wrote
    python scripts/trained_filter.py run
        on the Spark: the entries, their engines on every uplink slot index, the proof, the validation
        rows, the points and the timed pair, in results/runs/i18-filter-<plan hash>
    python scripts/trained_filter.py status

The job has two halves under one plan. Each stage has its record and none is run twice. A
stage on a GPU holds its host by rule G5. The study is an input of the plan hash and is not
edited once the job has run (rule 17), and the plan holds no status of the protocol (rule 59).
Neither half is started without the recorded approval of the plan that the tree holds. Nothing
here opens a held-out or a reserve entry, and nothing is graded.

This is a tool of the study and no shared tool of the demonstration. ASCII only.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as records  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import framework_replay as fr  # noqa: E402

RECORDS = "experiments/infocom_ws"
STUDY = ROOT / RECORDS / "addendum/filter/filter.json"
APPROVAL = ROOT / RECORDS / "addendum/filter/approval.json"
RUNS = ROOT / "results/runs"
SEAL_OF_VERSION_1 = "bbea9c4d8c3cad00"
PLAN_SCHEMA = "filter-plan/v1"
PROBE_SCHEMA = "filter-probe/v1"
COST_SCHEMA = "filter-cost/v1"
FITS_RECORD = "fits.json"
FILES_RECORD = "files.json"
PROBE_RECORD = "probe.json"
ENTRY_AREA = "out/isac_ws/filters"
ACCEPTED_DRIVER = "tests/integration/framework_pusch.py"
STAGES = ("take", "entries", "lower", "proof", "rows", "points", "timed", "record")
# The inputs on which the window of a model is predicted on both hosts: a fixed grid, written once by the host of
# the fits and read by the other host from the same file. Decays of the delay profile in samples, and levels in dB.
PREDICT_DECAYS = (4.0, 12.0, 40.0, 120.0, 360.0)
PREDICT_NOISE_DB = (-20.0, -5.0, 10.0)
PREDICT_ENERGY_DB = (35.0, 50.0, 65.0, 80.0)
# The channels that the generator of the pin writes beside train_total, as its file names them: test_total.
TEST_CHANNELS = 512


class JobError(RuntimeError):
    """The tool cannot do what was asked. The message says why, with the log where there is one."""


def say_line(text):
    print(text, flush=True)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise JobError(f"cannot read {fr.shown(path)}: {error}") from None


def write_once(path, value):
    path = Path(path)
    if path.exists():
        raise JobError(f"{fr.shown(path)} already exists. Evidence is never overwritten.")
    return fr.write_json(path, value)


def load_script(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_state(root=ROOT):
    """(commit, the lines that Git reports of the tree): a job that will be cited runs on a committed tree."""
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False,
                                timeout=30).stdout.strip() or None
        status = subprocess.run(["git", "-C", str(root), "status", "--short"], capture_output=True, text=True,
                                check=False, timeout=60).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return None, []
    return commit, status


# ---------------------------------------------------------------- the plan
def host_profile(name=None, root=ROOT):
    """The profile of this host: {"name", "protocol_host"}. A host without a profile is refused."""
    name = name or platform.node().split(".")[0]
    path = root / "configs/hosts" / f"{name}.json"
    if not path.is_file():
        raise JobError(f"this host, {name}, has no profile {fr.shown(path)}: the step runs on the Spark and on the station")
    return {"name": name, "protocol_host": read_json(path)["protocol_host"]}


def pin_file(ctx, key):
    """A file of the pin by the key of the study: (the path in the container, the path on this host)."""
    relative = ctx["study"]["pin"][key]
    local = ctx["fw"]["tree"] / relative
    if not local.is_file():
        local = ctx["fw"]["source"] / relative
    return f"{ctx['fw']['study']['framework']['mount']}/{relative}", local


def resolve(study_path=None, host=None):
    """Everything both halves need, by name and by path. Launches nothing and writes nothing."""
    study_path = Path(study_path or STUDY)
    study = records.load_study(study_path)
    fw = fr.resolve(ROOT / study["framework_study"])
    protocol = ws.Records(ROOT / RECORDS).protocol
    lists = cp.load_json(ROOT / RECORDS / cp.LISTS_FILE)
    kept = lists["kept"][study["rows"]["kept"]]
    files = {}
    for key in ("trainer", "trainer_config", "generator_config", "tutorial_trainer_config", "tutorial_generator_config"):
        relative = study["pin"][key]
        local = fw["source"] / relative if (fw["source"] / relative).is_file() else fw["tree"] / relative
        files[relative] = fr.digest(local) if local.is_file() else None
    plan = {"schema": PLAN_SCHEMA, "index": records.INDEX, "label": records.LABEL,
            "study": {"path": fr.shown(study_path), "sha256": fr.digest(study_path)},
            "framework_study": {"path": study["framework_study"], "sha256": fr.digest(ROOT / study["framework_study"])},
            "pin": {"name": fw["lock"]["name"], "commit": fw["lock"]["commit"], "files": files},
            "protocol": {"protocol": protocol["protocol"], "version": protocol["version"]},
            "set": {"id": study["set"], "manifest_sha256": protocol["sets"][study["set"]]["sha256"]},
            "kept": {study["rows"]["kept"]: {"directory": kept["directory"], "index": kept["index"]}}}
    plan["sha256"] = records.sha256_of(plan)
    probe_id = records.sha256_of({"pin": plan["pin"], "probe": study["probe"], "dmrs": study["dmrs"]["call"]})[:16]
    return {"study": study, "study_path": study_path, "fw": fw, "plan": plan, "protocol": protocol, "lists": lists,
            "host": host or host_profile(), "fits_dir": RUNS / f"i18-fits-{plan['sha256'][:16]}",
            "job_dir": RUNS / f"i18-filter-{plan['sha256'][:16]}", "probe_root": RUNS / f"i18-probe-{probe_id}",
            "kept_dir": ROOT / kept["directory"], "set_dir": ROOT / "data/episodes" / study["set"],
            "entry_area": fw["tree"] / ENTRY_AREA}


def need_pin(ctx):
    """The files of the pin that the plan binds are on this host, or nothing is started: a plan that holds no hash
    of the trainer and of its files binds no fit."""
    missing = [name for name, digest in ctx["plan"]["pin"]["files"].items() if digest is None]
    if missing:
        raise JobError(f"the checkout of the pin on this host does not hold {', '.join(missing)}: fetch the pin and make "
                       "the environment first (make framework-env), so that the plan binds the trainer and its files by hash")


def seal_of(root=ROOT):
    """The seal of the protocol, formed again from the records of the tree by the function of the campaign."""
    directory = Path(root) / RECORDS
    return cp.check_frozen(ws.Records(directory).protocol, (directory / ws.CELLS_FILE).read_bytes())


def approval_of(ctx, path=None):
    """The recorded approval of the plan that the tree holds. Refused where there is none or the plan changed."""
    path = Path(path or APPROVAL)
    if not path.is_file():
        raise JobError(f"the cost of this job is not approved: {fr.shown(path)} is absent. Review cost.json of make "
                       "check-i18 and record the approval: python scripts/trained_filter.py approve --by NAME --cost FILE")
    try:
        return records.check_approval(read_json(path), ctx["plan"]["sha256"])
    except records.FilterRecordError as error:
        raise JobError(str(error)) from None


# ---------------------------------------------------------------- the container
# The commands of the container tool that compute with JAX, and so on the platform that the host was asked for.
PLATFORM_COMMANDS = ("generate", "fit", "predict", "features")


def fit_tool(ctx, command, arguments, log, timeout, mounts):
    """One command of the adapter's filter_fit.py in the container of the pin. Returns (status, last line).

    A command that computes with JAX is given the platform of this host, ctx["platform"], once a
    caller has asked the container for it. Without one it runs as the pin sets JAX, on the GPU.
    """
    settings = ctx["fw"]["study"]["framework"]
    chosen = ["--jax-platform", ctx["platform"]] if ctx.get("platform") and command in PLATFORM_COMMANDS else []
    words = [f"{settings['mount']}/{settings['python']}", f"{settings['adapter_mount']}/filter_fit.py", *chosen, command,
             *arguments]
    script = f"RAN_ENV_PYTHON_FILE={settings['mount']}/{settings['env_file']} " + shlex.join(str(word) for word in words)
    return fr.docker(ctx["fw"], script, log, timeout, mounts)


def need(status, last, log, what):
    if status != 0:
        raise JobError(fr.failure(what, status, last, log))


def tensorrt_lines(log, limit=4):
    """What TensorRT said in a log, in its own words: the lines of its logger that name an error."""
    try:
        text = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return []
    return [fr.printable(fr.plain(line), 300) for line in text if "[TRT]" in line and "[E]" in line][:limit]


def describe(ctx, log):
    """What the container answers before anything long is asked of it: JAX on the device, the DM-RS plugin on the
    call of the trainer, and Sionna for the generator."""
    call = ctx["study"]["dmrs"]["call"]
    status, last = fit_tool(ctx, "describe", ["--slot-number", call["slot_number"], "--n-dmrs-id", call["n_dmrs_id"],
                                              "--operations-tolerance",
                                              ctx["study"]["hosts"]["platform"]["relative_tolerance"]], log, 3600, [])
    need(status, last, log, "the description of the container")
    text = Path(log).read_text(errors="replace")
    try:
        made = json.JSONDecoder().raw_decode(text, text.index("\n{") + 1)[0]
    except ValueError:
        raise JobError(f"the container gave no description ({fr.shown(log)})") from None
    if not made["dmrs"]["answered"]:
        made["dmrs"]["tensorrt"] = tensorrt_lines(log)
    return made


def jax_platform(ctx, about):
    """The platform of JAX of this host, by the rule of the study: the first of its order on which every operation
    that the trainer asks of JAX passed in the container, or None."""
    passed = (about.get("jax") or {}).get("platforms") or []
    return next((name for name in ctx["study"]["hosts"]["platform"]["order"] if name in passed), None)


def operations_said(about, platform):
    """What did not pass on one platform, in the words of the container: 'dot_eager died SIGABRT (its line); ...'."""
    found = ((about.get("jax") or {}).get("operations") or {}).get(platform) or {}
    failed = [(name, item) for name, item in found.items() if item.get("result") != "ok"]
    if not found:
        return "the container named no operation"
    return "; ".join(f"{name} {item.get('result')}"
                     + (f", {item['largest_relative']:.3g} from NumPy" if item.get("result") == "wrong" else "")
                     + (f" ({fr.printable(item['error'], 260)})" if item.get("error") else "")
                     for name, item in failed) or "every operation passed"


def need_platform(ctx, about, log):
    """The platform of this host, set for every later command, or a refusal that says what JAX answered."""
    platform = jax_platform(ctx, about)
    if platform is None:
        raise JobError("the operations of the trainer pass on no platform of JAX on this host. "
                       + " ".join(f"On {name}: {operations_said(about, name)}." for name in records.PLATFORMS)
                       + f" ({fr.shown(log)}). A fit is made where JAX computes what the trainer asks of it")
    ctx["platform"] = platform
    return platform


def dmrs_route(ctx, about):
    """(route, directory or None) of the DM-RS of the trainer on this host, by what its plugin answered."""
    if (about.get("dmrs") or {}).get("answered"):
        return "plugin", None
    handed = ctx["probe_root"] / "dmrs"
    return ("handed_over", handed) if (handed / "dmrs.json").is_file() else (None, handed)


def form_dmrs(ctx, log):
    """On a host where the plugin answers: the two tensors of the call of the trainer, below the probe directory."""
    out = ctx["probe_root"] / "dmrs"
    if (out / "dmrs.json").is_file():
        return read_json(out / "dmrs.json")
    call = ctx["study"]["dmrs"]["call"]
    status, last = fit_tool(ctx, "dmrs", ["--slot-number", call["slot_number"], "--n-dmrs-id", call["n_dmrs_id"],
                                          "--output", out], log, 1800, [out.parent])
    need(status, last, log, "the DM-RS of the trainer's call by the plugin of the pin")
    return read_json(out / "dmrs.json")


def generate(ctx, base_key, overrides, seed, out, log, timeout=86400):
    """One body of generated channels, by the generator of the pin, into a new directory. Returns its record.

    A body that has its record is kept. A directory without one is what a generation that did
    not end left: no record names it and nothing reads it, so it is removed here, said in a
    line, and the generation starts again.
    """
    out = Path(out)
    if (out / "generate.json").is_file():
        return read_json(out / "generate.json")
    if out.exists():
        left = sum(item.stat().st_size for item in out.rglob("*") if item.is_file())
        shutil.rmtree(out)
        say_line(f"trained_filter: {fr.shown(out)} held {left / 2 ** 30:.1f} GiB of a generation that did not end, with "
                 "no record: removed, and the generation starts again")
    out.parent.mkdir(parents=True, exist_ok=True)
    request = out.parent / f"{out.name}-overrides.json"
    fr.write_json(request, overrides)
    status, last = fit_tool(ctx, "generate", ["--base", pin_file(ctx, base_key)[0], "--overrides", request, "--output", out,
                                              "--seed", seed], log, timeout, [out.parent])
    need(status, last, log, "the generator of the pin")
    return read_json(out / "generate.json")


def fit(ctx, base_key, overrides, out, log, dmrs=None, timeout=7 * 86400, mounts=()):
    """One fit by the trainer of the pin, into a new directory. Returns its record filter-fit/v1."""
    out = Path(out)
    if (out / "fit.json").is_file():
        return read_json(out / "fit.json")
    if out.exists():
        moved = out.with_name(f"{out.name}.interrupted-{int(time.time())}")
        out.rename(moved)
    out.parent.mkdir(parents=True, exist_ok=True)
    request = out.parent / f"{out.name}-overrides.json"
    fr.write_json(request, overrides)
    arguments = ["--base", pin_file(ctx, base_key)[0], "--overrides", request, "--output", out]
    if dmrs is not None:
        arguments += ["--dmrs", dmrs]
    status, last = fit_tool(ctx, "fit", arguments, log, timeout,
                            [out.parent, *mounts] + ([Path(dmrs)] if dmrs is not None else []))
    need(status, last, log, "the trainer of the pin")
    return read_json(out / "fit.json")


# ---------------------------------------------------------------- the probe of the quick check
def other_probe(ctx):
    """The probe that another host left below the probe directory, with its channels: (record, directory) or None."""
    for path in sorted(ctx["probe_root"].glob(f"*/{PROBE_RECORD}")) if ctx["probe_root"].is_dir() else []:
        if path.parent.name != ctx["host"]["name"]:
            record = read_json(path)
            if record.get("channels", {}).get("generated_here"):
                return record, path.parent
    return None


def held_channels(directory, files):
    """A directory of channels against the hashes that a record names of its files."""
    for name, item in sorted(files.items()):
        path = Path(directory) / name
        if not path.is_file() or fr.digest(path) != item["sha256"]:
            raise JobError(f"{fr.shown(path)} is absent or does not have the hash that the record of its host names: the "
                           "channels of the probe were not taken whole")


def run_probe(ctx, logs, say=say_line):
    """The fit of the probe on this host, with the generator and the trainer on a second size. Returns its record.

    The channels are those of the host that generated them: where another host left its probe
    below the probe directory, its channels are read by hash, so that the two fits are on the
    same channels and under one seed. Nothing of a probe is a row.
    """
    study, here = ctx["study"], ctx["probe_root"] / ctx["host"]["name"]
    need_pin(ctx)
    if (here / PROBE_RECORD).is_file():
        say(f"  probe: {fr.shown(here)} exists and is kept")
        return read_json(here / PROBE_RECORD)
    probe = study["probe"]
    about = describe(ctx, logs / "probe-describe.log")
    platform = need_platform(ctx, about, logs / "probe-describe.log")
    say(f"  probe: JAX on the platform {platform} of this host, by the rule of the study")
    route, handed = dmrs_route(ctx, about)
    if route is None:
        said = "; ".join(about["dmrs"].get("tensorrt") or []) or about["dmrs"].get("problem")
        raise JobError("the DM-RS plugin of the pin does not answer the call of the trainer on this host, and TensorRT "
                       f"said: {said}. The trainer makes that one call of a plugin. Form its two tensors where the plugin "
                       f"answers, python scripts/trained_filter.py dmrs on the Spark, and bring {fr.shown(handed)} here")
    other = other_probe(ctx)
    channels = here / "channels"
    if other is not None:
        record, directory = other
        held_channels(directory / "channels", record["channels"]["files"])
        channels, generated = directory / "channels", None
        say(f"  probe: the channels are those that {record['host']['name']} generated, read by hash")
    else:
        generated = generate(ctx, probe["base"]["generator"], {"prng_seed": probe["seed"]}, probe["seed"], channels,
                             logs / "probe-generate.log")
        say(f"  probe: {generated['counts']['train']} training channels generated in {generated['seconds']:.0f} s")
    made = fit(ctx, probe["base"]["trainer"], {"paths.dataset_dir": str(channels), "training.seed": probe["seed"]},
               here / "fit", logs / "probe-fit.log", handed if route == "handed_over" else None, mounts=[channels])
    if made["jax"].get("platform") != platform:
        raise JobError(f"the fit of the probe was made by JAX on {made['jax'].get('platform')}, and the platform of this "
                       f"host is {platform} ({fr.shown(logs / 'probe-fit.log')})")
    say(f"  probe: {made['epochs']} epochs in {made['seconds']:.0f} s by JAX on {platform}, validation loss "
        + ", ".join(f"{value:.5f}" for value in made["history"]["val_loss"]))
    second = probe["second_size"]
    larger = generate(ctx, probe["base"]["generator"], {"prng_seed": probe["seed"], "train_total": second["channels"]},
                      probe["seed"], here / "second" / "channels", logs / "second-generate.log")
    longer = fit(ctx, probe["base"]["trainer"], {"paths.dataset_dir": str(here / "second" / "channels"),
                                                  "training.seed": probe["seed"], "training.num_epochs": second["epochs"]},
                 here / "second" / "fit", logs / "second-fit.log", handed if route == "handed_over" else None)
    files = {name: {"sha256": fr.digest(channels / name), "bytes": (channels / name).stat().st_size}
             for name in records.CHANNEL_FILES + ("dataset_config.yaml",)}
    record = {"schema": PROBE_SCHEMA, "label": records.LABEL, "host": ctx["host"], "container": about,
              "jax": {"platform": platform, "devices": made["jax"].get("devices"),
                      "not_passed": {name: operations_said(about, name) for name in records.PLATFORMS
                                     if name not in about["jax"]["platforms"]}},
              "dmrs": {"route": route, "files": made["dmrs"].get("files"),
                       "plugin_answered": bool(about["dmrs"]["answered"]),
                       "said": about["dmrs"].get("tensorrt") or about["dmrs"].get("problem")},
              "channels": {"directory": fr.shown(channels), "files": files, "generated_here": generated is not None,
                           "from_host": None if other is None else other[0]["host"]["name"],
                           "counts": made["dataset"]["counts"]},
              "fit": made,
              "sizes": [size_of(generated, made, study), size_of(larger, longer, study)],
              "utc": fr.utc_now(),
              "states": "the configuration of the tutorial of the pin. The model of a probe is a row of nothing"}
    fr.write_json(here / PROBE_RECORD, record)
    return record


def size_of(generated, made, study):
    """What one size of the generator and of the trainer measured: the counts, the times and the peaks."""
    first = study["cost"]["steady_from_epoch"] - 1
    steady = made["epoch_seconds"][first:] or made["epoch_seconds"]
    return {"generator": None if generated is None else {
                "channels": generated["counts"]["generated"], "seconds": generated["seconds"],
                "peak_bytes": generated["memory"]["peak_bytes"]},
            "trainer": {"channels": made["dataset"]["counts"]["train"] + made["dataset"]["counts"]["val"],
                        "training": made["dataset"]["counts"]["train"], "epochs": made["epochs"],
                        "epoch_seconds": made["epoch_seconds"], "steady_epoch_seconds": sum(steady) / len(steady),
                        "steady_epochs": len(steady), "peak_bytes": made["memory"]["peak_bytes"]}}


def probe_parity(mine, theirs, tolerance):
    """The loss of every epoch of two fits of the probe, held to the declared tolerance.

    Returns {"within", "epochs", "largest", "first_step", "rows"}. A difference that is there at
    the first epoch is another input, and one that grows by epoch is the arithmetic of two
    devices: both are stated, and the tolerance holds every epoch.
    """
    rows, worst = [], 0.0
    for name in ("train_loss", "val_loss"):
        first, second = mine["fit"]["history"][name], theirs["fit"]["history"][name]
        if len(first) != len(second):
            return {"within": False, "problem": f"the two fits hold {len(first)} and {len(second)} epochs"}
        for epoch, (one, other) in enumerate(zip(first, second), 1):
            bound = tolerance["absolute"] + tolerance["relative"] * abs(other)
            apart = abs(one - other)
            rows.append({"loss": name, "epoch": epoch, "here": one, "there": other, "apart": apart,
                         "within": math.isfinite(apart) and apart <= bound})
            worst = max(worst, apart) if math.isfinite(apart) else float("inf")
    same = mine["channels"]["files"] == theirs["channels"]["files"]
    return {"within": same and all(row["within"] for row in rows), "same_channels": same, "epochs": len(rows) // 2,
            "largest": worst, "first_epoch": [row for row in rows if row["epoch"] == 1], "rows": rows,
            "tolerance": tolerance, "hosts": [mine["host"]["name"], theirs["host"]["name"]],
            "same_model": mine["fit"]["model"]["files"] == theirs["fit"]["model"]["files"]}


# ---------------------------------------------------------------- what the job costs
def line_through(first, second):
    """(slope, offset) of the line through two measured points (size, value)."""
    (x1, y1), (x2, y2) = first, second
    if x2 == x1:
        return 0.0, float(y2)
    slope = (y2 - y1) / (x2 - x1)
    return slope, y1 - slope * x1


def host_cost(study, probe, package_channels=None):
    """What the fits cost on the host of one probe, from its two sizes (rules 16 and 23).

    The rate of the trainer is taken where it is steady, behind its first epoch, and on two
    sizes: the seconds of an epoch as a line through the channels of the two sizes. The peak
    memory of the generator and of the trainer is a line through the same two sizes.
    """
    small, large = probe["sizes"]
    package = study["pin"]["package_recipe"]
    count = package_channels or package["channels"]
    made = {"host": probe["host"], "gpu": probe["fit"]["gpu"].get("name"), "dmrs_route": probe["dmrs"]["route"],
            "jax_platform": probe["jax"]["platform"],
            "measured": probe["sizes"], "fits": {}, "generator": None,
            "basis": "the seconds of an epoch behind the first and the peak memory, each as a line through two sizes "
                     "of the configuration of the tutorial of the pin, which has batches of 32 where the package has "
                     "64: an estimate from a quick job, measured by this host alone, one process at a time"}
    slope, offset = line_through((small["trainer"]["channels"], small["trainer"]["steady_epoch_seconds"]),
                                 (large["trainer"]["channels"], large["trainer"]["steady_epoch_seconds"]))
    memory = line_through((small["trainer"]["channels"], small["trainer"]["peak_bytes"]),
                          (large["trainer"]["channels"], large["trainer"]["peak_bytes"]))
    if small["generator"] and large["generator"]:
        rate = line_through((small["generator"]["channels"], small["generator"]["seconds"]),
                            (large["generator"]["channels"], large["generator"]["seconds"]))
        peak = line_through((small["generator"]["channels"], small["generator"]["peak_bytes"]),
                            (large["generator"]["channels"], large["generator"]["peak_bytes"]))
        whole = count + TEST_CHANNELS
        made["generator"] = {"channels": whole, "hours": max(rate[0] * whole + rate[1], 0.0) / 3600,
                             "peak_bytes": int(peak[0] * whole + peak[1]),
                             "seconds_per_channel": rate[0], "bytes_per_channel": peak[0]}
    training, validation = records.split_counts(count, package["validation_frac"])
    site = study["channels"]["site"]["counts"]
    for item in study["fits"]:
        recipe = study["recipes"][item["recipe"]]
        if item["recipe"] == "package":
            channels = training + validation
            epochs = recipe["epochs"] if count == package["channels"] else \
                records.epochs_for(recipe["steps"], training, package["batch"])
        else:
            channels, epochs = site["train"] + site["val"], recipe["epochs"]
        seconds = max(slope * channels + offset, 0.0) * epochs
        made["fits"][item["id"]] = {"recipe": item["recipe"], "channels": channels, "epochs": epochs,
                                    "hours": seconds / 3600, "peak_bytes": int(memory[0] * channels + memory[1])}
    hours = [item["hours"] for item in made["fits"].values()]
    again = study["convergence"]
    made["hours"] = {"fits_one_behind_the_other": sum(hours), "longest_fit": max(hours),
                     "with_every_fit_made_once_more": sum(hours) * (1 + again["again_factor"] * again["again_times"]),
                     "generator": (made["generator"] or {}).get("hours")}
    made["seconds_per_channel_of_an_epoch"] = slope
    return made


def free_memory_bytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


# ---------------------------------------------------------------- the half on the host of the fits
def package_channels(ctx, approval):
    """The count of the channels of the package on the host of the fits: that of the file, or the count that the
    approval names where the fits fell back to the Spark."""
    package = ctx["study"]["pin"]["package_recipe"]["channels"]
    if ctx["host"]["protocol_host"] == ctx["study"]["hosts"]["fits"]:
        return package
    count = (approval.get("cost") or {}).get("fallback_package_channels")
    if not records._count(count, 2) or count > ctx["study"]["hosts"]["fallback"]["package_channels_at_most"]:
        raise JobError("the fits fall back to this host, and the approval names no count of the channels of the package "
                       "that it holds: cost.json of make check-i18 on this host states it")
    return count


def predict_inputs(path, max_tau=1024):
    """The fixed inputs on which the window of a model is predicted on both hosts, written once."""
    import numpy as np

    path = Path(path)
    if path.is_file():
        return path
    places = np.arange(max_tau, dtype=np.float64)
    profiles, noise, energy = [], [], []
    for decay in PREDICT_DECAYS:
        profile = (1.0 - np.exp(-(places + 1.0) / decay)) / (1.0 - math.exp(-max_tau / decay))
        for level in PREDICT_NOISE_DB:
            for total in PREDICT_ENERGY_DB:
                profiles.append(profile)
                noise.append([level])
                energy.append([total])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as stream:
        np.savez(stream, cumulative_power=np.asarray(profiles, dtype=np.float32),
                 noise_db=np.asarray(noise, dtype=np.float32), energy_db=np.asarray(energy, dtype=np.float32))
    return path


def predict(ctx, model, inputs, output, log):
    """The window that one model predicts on the fixed inputs, in the container. Returns its record."""
    output = Path(output)
    if not output.is_file():
        status, last = fit_tool(ctx, "predict", ["--model", model, "--inputs", inputs, "--output", output], log, 1800,
                                [Path(model), Path(inputs).parent, output.parent])
        need(status, last, log, "the window of a model on the fixed inputs")
    return read_json(output)


def channels_of_generated(body, generated):
    """The record filter-channels/v1 of a body that the generator of the pin wrote."""
    return records.check_channels({
        "schema": records.CHANNELS_SCHEMA, "label": records.LABEL, "body": body, "kind": "generated",
        "counts": {"train": generated["counts"]["train"], "val": generated["counts"]["val"],
                   "test": generated["counts"]["test"]},
        "mean_power": generated["mean_power"], "files": generated["files"],
        "source": {"generator": "gen_ai_tukey_filter_cdl_training_dataset of the pin", "base": generated["base"],
                   "differs": generated["differs"], "seed": generated["seed"], "seeded": generated["seeded"]},
        "seconds": generated["seconds"], "memory": generated["memory"], "states": generated["states"]})


def fit_one(ctx, item, bodies, route, handed, logs, say):
    """One fit of the study, made once more with twice the epochs where it has not converged. Returns its record."""
    study, fits_dir = ctx["study"], ctx["fits_dir"]
    where = fits_dir / "fits" / item["id"]
    if (where / "trained_filter.json").is_file():
        return read_json(where / "trained_filter.json")
    recipe, rule = study["recipes"][item["recipe"]], study["convergence"]
    body = bodies[recipe["channels"]]
    dataset = fits_dir / "channels" / recipe["channels"]
    package = study["pin"]["package_recipe"]
    epochs = recipe["epochs"]
    if item["recipe"] == "package" and body["counts"]["train"] != recipe["training"]:
        epochs = records.epochs_for(recipe["steps"], body["counts"]["train"], package["batch"])
    attempts = []
    for number in range(1, rule["again_times"] + 2):
        overrides = dict(records.fit_overrides(study, item, epochs), **{"paths.dataset_dir": str(dataset)})
        made = fit(ctx, "trainer_config", overrides, where / f"attempt-{number}", logs / f"fit-{item['id']}-{number}.log",
                   handed if route == "handed_over" else None, mounts=[dataset])
        found, best, last = records.converged(made["history"]["val_loss"], rule["last_share"])
        attempts.append({"attempt": number, "epochs": made["epochs"], "steps": made["steps"], "best_epoch": best,
                         "converged": found, "first_epoch_of_the_last_share": last, "seconds": made["seconds"],
                         "directory": fr.shown(where / f"attempt-{number}")})
        say(f"  fit {item['id']} attempt {number}: {made['epochs']} epochs, the best validation loss "
            f"{made['best_val_loss']:.5f} at epoch {best}; " + ("converged" if found else "NOT converged: its best "
                                                                 f"epoch is among its last tenth, from epoch {last}"))
        if found:
            break
        epochs *= rule["again_factor"]
    final = Path(ROOT / attempts[-1]["directory"])
    made = read_json(final / "fit.json")
    found, best, _ = records.converged(made["history"]["val_loss"], rule["last_share"])
    if made["best_epoch"] != best:
        raise JobError(f"the trainer of the pin kept the model of epoch {made['best_epoch']} of the fit {item['id']}, and "
                       f"its validation loss is lowest at epoch {best}: the model of record is the trainer's own best")
    gain = {"value": 1.0, "formed_from": None}
    if body["kind"] == "generated":
        room = bodies["site"]
        gain = {"value": records.gain_of(room["mean_power"]["train"], body["mean_power"]["train"]),
                "formed_from": {"group": records.GAIN_GROUP, "set": room["source"]["set"],
                                "channels": room["counts"]["train"], "room_power": room["mean_power"]["train"],
                                "fit_power": body["mean_power"]["train"],
                                "level": room["source"]["level"]}}
    model = Path(made["model"]["directory"])
    record = records.sealed({
        "schema": records.RECORD_SCHEMA, "label": records.LABEL, "fit": item["id"], "entry": item["entry"],
        "recipe": item["recipe"], "pin": {"name": ctx["plan"]["pin"]["name"], "commit": ctx["plan"]["pin"]["commit"]},
        "config": {"package": study["pin"]["trainer_config"], "package_sha256": made["config"]["base_sha256"],
                   "fit_sha256": made["config"]["fit_sha256"], "differs": made["config"]["differs"]},
        "channels": {"body": recipe["channels"], "kind": body["kind"], "counts": body["counts"],
                     "mean_power": body["mean_power"], "files": body["files"], "source": body["source"]},
        "dmrs": made["dmrs"], "seeds": {"training": made["seed"], "validation_noise": made["seed"] + 1},
        "epochs": made["epochs"], "steps": made["steps"], "history": made["history"], "model_epoch": best,
        "converged": {"converged": found, "last_share": rule["last_share"], "rule": rule["rule"]},
        "attempts": attempts,
        "memory": {"peak_bytes": made["memory"]["peak_bytes"], "jax_memory_fraction": made["jax"]["memory_fraction"]},
        "seconds": {"fit": made["seconds"], "epochs": made["epoch_seconds"]},
        "host": dict(ctx["host"], gpu=made["gpu"], versions=made["versions"],
                     jax={"platform": made["jax"].get("platform"), "devices": made["jax"].get("devices")}),
        "model": {"files": made["model"]["files"], "parameters": made["parameters"],
                  "best_validation_loss": made["best_val_loss"]},
        "gain": gain, "trained_by": study["trained_by"]})
    records.check_record(record, None)
    target = fits_dir / "models" / item["entry"]
    target.mkdir(parents=True, exist_ok=True)
    for name in records.MODEL_FILES:
        shutil.copyfile(model / name, target / name)
        if fr.digest(target / name) != record["model"]["files"][name]:
            raise JobError(f"{name} of the fit {item['id']} changed while it was copied")
    fr.write_json(target / "trained_filter.json", record)
    fr.write_json(where / "trained_filter.json", record)
    return record


def rehearse_predict(ctx, fits_dir, logs, say):
    """The last stage of the job, asked of the model of the probe before the hours of the fits: the window that a
    model predicts on the fixed inputs, by the loader and the apply of the pin in the container of this host.

    The windows of the fits are predicted when every fit has ended. What would stop that stage
    then stops this one now, on a model of the same class that the quick check left on this
    host: a command of the container that ends with a status ends the job here, with its log.
    What the model of the probe predicts is stated and held to nothing. Where this host holds
    no model of a probe, nothing is rehearsed, and the line says so. A rehearsal that ended is
    read and not made again.
    """
    model = ctx["probe_root"] / ctx["host"]["name"] / "fit" / "checkpoints"
    if not all((model / name).is_file() for name in records.MODEL_FILES):
        say(f"trained_filter: {fr.shown(model)} holds no model of a probe of this host: the windows of the fits are "
            "predicted behind the fits, with no rehearsal before them")
        return None
    inputs = predict_inputs(fits_dir / "predict" / "inputs.npz")
    found = predict(ctx, model, inputs, fits_dir / "rehearsal" / "predict-probe.json", logs / "predict-rehearsal.log")
    windows = list(found.get("tau") or []) + list(found.get("alpha") or [])
    numbers = sum(isinstance(value, (int, float)) and math.isfinite(value) for value in windows)
    say(f"trained_filter: the last stage rehearsed on the model of the probe, before a fit is started: "
        f"{found.get('count')} windows by JAX on {(found.get('jax') or {}).get('platform')}, {numbers} of "
        f"{len(windows)} values of them numbers")
    return found


def continued(path, ctx, commit, changed):
    """A job that is started again: its record is of the plan that the tree holds, and where the tree is at another
    commit than the one it began or last continued on, the record says on which and when. The plan binds the study
    and the files of the pin, and not the code of this tool: a stage that ended is kept, and what follows it is made
    by the commit that the record names last."""
    job = read_json(path)
    if job["plan"]["sha256"] != ctx["plan"]["sha256"]:
        raise JobError(f"{fr.shown(path)} is of the plan {job['plan']['sha256'][:16]}, and the tree holds "
                       f"{ctx['plan']['sha256'][:16]}")
    last = (job.get("continued") or [{"commit": job.get("commit")}])[-1]["commit"]
    if commit != last:
        job.setdefault("continued", []).append({"commit": commit, "uncommitted": changed[:20], "utc": fr.utc_now()})
        fr.write_json(path, job)
        say_line(f"trained_filter: the job began on the commit {str(job.get('commit'))[:12]} and continues on "
                 f"{str(commit)[:12]}: its record says so, and every stage that ended is kept")
    return job


def command_fits(ctx, args):
    """The half of the job on the host of the fits: the channels, the fits, the windows and the list of the files."""
    from ocudu_cuda_isac.episodes import filter_channels as fc

    need_pin(ctx)
    approval, study, fits_dir = approval_of(ctx), ctx["study"], ctx["fits_dir"]
    if approval["fits_host"] != ctx["host"]["protocol_host"]:
        raise JobError(f"the approval names the {approval['fits_host']} as the host of the fits, and this is the "
                       f"{ctx['host']['protocol_host']}")
    commit, changed = git_state()
    if changed and not args.allow_uncommitted:
        raise JobError("a job that will be cited runs on a committed tree, and Git reports: " + "; ".join(changed[:6])
                       + ". Commit, or keep what is no part of the commit beside the checkout (rules 27 and 34)")
    if (fits_dir / FILES_RECORD).is_file():
        say_line(f"trained_filter: the fits are complete: {fr.shown(fits_dir / FILES_RECORD)}")
        return 0
    logs = fits_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = args.jobs or approval.get("jobs") or 1
    with fr.Host(fits_dir.name, args.host_held, logs / "lock.log"):
        if not (fits_dir / "job.json").is_file():
            fr.write_json(fits_dir / "job.json", {"schema": "filter-fits-job/v1", "plan": ctx["plan"], "host": ctx["host"],
                                                  "commit": commit, "uncommitted": changed[:20], "created_utc": fr.utc_now(),
                                                  "approval_sha256": approval["sha256"], "jobs": jobs})
        else:
            continued(fits_dir / "job.json", ctx, commit, changed)
        described = logs / f"describe-{int(time.time())}.log"
        about = describe(ctx, described)
        platform = need_platform(ctx, about, described)
        if platform != approval["jax_platform"]:
            raise JobError(f"the approval names the platform {approval['jax_platform']} of JAX for the fits, and on this "
                           f"host the rule of the study gives {platform}. On {approval['jax_platform']}: "
                           f"{operations_said(about, approval['jax_platform'])}. A changed platform is approved again")
        say_line(f"trained_filter: the fits by JAX on the platform {platform} of this host, as the approval names it")
        route, handed = dmrs_route(ctx, about)
        if route != approval["dmrs_route"]:
            raise JobError(f"the approval names the route {approval['dmrs_route']} for the DM-RS of the trainer, and on "
                           f"this host it is {route}: the plugin of the pin "
                           + ("answered" if about["dmrs"]["answered"] else "did not answer, and "
                              f"{fr.shown(ctx['probe_root'] / 'dmrs')} holds no DM-RS that was handed over")
                           + ". A changed route is approved again")
        fr.write_json(fits_dir / "describe.json", about)
        rehearse_predict(ctx, fits_dir, logs, say_line)
        count = package_channels(ctx, approval)
        package = study["channels"]["package"]
        overrides = dict(package["overrides"])
        if count != study["pin"]["package_recipe"]["channels"]:
            overrides["train_total"] = count
        say_line(f"trained_filter: the channels of the package, {count} by the generator of the pin")
        generated = generate(ctx, package["base"], overrides, package["seed"], fits_dir / "channels" / "package",
                             logs / "generate-package.log")
        bodies = {"package": channels_of_generated("package", generated)}
        fr.write_json(fits_dir / "channels" / "package" / fc.RECORD_FILE, bodies["package"])
        site = fits_dir / "channels" / "site"
        if not (site / fc.RECORD_FILE).is_file():
            say_line(f"trained_filter: the channels of the room, from {fr.shown(ctx['set_dir'])}, held to its manifest first")
            cp.check_set(ctx["set_dir"], ctx["plan"]["set"]["manifest_sha256"], study["set"])
            fc.write_site(ctx["set_dir"], ctx["protocol"], site, progress=lambda text: say_line(f"  channels {text}"))
        bodies["site"] = records.check_channels(read_json(site / fc.RECORD_FILE))
        if bodies["site"]["counts"] != study["channels"]["site"]["counts"]:
            raise JobError(f"the channels of the room are {bodies['site']['counts']}, and the study declares "
                           f"{study['channels']['site']['counts']}")
        say_line(f"trained_filter: {len(study['fits'])} fits, {jobs} side by side, on {about['gpu'].get('name')}; the "
                 f"DM-RS of the trainer by the route {route}")
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            made = list(pool.map(lambda item: fit_one(ctx, item, bodies, route, handed, logs, say_line), study["fits"]))
        inputs = predict_inputs(fits_dir / "predict" / "inputs.npz")
        for record in made:
            predict(ctx, fits_dir / "models" / record["entry"], inputs, fits_dir / "predict" / f"{record['entry']}.json",
                    logs / f"predict-{record['entry']}.log")
    names = [f"models/{record['entry']}/{name}" for record in made
             for name in records.MODEL_FILES + ("trained_filter.json",)]
    names += ["predict/inputs.npz"] + [f"predict/{record['entry']}.json" for record in made]
    names += [f"channels/{body}/{fc.RECORD_FILE}" for body in bodies] + ["describe.json", "job.json"]
    listed = records.files_record(fits_dir, ctx["host"]["name"], names)
    fr.write_json(fits_dir / FITS_RECORD, {
        "schema": "filter-fits/v1", "label": records.LABEL, "plan_sha256": ctx["plan"]["sha256"], "host": ctx["host"],
        "commit": commit, "jobs": jobs, "dmrs_route": route, "utc": fr.utc_now(),
        "fits": {record["fit"]: {"entry": record["entry"], "sha256": record["sha256"], "epochs": record["epochs"],
                                 "steps": record["steps"], "converged": record["converged"]["converged"],
                                 "model_epoch": record["model_epoch"], "seconds": record["seconds"]["fit"],
                                 "gain": record["gain"]["value"]} for record in made},
        "channels": {name: {"counts": body["counts"], "mean_power": body["mean_power"]} for name, body in bodies.items()}})
    fr.write_json(fits_dir / FILES_RECORD, listed)
    left = [record["fit"] for record in made if not record["converged"]["converged"]]
    say_line(f"trained_filter: {len(made)} fits with their records in {fr.shown(fits_dir)}; "
             + (f"not converged by the rule of the study and stated as that: {', '.join(left)}" if left else
                "every fit converged by the rule of the study")
             + f". The list of the files is {fr.shown(fits_dir / FILES_RECORD)}")
    return 0


# ---------------------------------------------------------------- the half on the Spark
TAKE_RULES = ("--include=/models/***", "--include=/predict/***", "--include=/channels/", "--include=/channels/*/",
              "--include=/channels/*/channels.json", "--include=/fits/", "--include=/fits/*/",
              "--include=/fits/*/trained_filter.json", "--include=/*.json", "--exclude=*")


def take_command(source, target):
    """The rsync that takes the directory of the fits without its channels and its checkpoints, as words."""
    return ["rsync", "-a", "--info=stats1", *TAKE_RULES, source.rstrip("/") + "/", str(target) + "/"]


def taken(ctx):
    """The fits that this host holds, each record under its checker, with the files held to the list of their host."""
    fits_dir, study = ctx["fits_dir"], ctx["study"]
    if not (fits_dir / FILES_RECORD).is_file():
        raise JobError(f"{fr.shown(fits_dir / FILES_RECORD)} is not on this host: the fits are taken first, python "
                       "scripts/trained_filter.py take --source HOST:DIR")
    listed = read_json(fits_dir / FILES_RECORD)
    held = records.check_taken(listed, fits_dir)
    made = {}
    for item in study["fits"]:
        path = fits_dir / "models" / item["entry"] / "trained_filter.json"
        record = records.check_record(read_json(path), study)
        if record["entry"] != item["entry"] or record["fit"] != item["id"]:
            raise JobError(f"{fr.shown(path)} is the record of the fit {record['fit']}, and not of {item['id']}")
        for name in records.MODEL_FILES:
            if listed["files"][f"models/{item['entry']}/{name}"]["sha256"] != record["model"]["files"][name]:
                raise JobError(f"{name} of the entry {item['entry']} is not the file that the record of its fit names")
        made[item["entry"]] = record
    return made, {"files": held, "host": listed["host"], "list_sha256": listed["sha256"]}


def make_entry(ctx, name, record, model_dir, supplied_by=None):
    """One entry of the adapter, below out/ of the copy of the pinned tree. An entry is one model: a directory that
    holds another one is refused."""
    where = ctx["entry_area"] / name
    entry = records.entry_record(name, record, record["sha256"], supplied_by)
    if (where / "entry.json").is_file():
        known = read_json(where / "entry.json")
        if known["model"]["files"] != entry["model"]["files"]:
            raise JobError(f"{fr.shown(where)} holds the entry of another model, "
                           f"{known['model']['files']['model_params.flax'][:16]}: an entry is one model, and an engine "
                           "of one model is refused for another")
        return known
    where.mkdir(parents=True, exist_ok=True)
    for item in records.MODEL_FILES:
        shutil.copyfile(Path(model_dir) / item, where / item)
        if fr.digest(where / item) != entry["model"]["files"][item]:
            raise JobError(f"{item} of the entry {name} does not have the hash of the record of its fit")
    fr.write_json(where / "trained_filter.json", record)
    fr.write_json(where / "entry.json", entry)
    return entry


def probe_entry(ctx, record):
    """The entry of the probe, from the fit of the probe of the host that the study names for the fits."""
    made = record["fit"]
    found, best, _ = records.converged(made["history"]["val_loss"], ctx["study"]["convergence"]["last_share"])
    fit_record = records.sealed({
        "schema": records.RECORD_SCHEMA, "label": records.LABEL, "fit": "probe", "entry": records.PROBE, "recipe": "probe",
        "pin": {"name": ctx["plan"]["pin"]["name"], "commit": ctx["plan"]["pin"]["commit"]},
        "config": {"package": ctx["study"]["pin"]["tutorial_trainer_config"], "package_sha256": made["config"]["base_sha256"],
                   "fit_sha256": made["config"]["fit_sha256"], "differs": made["config"]["differs"]},
        "channels": {"body": "probe", "kind": "generated", "counts": record["channels"]["counts"],
                     "files": record["channels"]["files"]},
        "dmrs": made["dmrs"], "seeds": {"training": made["seed"], "validation_noise": made["seed"] + 1},
        "epochs": made["epochs"], "steps": made["steps"], "history": made["history"], "model_epoch": best,
        "converged": {"converged": found, "last_share": ctx["study"]["convergence"]["last_share"]},
        "attempts": [], "memory": {"peak_bytes": made["memory"]["peak_bytes"]}, "seconds": {"fit": made["seconds"]},
        "host": dict(record["host"], gpu=made["gpu"], jax={"platform": made["jax"].get("platform"),
                                                              "devices": made["jax"].get("devices")}),
        "model": {"files": made["model"]["files"]},
        "gain": {"value": 1.0, "formed_from": None}, "trained_by": ctx["study"]["trained_by"]})
    return fit_record


def accepted_driver():
    """The accepted driver of step I-10, loaded as it is: its stimuli, its replay with the import, and its readers."""
    return load_script(ACCEPTED_DRIVER, "framework_pusch_accepted")


def driver_setup(ctx, base, out, stimuli_root=None):
    """The setup of the accepted driver for a directory of this job, with the kept replay of the pair where it is."""
    setup = {"config": {"limit": 0, "smoke_limit": ctx["fw"]["study"]["stimuli"]["smoke_set"].get("limit", 0)},
             "out": Path(out), "plan": ctx["fw"], "study": ctx["fw"]["study"], "reference": None,
             "stimuli": Path(stimuli_root) if stimuli_root else ctx["fw"]["stimuli"], "imports": {}, "pairs": []}
    try:
        capture, where = base.reference_capture(setup)
        setup.update(capture=capture, capture_dir=where)
    except Exception:  # noqa: BLE001 - a host without the kept replay reads its stimuli as copies, by hash
        setup["capture"] = None
    return setup


def engine_count(ctx, name, slots, level=0, kind="tap"):
    """Into how many engines the lowering of one entry went, by slot index: the TensorRT engine files of each."""
    cell, made = ctx["fw"]["study"]["cell"], {}
    for slot in slots:
        directory = ctx["fw"]["engines"] / cell / f"{kind}-{name}-s{slot:02d}-l{level}"
        made[str(slot)] = {"directory": fr.shown(directory), "recorded": (directory / "engine.json").is_file(),
                           "engines": len(list(directory.glob("*.trtengine"))) if directory.is_dir() else 0}
    return made


def kept_captures(ctx):
    """The validation captures of the kept job of I-06 at the cell of the study, as (record, directory) pairs."""
    cell_dir = ctx["kept_dir"] / ctx["study"]["cell"]
    if not (cell_dir / "replay.json").is_file():
        raise JobError(f"the kept job of I-06 is not on this host: {fr.shown(cell_dir / 'replay.json')}")
    found = read_json(cell_dir / "replay.json")["captures"]
    chosen = records.captures_of(found)
    for capture in chosen:
        refusal = records.capture_refusal(capture)
        if refusal:
            raise JobError(refusal)
    return cell_dir, [(capture, cell_dir / "records" / capture["name"]) for capture in chosen]


def open_capture(directory):
    from ocudu_cuda_isac.episodes import framework_pusch as importer
    from ocudu_cuda_isac.episodes import presence_head

    directory = Path(directory)
    role = read_json(directory / "capture.json")["role"]
    refusal = records.capture_refusal({"name": directory.name, "role": role})
    if refusal:
        raise JobError(refusal)
    return importer.Capture(directory / presence_head.PLAN, directory / "consumer-o2", directory / "consumer-o3",
                            directory / presence_head.CHANNEL_PLAN)


def level_inputs(ctx, out, per_level):
    """A few validation opportunities of each noise level, as a stimulus and as stored channels at the level of the
    tap: (stimulus directory, [{"key", "sequence", "file", "snr_db", "noise_power", ...}]).

    The opportunities are those of the first validation captures of the kept job of I-06. The
    stimulus is the grid of each as the receiver stores it, by the exporter of I-10, and the
    stored channel is that of the same member and opportunity in the axes of the trainer. Each
    names the noise level of its set and the noise power that its entry holds on a resource
    element of the grid: the trainer names a level against another power than a set does, so it
    is asked for the level of its own definition that adds this power (proof.inputs_noise).
    """
    import numpy as np
    from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli
    from ocudu_cuda_isac.episodes import episode as episodes
    from ocudu_cuda_isac.episodes import filter_channels as fc

    out = Path(out)
    _, captures = kept_captures(ctx)
    names = {name: case for case, name in episodes.FILES.items() if case in episodes.CASES}
    taken_by_level, chosen, plan = {}, [], None
    for _, directory in captures:
        capture = open_capture(directory)
        plan = capture.channel
        owner = {source["realization_id"]: Path(source["h"]["path"]) for source in plan["sources"]}
        levels = {}
        for realization, path in owner.items():
            path = path if path.is_absolute() else ROOT / path
            levels[realization] = (path, json.loads((path.parent / "manifest.json").read_text(encoding="ascii"))["noise"]["snr_db"])
        for item in plan["opportunities"]:
            path, level = levels[item["realization_id"]]
            if names.get(path.name) != fc.CASE or taken_by_level.get(level, 0) >= per_level:
                continue
            taken_by_level[level] = taken_by_level.get(level, 0) + 1
            chosen.append((item, path, level))
        if len(taken_by_level) >= len(ctx["study"]["noise_levels_db"]) \
                and all(count >= per_level for count in taken_by_level.values()):
            break
    if not chosen:
        raise JobError("the validation captures of the kept job hold no target-present opportunity")
    stimulus = out / "stimulus"
    stimuli.export(dict(plan, opportunities=[item for item, _, _ in chosen]), stimulus, "i18-level", ctx["study"]["cell"])
    made = []
    (out / "channels").mkdir(parents=True, exist_ok=True)
    for sequence, (item, path, level) in enumerate(chosen):
        values, facts = fc.stored_at_level(None, path.parent, fc.CASE, item["index"])
        np.save(out / "channels" / f"{sequence:06d}.npy", values)
        made.append({"key": item["opportunity_id"], "sequence": sequence, "snr_db": level,
                     "noise_power": facts["noise_power"],
                     "file": str(out / "channels" / f"{sequence:06d}.npy"), "level": facts["factor"],
                     "episode_id": facts["episode_id"]})
    return stimulus, made


def site_sample(ctx, out, log, entries=1):
    """The channels of the first entries of each group of the set, written as the fits read them, and read back by
    the reader of the trainer of the pin in the container: what each side holds, and whether the two agree.

    The file of a body is written here without the library of its format. The trainer reads it
    with that library, so one small body is held against that reader before a night is spent.
    The first entries are not the set: the level of every entry that a fit would read is formed
    beside them, from the manifests alone, so that an entry that the writer would refuse is
    named here and not by the job.
    """
    import numpy as np
    from ocudu_cuda_isac.episodes import filter_channels as fc

    out = Path(out)
    sample = out / "site-sample"
    try:
        whole = {"found": fc.site_levels(ctx["set_dir"], ctx["protocol"]), "problem": None}
    except fc.ChannelsError as error:
        whole = {"found": None, "problem": fr.printable(error, 600)}
    record = fc.write_site(ctx["set_dir"], ctx["protocol"], sample, limit=entries)
    status, last = fit_tool(ctx, "channels", ["--directory", sample, "--output", out / "site-sample-read.json"], log, 1800,
                            [out])
    need(status, last, log, "the reader of the trainer on the channels of the room")
    read = read_json(out / "site-sample-read.json")
    blocks, parts, same = record["tensor"]["blocks"], {}, True
    for part in ("train", "val"):
        real, imag = fc.open_parts(sample / f"{part}_data.safetensors", blocks)
        mine = {"shape": list(real.shape),
                "first_power": float(np.mean(np.asarray(real[0], np.float64) ** 2 + np.asarray(imag[0], np.float64) ** 2)),
                "last_power": float(np.mean(np.asarray(real[-1], np.float64) ** 2 + np.asarray(imag[-1], np.float64) ** 2))}
        theirs = read["parts"][part]
        agree = theirs["shape"] == mine["shape"] and theirs["dtype"] == "complex64" and all(
            math.isclose(theirs[key], mine[key], rel_tol=1e-5) for key in ("first_power", "last_power"))
        parts[part] = {"written": mine, "read": theirs, "agree": agree}
        same = same and agree
        del real, imag
    return {"agree": same, "parts": parts, "counts": record["counts"], "mean_power": record["mean_power"],
            "level": record["source"]["level"], "set_levels": whole, "reader": read["reader"],
            "directory": fr.shown(sample)}


def inputs_check(ctx, out, log, entry=None, trainer_key="trainer_config", overrides=None, bodies=()):
    """The three inputs of the model, formed twice on validation opportunities, and how far the two lie apart.

    By the trainer's own function on the stored channel with the noise power of its entry, and by
    the arithmetic of the wrapper of the pin on the replayed grid of the same opportunity, both
    under the gain of the entry where one is named. Returns the comparison by noise level.
    """
    out = Path(out)
    stimulus, chosen = level_inputs(ctx, out, ctx["study"]["probe"]["level"]["opportunities_per_noise_level"])
    request = {"trainer_config": pin_file(ctx, trainer_key)[0], "overrides": overrides or {},
               "blocks": ctx["study"]["pin"]["package_recipe"]["blocks"], "seed": ctx["study"]["probe"]["seed"],
               "channels": chosen, "stimulus": str(stimulus), "sequences": None, "filter": entry, "bodies": list(bodies)}
    fr.write_json(out / "request.json", request)
    status, last = fit_tool(ctx, "features", ["--request", out / "request.json", "--output", out / "features.json"], log,
                            3600, [out] + [Path(body["directory"]) for body in bodies])
    need(status, last, log, "the inputs of the model in the container")
    return compare_inputs(read_json(out / "features.json"), ctx["study"]["proof"]["tolerance"]["inputs"])


def compare_inputs(features, tolerance):
    """The inputs that the wrapper formed of a grid against those that the trainer formed of the stored channel of
    the same opportunity: by noise level, the mean of each and the largest difference of each.

    The trainer forms its inputs of the first DM-RS symbol, for every antenna, and the wrapper
    of every DM-RS symbol: the first symbol of the wrapper is compared. The two draw their noise
    apart, so the noise is held as a level and the profile at the places that the model samples.
    A noise level is that of the set, and the level that the trainer was asked for by its own
    definition, so that it added the noise power of the entry, is stated beside it.
    """
    by_sequence = {item["sequence"]: item for item in features["wrapper"]}
    levels, rows = {}, []
    for number, item in enumerate(features["trainer"]):
        theirs = by_sequence.get(number)
        if theirs is None:
            continue
        count = len(item["noise_db"])
        apart = {"total_energy_db": max(abs(theirs["energy_db"][0][index] - item["energy_db"][index]) for index in range(count)),
                 "noise_db": max(abs(theirs["noise_db"][0][index] - item["noise_db"][index]) for index in range(count)),
                 "cumulative_power": max(abs(one - other) for index in range(count)
                                         for one, other in zip(theirs["cumulative_power"][0][index],
                                                               item["cumulative_power"][index]))}
        mean = {"trainer": {"total_energy_db": sum(item["energy_db"]) / count, "noise_db": sum(item["noise_db"]) / count},
                "wrapper": {"total_energy_db": sum(theirs["energy_db"][0]) / count,
                            "noise_db": sum(theirs["noise_db"][0]) / count}}
        rows.append({"key": item["key"], "snr_db": item["snr_db"], "trainer_snr_db": item["trainer_snr_db"],
                     "noise_power": item["noise_power"], "signal_power": item["signal_power"], "apart": apart, "mean": mean,
                     "within": all(math.isfinite(apart[name]) and apart[name] <= tolerance[name] for name in tolerance)})
        held = levels.setdefault(f"{item['snr_db']:g}", {"opportunities": 0, "largest": dict.fromkeys(tolerance, 0.0),
                                                         "trainer_snr_db": 0.0,
                                                         "trainer": {"total_energy_db": 0.0, "noise_db": 0.0},
                                                         "wrapper": {"total_energy_db": 0.0, "noise_db": 0.0}})
        held["opportunities"] += 1
        held["trainer_snr_db"] += item["trainer_snr_db"]
        for name in tolerance:
            held["largest"][name] = max(held["largest"][name], apart[name])
        for side in ("trainer", "wrapper"):
            for name in ("total_energy_db", "noise_db"):
                held[side][name] += mean[side][name]
    for held in levels.values():
        held["trainer_snr_db"] /= held["opportunities"]
        for side in ("trainer", "wrapper"):
            for name in ("total_energy_db", "noise_db"):
                held[side][name] /= held["opportunities"]
    bodies = {}
    for name, items in (features.get("bodies") or {}).items():
        for item in items:
            held = bodies.setdefault(name, {}).setdefault(f"{item['snr_db']:g}", {"channels": 0, "total_energy_db": 0.0,
                                                                                 "noise_db": 0.0})
            held["channels"] += 1
            held["total_energy_db"] += sum(item["energy_db"]) / len(item["energy_db"])
            held["noise_db"] += sum(item["noise_db"]) / len(item["noise_db"])
    for by_level in bodies.values():
        for held in by_level.values():
            held["total_energy_db"] /= held["channels"]
            held["noise_db"] /= held["channels"]
    return {"compared": len(rows), "within": bool(rows) and all(row["within"] for row in rows), "tolerance": tolerance,
            "by_noise_level": levels, "bodies_of_a_fit": bodies, "rows": rows, "gain": features.get("gain", 1.0),
            "hyperparameters": features.get("hyperparameters")}


def inputs_said(found):
    """The comparison of the inputs in one line, by noise level."""
    return "; ".join(
        f"{level} dB of the set, {held['trainer_snr_db']:.2f} dB by the definition of the trainer: total energy "
        f"{held['wrapper']['total_energy_db']:.1f} dB at the wrapper and "
        f"{held['trainer']['total_energy_db']:.1f} dB at the trainer, noise {held['wrapper']['noise_db']:.1f} and "
        f"{held['trainer']['noise_db']:.1f} dB, largest difference {held['largest']['total_energy_db']:.2f} dB, "
        f"{held['largest']['noise_db']:.2f} dB and {held['largest']['cumulative_power']:.3f} of the profile on "
        f"{held['opportunities']} opportunities" for level, held in sorted(found["by_noise_level"].items(), key=lambda kv: float(kv[0])))


def window_parity(mine, theirs, tolerance):
    """The window that one model predicts on two hosts, on the same inputs: held to the declared tolerance."""
    if mine["inputs_sha256"] != theirs["inputs_sha256"] or mine["model"] != theirs["model"]:
        return {"within": False, "problem": "the two predictions are not of one model on one file of inputs"}
    tau = max(abs(one - other) for one, other in zip(mine["tau"], theirs["tau"]))
    alpha = max(abs(one - other) for one, other in zip(mine["alpha"], theirs["alpha"]))
    return {"within": math.isfinite(tau) and math.isfinite(alpha) and tau <= tolerance["tau"] and alpha <= tolerance["alpha"],
            "inputs": mine["count"], "largest": {"tau": tau, "alpha": alpha}, "tolerance": tolerance,
            "gpus": [mine["gpu"].get("name"), theirs["gpu"].get("name")]}


def set_aside(paths):
    """What an attempt that did not end left behind, renamed with the suffix .interrupted-<time>. It stays."""
    moved = []
    for path in paths:
        path = Path(path)
        if path.exists():
            target = path.with_name(f"{path.name}.interrupted-{int(time.time() * 1000)}")
            path.rename(target)
            moved.append(target.name)
    return moved


def prove(ctx, base, setup, name, entry, slots, say, fits_predict=None):
    """The proof of one entry, point by point. Returns {"passed", "points": {point: {"passed", ...}}}.

    The points are those of the card of the step, in its order. A point that an earlier one left
    no input for is recorded as not run. An entry that fails a point has no row.
    """
    from ocudu_cuda_isac.evaluation import receivers

    fw, study, out = ctx["fw"], ctx["study"], setup["out"]
    tolerance, points = study["proof"]["tolerance"], {}
    left = [out / kind / f"{stimulus}-{name}" for kind in ("replay", "import")
            for stimulus in ("unity_floor", "reference_pair", "smoke_set")]
    moved = set_aside(left + [out / "inputs" / name, out / "predict" / f"{name}.json"])
    if moved:
        say(f"  proof {name}: what an attempt that did not end left was set aside: {', '.join(moved[:4])}")

    def point(key, passed, **facts):
        points[key] = dict(facts, passed=bool(passed))
        say(f"  proof {name} {key}: {'passed' if passed else 'FAILED'}"
            + (f": {fr.printable(facts.get('states'), 400)}" if facts.get("states") else ""))
        return bool(passed)

    # 1. The tap with the filter lowers by the route of the pin for every uplink slot index.
    floor_dir, floor = base.ensure_stimulus(setup, "unity_floor", setup.get("capture"))
    try:
        fr.lower(fw, floor_dir, name, out / "logs" / f"lower-{name}.log", slots=slots)
        counted = engine_count(ctx, name, slots, fw["study"]["levels"]["tap"])
        whole = all(item["recorded"] for item in counted.values())
        point("lowering", whole, engines=counted,
              states=f"an engine record on {sum(item['recorded'] for item in counted.values())} of {len(slots)} slot "
                     f"indices; TensorRT engine files by slot index {[item['engines'] for item in counted.values()]}: the "
                     "runtime of the pin integrates one")
    except fr.JobError as error:
        point("lowering", False, states=fr.printable(error, 600))
        return {"passed": False, "points": points}
    # 2 and 3. Each engine against the same function without lowering, and the decode of the unity vector.
    summary, lines, _, _ = base.replay_and_import(setup, f"unity_floor-{name}", floor_dir, floor, name, "every")
    lines = [line for line in lines if line["slot"] in slots]
    held, worst = base.engine_agreement(lines, tolerance["engine"])
    measured = base.measured_agreement(lines)
    point("engine_and_reference", held == len(lines) and not worst, beyond=worst[:6], measured=measured,
          tolerance=tolerance["engine"],
          states=f"{held} engines against the same function without lowering: " + base.measured_line(measured))
    by_slot = {line["slot"]: line for line in lines}
    decoded = [slot for slot in slots if by_slot.get(slot, {}).get("decode", {}).get("payload_equal")]
    point("unity", decoded == list(slots), decoded=decoded, slots=list(slots), entry=summary.get("entry"),
          states=f"the original transport block on the slot indices {decoded} of {list(slots)}, through the engine of each")
    # 4 and 5. The matched filter on the reference pair, and the decodes of the pair and of the smoke set.
    try:
        pair_dir, pair = base.ensure_stimulus(setup, "reference_pair", setup.get("capture"), setup["config"]["limit"] or None)
        theirs = base.read_counterpart(pair_dir)
        if theirs is None:
            raise JobError(f"{fr.shown(pair_dir)} holds no records of DeepSig-OCUDU for its opportunities")
        _, pair_lines, _, archives = base.replay_and_import(setup, f"reference_pair-{name}", pair_dir, pair, name)
        found = receivers.parity(archives["o2"].records, theirs["o2"], fw["study"]["tolerance"]["control"])
        point("matched_filter", found["within"], comparison=found["comparison"], coverage=found["coverage"],
              states=f"{found['comparison']['beyond_tolerance']} of {found['comparison']['valid_in_both']} elements beyond "
                     "the tolerance of the control of I-10 against O2 of DeepSig-OCUDU")
        counts = {"reference_pair": {"decoded": sum(line["decode"]["payload_equal"] for line in pair_lines),
                                     "of": len(pair_lines)}}
        smoke_dir, smoke = base.ensure_stimulus(setup, "smoke_set", setup.get("capture"),
                                                setup["config"]["smoke_limit"] or None)
        _, smoke_lines, _, _ = base.replay_and_import(setup, f"smoke_set-{name}", smoke_dir, smoke, name)
        counts["smoke_set"] = {"decoded": sum(line["decode"]["payload_equal"] for line in smoke_lines),
                               "of": len(smoke_lines)}
        point("decode", all(item["of"] > 0 for item in counts.values()), counts=counts,
              states="; ".join(f"{key} {item['decoded']} of {item['of']} decoded" for key, item in counts.items())
                     + ". Stated with its counts: the two receivers are not expected to decide alike")
    except Exception as error:  # noqa: BLE001 - whatever stops the pair fails its points and keeps the others
        for key in ("matched_filter", "decode"):
            if key not in points:
                point(key, False, states=f"{type(error).__name__}: {fr.printable(error, 500)}")
    # 6. The inputs of the model at inference are those of its fit.
    try:
        differs = entry["fit_config_differs"]
        found = inputs_check(ctx, out / "inputs" / name, out / "logs" / f"inputs-{name}.log", name,
                             entry["trainer_key"], {key: value[1] for key, value in differs.items()
                                                    if key.startswith("model.")})
        point("inputs", found["within"], by_noise_level=found["by_noise_level"], tolerance=found["tolerance"],
              compared=found["compared"], gain=found["gain"], states=inputs_said(found))
    except Exception as error:  # noqa: BLE001
        point("inputs", False, states=f"{type(error).__name__}: {fr.printable(error, 500)}")
    # 7. A model that was fitted on one host is the same function on the other.
    if fits_predict is None:
        point("hosts", True, states="the model was fitted on this host: there is no second host to hold it against",
              not_asked=True)
    else:
        try:
            mine = predict(ctx, ctx["entry_area"] / name, fits_predict["inputs"], out / "predict" / f"{name}.json",
                           out / "logs" / f"predict-{name}.log")
            found = window_parity(mine, fits_predict["theirs"], tolerance["window"])
            platforms = {"here": (mine.get("jax") or {}).get("platform"),
                         "there": (fits_predict["theirs"].get("jax") or {}).get("platform")}
            point("hosts", found["within"], **{key: value for key, value in found.items() if key != "within"},
                  platforms=platforms,
                  states=study["proof"]["hosts_point"][:200] + f" Largest difference of the window {found.get('largest')}, "
                  f"by JAX on {platforms['here']} here and on {platforms['there']} there")
        except Exception as error:  # noqa: BLE001
            point("hosts", False, states=f"{type(error).__name__}: {fr.printable(error, 500)}")
    wanted = study["proof"]["points"]
    return {"passed": all(points.get(key, {}).get("passed") for key in wanted), "points": points,
            "failed": [key for key in wanted if not points.get(key, {}).get("passed")]}


def score_capture(ctx, cell_dir, capture, capture_dir, imports, o2, executed, out):
    """The frozen models of the kept job on the windows of one capture, as frozen_rows of the accepted tool scores
    them, with the score of every window kept: {seed: {arm: {"windows", "labels", "pairs", "logits"}}}.

    frozen_rows forms its rows and keeps no score. Its one call of the scorer is wrapped here,
    so that what it scored is kept as it scored it, and nothing of the tool is edited.
    """
    from ocudu_cuda_isac.evaluation import receivers
    from ocudu_cuda_isac.sensing import cusense

    kept, original = {}, receivers.frozen_scores

    def keeping(model, held, spec, table, role, truth, keys, path):
        found = original(model, held, spec, table, role, truth, keys, path)
        kept[str(path)] = found
        return found

    rows = []
    receivers.frozen_scores = keeping
    try:
        frozen = fr.frozen_rows(ctx["fw"], cell_dir, capture, capture_dir, {"deepsig_ocudu": {"o2": o2, "o3": executed}},
                                imports, out, rows)
    finally:
        receivers.frozen_scores = original
    made = {}
    for path, (logits, labels, windows, _) in kept.items():
        path = Path(path)
        pairs = {row["window"]: row.get("pair") for row in cusense.read_samples(path).rows}
        made.setdefault(path.parent.name, {})[path.stem] = {
            "windows": list(windows), "labels": list(labels), "pairs": [pairs.get(window) for window in windows],
            "logits": [float(value) for value in logits]}
    return made, rows, frozen


def replay_lines(directory, noise_of):
    """What the lines of one replay hold of the radio, by noise level: the transport blocks that came back, by their
    payload, and what the equalizer left.

    The two flags that the NumPy outer receiver of the pin returns beside a payload, its CRC and
    its code blocks in error, are summed by nothing: its crc_decode reads a bit as one where a
    value is negative, and its LDPC decoder hands it hard bits of zero and one, so neither flag
    can fail (read on 2026-12-17). They stay in a replay line as the pin returned them.
    """
    by = {}
    for text in (Path(directory) / "replay.jsonl").read_text(encoding="ascii").splitlines():
        if not text.strip():
            continue
        line = json.loads(text)
        level = noise_of(line["episode_key"])
        for key in ("all",) + (() if level is None else (f"snr_db={level:g}",)):
            held = by.setdefault(key, {"grids": 0, "decoded": 0, "sinr_db": 0.0, "sinr_count": 0})
            held["grids"] += 1
            held["decoded"] += bool(line["decode"]["payload_equal"])
            for value in line["post_eq"]["sinr_db"]:
                if value is not None:
                    held["sinr_db"] += value
                    held["sinr_count"] += 1
    for held in by.values():
        held["post_eq_sinr_db_mean"] = held.pop("sinr_db") / held["sinr_count"] if held["sinr_count"] else None
    return by


def add_lines(total, found):
    for level, item in found.items():
        held = total.setdefault(level, {"grids": 0, "decoded": 0, "sinr_sum": 0.0, "sinr_count": 0})
        for key in ("grids", "decoded", "sinr_count"):
            held[key] += item[key]
        if item["post_eq_sinr_db_mean"] is not None:
            held["sinr_sum"] += item["post_eq_sinr_db_mean"] * item["sinr_count"]
    return total


def rows_stage(ctx, names, out, say, limit=0, captures_limit=0):
    """The validation rows: every validation capture of the kept job through the engine of every entry that passed
    its proof, imported, and scored by the frozen CNN of that job. Returns the record of the stage."""
    from ocudu_cuda_isac.episodes import framework_pusch as importer

    out = Path(out)
    cell_dir, captures = kept_captures(ctx)
    if captures_limit:
        captures = captures[:captures_limit]
    parts = []
    for capture, directory in captures:
        where = out / "captures" / capture["name"]
        if (where / "capture.json").is_file():
            parts.append(read_json(where / "capture.json"))
            continue
        if where.exists():
            where.rename(where.with_name(f"{where.name}.interrupted-{int(time.time())}"))
        began = time.monotonic()
        held = open_capture(directory)
        imports, pairs, o2, executed = fr.replay_capture(ctx["fw"], held, f"i18-{capture['name']}", where, names, limit)
        replayed = time.monotonic() - began
        scores, _, frozen = score_capture(ctx, cell_dir, held, directory, imports, o2, executed, where)
        channel = importer.Channel(held.channel)
        try:
            radio = {name: replay_lines(where / "replay" / name, channel.noise) for name in names}
        finally:
            channel.close()
        fr.write_json(where / "scores.json", {"schema": "filter-scores/v1", "label": records.LABEL, "capture": capture["name"],
                                              "group": capture["role"], "scores": scores, "frozen": frozen})
        part = {"schema": "filter-capture/v1", "label": records.LABEL, "name": capture["name"], "role": capture["role"],
                "episodes": capture.get("episodes"), "opportunities": capture.get("opportunities"), "limit": limit,
                "filters": list(names), "pairs": pairs, "radio": radio, "scores": "scores.json",
                "scores_sha256": fr.digest(where / "scores.json"),
                "seconds": {"replay": replayed, "scores": time.monotonic() - began - replayed}}
        fr.write_json(where / "capture.json", part)
        # The grids of the stimulus and the estimates as the Framework wrote them are in the import now, by hash.
        for spent in [where / "stimulus" / "grids"] + [where / "replay" / name / "est" for name in names]:
            shutil.rmtree(spent, ignore_errors=True)
        parts.append(part)
        say(f"  rows {capture['name']}: {len(names)} entries in {replayed:.0f} s of replay and "
            f"{part['seconds']['scores']:.0f} s of scores")
    return {"captures": [part["name"] for part in parts], "group": records.POINT_GROUP, "limit": limit,
            "seconds": sum(part["seconds"]["replay"] + part["seconds"]["scores"] for part in parts)}, parts


def merged_scores(out, parts):
    """The scores of every capture of the rows stage, joined: {seed: {arm: {"windows", "labels", "pairs", "logits"}}}."""
    made = {}
    for part in parts:
        scores = read_json(Path(out) / "captures" / part["name"] / "scores.json")["scores"]
        for seed, arms in scores.items():
            for arm, item in arms.items():
                held = made.setdefault(seed, {}).setdefault(arm, {"windows": [], "labels": [], "pairs": [], "logits": []})
                for key in held:
                    held[key] += item[key]
    return made


def frozen_thresholds(ctx):
    """The thresholds that the frozen models of the kept job hold, by seed: those that the chain froze on the
    estimate of DeepSig-OCUDU that it was fitted on."""
    from ocudu_cuda_isac.evaluation import domain_matrix as dm

    cell_dir, frozen = ctx["kept_dir"] / ctx["study"]["cell"], ctx["fw"]["study"]["frozen"]
    made = {}
    for item in read_json(cell_dir / "fits.json")["fits"]:
        if item["chain"] == frozen["chain"] and item["trained_on"] == frozen["trained_on"] \
                and item.get("support") == dm.PAIRED_SUPPORT:
            made[f"seed-{item['seed']}"] = {"logit": float(item["threshold"]["logit"]), "artifact": item["id"],
                                            "sha256": item["artifact_sha256"]}
    return made


def points_stage(ctx, entries, scores, radio_parts):
    """The rows of every entry on validation windows, at the thresholds of version 1 and at a point of its own."""
    study, thresholds = ctx["study"], frozen_thresholds(ctx)
    cells, rows, points = records.cell_ids(), [], {}
    for name, entry in entries.items():
        label = f"aerial_framework-o3-{name}"
        for seed, arms in sorted(scores.items()):
            item = arms.get(label)
            if item is None:
                continue
            frozen = thresholds.get(seed)
            artifact = {"seed": seed, "id": (frozen or {}).get("artifact"), "sha256": (frozen or {}).get("sha256")}
            point = records.check_point(records.own_point(name, artifact, item["logits"], item["labels"],
                                                          records.POINT_GROUP, name, study["points"]["target"]), name)
            points.setdefault(name, {})[seed] = point
            rows.append(records.check_row({
                "schema": records.ROW_SCHEMA, "label": records.LABEL, "labels": [records.LABEL, "functional", "tv_direct"],
                "cell": cells[name], "family": "F9", "host": "aerial_framework", "estimate": "o3",
                "channel_filter": name, "trained_configuration": records.configuration_of(entry),
                "group": records.POINT_GROUP, "graded": False, "artifact": artifact, "windows": len(item["windows"]),
                "at_version_1": None if frozen is None else records.decisions(item["logits"], item["labels"], frozen["logit"]),
                "at_own_point": records.decisions(item["logits"], item["labels"], point["threshold"]["logit"]),
                "point": point, "area_under_curve": records.area_under_curve(item["logits"], item["labels"]),
                "version_1_threshold": "the threshold that the frozen model of the kept job of I-06 holds, frozen on the "
                                       "validation negatives of the least squares of DeepSig-OCUDU that it was fitted on"}))
    radio = {}
    for part in radio_parts:
        for name, found in part["radio"].items():
            add_lines(radio.setdefault(name, {}), found)
    for by in radio.values():
        for held in by.values():
            held["post_eq_sinr_db_mean"] = held.pop("sinr_sum") / held["sinr_count"] if held["sinr_count"] else None
    return rows, points, radio


def version_1_beside(ctx, names=("free_energy_filter", "weighted_threshold_filter", "identity_filter")):
    """What the dataset of version 1 holds on this host of the three filters, on the validation captures: the lines
    of their replays, by noise level. Read and never formed again. None where the dataset is not on this host."""
    from ocudu_cuda_isac.episodes import framework_pusch as importer

    root = ROOT / cp.RESULTS_ROOT / f"w{ctx['protocol']['version']}" / "hosts" / ctx["host"]["name"] / "units" \
        / "framework-100" / "job" / ctx["study"]["cell"] / "records"
    if not root.is_dir():
        return None
    made, read = {}, 0
    for directory in sorted(root.iterdir()):
        record = directory / "capture.json"
        if not record.is_file() or read_json(record).get("role") != records.POINT_GROUP:
            continue
        kept = ctx["kept_dir"] / ctx["study"]["cell"] / "records" / directory.name
        if not kept.is_dir():
            continue
        channel = importer.Channel(open_capture(kept).channel)
        try:
            for name in names:
                if (directory / "replay" / name / "replay.jsonl").is_file():
                    add_lines(made.setdefault(name, {}), replay_lines(directory / "replay" / name, channel.noise))
        finally:
            channel.close()
        read += 1
    for by in made.values():
        for held in by.values():
            held["post_eq_sinr_db_mean"] = held.pop("sinr_sum") / held["sinr_count"] if held["sinr_count"] else None
    return {"directory": fr.shown(root), "captures": read, "radio": made,
            "states": "read from the records of the collection of version 1 on this host, and not formed again"}


def timed_pair(ctx, base, setup, entries, say):
    """The timed pair: the default filter of the pin and one entry, each with engines of the kind module at builder
    level 5, in one session, in both execution modes. Returns the pair, or a blocked cell with the message."""
    from ocudu_cuda_isac.evaluation import framework_pusch as fw_records
    from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli

    fw, study, out = ctx["fw"], ctx["study"], setup["out"]
    timed, settings = study["timed"], fw["study"]["framework"]
    name = timed["entry"] if timed["entry"] in entries else timed["otherwise"] if timed["otherwise"] in entries else None
    session = out.parent.name
    blocked = {"schema": records.PAIR_SCHEMA, "label": records.LABEL, "status": "blocked", "session": session,
               "control": timed["control"], "entry": name}
    if name is None:
        return dict(blocked, reason="no entry of the study passed its proof: there is no engine to time")
    build = fr.read_json(fw["area"] / fr.BUILD_RECORD)
    for part in ("build-timed", "build-runner"):
        if (build["parts"].get(part) or {}).get("status") != 0:
            return dict(blocked, reason=f"the part {part} of the build of the pin is not built on this host: make "
                                        "framework-env")
    floor_dir, _ = base.ensure_stimulus(setup, "unity_floor", setup.get("capture"))
    unity = stimuli.open_stimulus(floor_dir)
    by_slot = {}
    for item in unity.record["opportunities"]:
        by_slot.setdefault(item["slot"], item)
    grants = {slot: unity.record["grants"][item["grant_id"]] for slot, item in by_slot.items()}
    slots = sorted(by_slot)
    schedule = fw_records.offered(fw["study"]["slots"], fw["study"]["timed"]["tdd"]["frame_slots"],
                                  fw["study"]["timed"]["tdd"]["slot_ns"], fw["study"]["timed"]["releases"])
    shared = len({(item["tb_sha256"], json.dumps(item["receiver"]["runtime"], sort_keys=True))
                  for item in grants.values()}) == 1
    if not shared:
        # The runner is handed one transport block: where the slot indices hold several, the pair is timed on the first.
        slots = slots[:1]
    order = {slot: index for index, slot in enumerate(slots)}
    releases = [dict(release, slot=release["slot"] if shared else slots[0],
                     grid=order[release["slot"]] if shared else 0) for release in schedule]
    arms = {}
    for arm in (timed["control"], name):
        engines = {}
        for slot in slots:
            arguments = ["--stimulus", floor_dir, "--engines", fw["engines"], "--filter", arm, "--kind", timed["kind"],
                         "--level", timed["level"], "--slot", slot, "--tree", settings["mount"], "--compile-timeout",
                         settings["timeouts_s"]["lower"]]
            try:
                fr.replay_tool(fw, "lower", arguments, out / "logs" / f"lower-module-{arm}-s{slot:02d}.log",
                               4 * settings["timeouts_s"]["lower"], [floor_dir, fw["engines"]])
            except fr.JobError as error:
                return dict(blocked, reason=f"the engine of the kind {timed['kind']} of {arm} for the slot index {slot} "
                                            f"did not lower: {fr.printable(error, 500)}")
            found = [engine for engine in fr.engines_of(fw, fw["study"]["cell"]) if engine["slot"] == slot
                     and engine["kind"] == timed["kind"] and engine["builder_level"] == timed["level"]
                     and engine["channel_filter"] == arm]
            if not found or not found[-1].get("tensorrt_engine"):
                return dict(blocked, reason=f"the lowering of {arm} for the slot index {slot} left no single TensorRT "
                                            "engine: the module of the pin integrates one")
            engines[slot] = found[-1]
        rows = []
        for mode in timed["modes"]:
            where = out / "timed" / f"{arm}-{mode}"
            where.mkdir(parents=True)
            grant = grants[slots[0]]
            parameters = dict(grant["receiver"]["runtime"], n_prb=grant["receiver"]["inner"]["n_prb"])
            (where / "parameters.txt").write_text("".join(f"{key} {value}\n" for key, value in sorted(parameters.items())))
            (where / "engines.txt").write_text("".join(
                f"{slot} {ROOT / engines[slot]['directory'] / engines[slot]['tensorrt_engine']}\n" for slot in slots))
            (where / "grids.txt").write_text("".join(f"{index} {floor_dir / by_slot[slot]['file']}\n"
                                                     for index, slot in enumerate(slots)))
            status, last = fr.timed(fw, "grant", mode, releases, where, out / "logs" / f"timed-{arm}-{mode}.log",
                                    grant={"parameters": where / "parameters.txt", "engines": where / "engines.txt",
                                           "grids": where / "grids.txt", "payload": floor_dir / grant["tb_file"],
                                           "stimulus": floor_dir})
            if status != 0:
                return dict(blocked, reason=f"the runner ended with status {status} for {arm} in the mode {mode}: {last}")
            calls = fw_records.read_calls(where / "calls.jsonl", len(releases), late_ns=timed["late_ns"])
            said = fr.read_json(where / "timed.json")
            if calls["crc_failed"] and calls["samples"] == 0:
                return dict(blocked, reason=f"every call of {arm} in the mode {mode} ended with a failed CRC: its block "
                                            "does not decode through the C++ pipeline")
            if not (said["first_payload_equal"] and said["last_payload_equal"]):
                return dict(blocked, reason=f"the payload of the first or of the last call of {arm} in the mode {mode} is "
                                            f"not the transport block of the grant, with {calls['crc_failed']} of "
                                            f"{calls['calls']} calls at a failed CRC")
            rows.append({"workload": "grant", "mode": mode, "labels": ["tv_direct", "call_timed", records.LABEL],
                         "fronthaul": {"layout": "tv_direct"}, "channel_filter": arm, "slots": slots,
                         "engines": [engines[slot] for slot in slots], "calls": calls, "summary": said,
                         "payload_equal": bool(said["first_payload_equal"] and said["last_payload_equal"]),
                         "directory": fr.shown(where)})
            say(f"  timed {arm} {mode}: {calls['samples']} samples of {calls['calls']} calls, {calls['crc_failed']} with "
                f"a failed CRC, median service time {calls['service_ns']['p50']} ns")
        arms[arm] = {"session": session, "rows": rows}
    pair = {"schema": records.PAIR_SCHEMA, "label": records.LABEL, "status": "executed", "session": session,
            "control": timed["control"], "entry": name, "arms": arms, "releases": len(releases),
            "warmup_calls": fw["study"]["timed"]["warmup_calls"], "late_threshold_ns": timed["late_ns"],
            "states": timed["states"]}
    refusal = records.pair_refusal(pair)
    return pair if refusal is None else dict(blocked, reason=f"the pair is refused as a timed pair: {refusal}", arms=arms)


def stage_record(ctx, name):
    return ctx["job_dir"] / "stages" / f"{name}.json"


def command_run(ctx, args):
    """The half of the job on the Spark: the entries, the engines, the proof, the rows, the points and the pair."""
    need_pin(ctx)
    approval, study, job = approval_of(ctx), ctx["study"], ctx["job_dir"]
    if ctx["host"]["protocol_host"] != study["hosts"]["rows"]:
        raise JobError(f"every engine and every row is formed on the {study['hosts']['rows']}, and this is the "
                       f"{ctx['host']['protocol_host']}: no engine is lowered on the station")
    seal = seal_of()
    if not seal.startswith(SEAL_OF_VERSION_1):
        raise JobError(f"the seal of the protocol is {seal[:16]}, and that of version 1 is {SEAL_OF_VERSION_1}")
    commit, changed = git_state()
    if changed and not args.allow_uncommitted:
        raise JobError("a job that will be cited runs on a committed tree, and Git reports: " + "; ".join(changed[:6])
                       + ". Commit, or keep what is no part of the commit beside the checkout (rules 27 and 34)")
    logs = job / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if not (job / "job.json").is_file():
        fr.write_json(job / "job.json", {"schema": "filter-job/v1", "plan": ctx["plan"], "host": ctx["host"],
                                         "commit": commit, "uncommitted": changed[:20], "created_utc": fr.utc_now(),
                                         "approval_sha256": approval["sha256"], "protocol_seal": seal})
    elif read_json(job / "job.json")["plan"]["sha256"] != ctx["plan"]["sha256"]:
        raise JobError(f"{fr.shown(job)} holds the job of another plan")
    base = accepted_driver()
    setup = driver_setup(ctx, base, job / "proof")
    slots = study["proof"]["slots"]
    with fr.Host(job.name, args.host_held, logs / "lock.log"):
        # ---- the platform of JAX of this host, for what it computes beside its engines: the inputs of a model by
        # the trainer's function and the window of a model on the fixed inputs.
        described = logs / f"describe-{int(time.time())}.log"
        platform = need_platform(ctx, describe(ctx, described), described)
        say_line(f"trained_filter: JAX on the platform {platform} of this host")
        # ---- take: the models against the list that the host of the fits wrote.
        fits, held = taken(ctx)
        if not stage_record(ctx, "take").is_file():
            fr.write_json(stage_record(ctx, "take"), dict(held, fits=sorted(fits), utc=fr.utc_now()))
        say_line(f"trained_filter: {len(fits)} fits of {held['host']}, {held['files']} files held to its list")
        # ---- entries: each fit an entry of the adapter, and a model of NVIDIA where one was supplied.
        entries = {}
        for name, record in fits.items():
            made = make_entry(ctx, name, record, ctx["fits_dir"] / "models" / name)
            entries[name] = dict(made, trainer_key="trainer_config", fit_config_differs=record["config"]["differs"])
        if not stage_record(ctx, "entries").is_file():
            fr.write_json(stage_record(ctx, "entries"), {
                "entries": {name: {key: value for key, value in entry.items()
                                   if key not in ("trainer_key", "fit_config_differs")} for name, entry in entries.items()},
                "area": fr.shown(ctx["entry_area"]), "utc": fr.utc_now()})
        # ---- lower and proof: every entry on every uplink slot index.
        proofs = {}
        predicted = {"inputs": ctx["fits_dir"] / "predict" / "inputs.npz"}
        for name, entry in entries.items():
            path = job / "proof" / f"{name}.json"
            if path.is_file():
                proofs[name] = read_json(path)
                continue
            other = None
            if fits[name]["host"]["name"] != ctx["host"]["name"]:
                other = dict(predicted, theirs=read_json(ctx["fits_dir"] / "predict" / f"{name}.json"))
            proofs[name] = prove(ctx, base, setup, name, entry, slots, say_line, other)
            fr.write_json(path, proofs[name])
        passed = [name for name in entries if proofs[name]["passed"]]
        if not stage_record(ctx, "proof").is_file():
            fr.write_json(stage_record(ctx, "proof"), {
                "passed": passed, "failed": {name: proofs[name]["failed"] for name in entries if name not in passed},
                "utc": fr.utc_now()})
        say_line(f"trained_filter: {len(passed)} of {len(entries)} entries passed their proof"
                 + ("" if len(passed) == len(entries) else "; without a row: " + ", ".join(
                     f"{name} ({', '.join(proofs[name]['failed'])})" for name in entries if name not in passed)))
        # ---- rows: the validation captures of the kept job through every entry that passed.
        rows_record, parts = ({"captures": []}, [])
        if passed:
            rows_record, parts = rows_stage(ctx, passed, job / "rows", say_line)
            if not stage_record(ctx, "rows").is_file():
                fr.write_json(stage_record(ctx, "rows"), dict(rows_record, entries=passed, utc=fr.utc_now()))
        # ---- points: a point of its own for every entry, on its validation negatives.
        rows, points, radio = points_stage(ctx, {name: entries[name] for name in passed},
                                           merged_scores(job / "rows", parts), parts) if parts else ([], {}, {})
        if not stage_record(ctx, "points").is_file():
            fr.write_json(stage_record(ctx, "points"), {"rows": rows, "points": points, "radio": radio,
                                                         "utc": fr.utc_now()})
        # ---- timed: the pair beside the default filter.
        if stage_record(ctx, "timed").is_file():
            pair = read_json(stage_record(ctx, "timed"))
        elif args.no_timed:
            pair = {"schema": records.PAIR_SCHEMA, "label": records.LABEL, "status": "planned",
                    "reason": "not launched by this start: python scripts/trained_filter.py run runs it"}
        else:
            try:
                set_aside([job / "pair"])
                pair = timed_pair(ctx, base, dict(setup, out=job / "pair"), passed, say_line)
            except Exception as error:  # noqa: BLE001 - the untimed part stands without the pair
                pair = {"schema": records.PAIR_SCHEMA, "label": records.LABEL, "status": "blocked",
                        "reason": f"{type(error).__name__}: {fr.printable(error, 600)}"}
            fr.write_json(stage_record(ctx, "timed"), pair)
        beside = version_1_beside(ctx)
    fidelity = {}
    for part in parts:
        for pair_ in part["pairs"]:
            fidelity.setdefault(pair_["id"], []).append({"capture": part["name"], "fidelity": pair_.get("fidelity")})
    run = records.sealed({
        "schema": records.RUN_SCHEMA, "label": records.LABEL, "labels": [records.LABEL, "functional", "tv_direct"],
        "index": records.INDEX, "plan_sha256": ctx["plan"]["sha256"], "host": ctx["host"], "commit": commit,
        "protocol_seal": seal, "framework": {"commit": ctx["plan"]["pin"]["commit"]},
        "fits": {name: {"record_sha256": record["sha256"], "recipe": record["recipe"], "host": record["host"]["name"],
                        "epochs": record["epochs"], "steps": record["steps"], "model_epoch": record["model_epoch"],
                        "converged": record["converged"]["converged"], "history": record["history"],
                        "gain": record["gain"], "model": record["model"]["files"], "dmrs_route": record["dmrs"]["route"],
                        "channels": {"body": record["channels"]["body"], "counts": record["channels"]["counts"]}}
                 for name, record in fits.items()},
        "taken": held, "proof": proofs, "entries_with_a_row": passed,
        "engines": [engine for engine in fr.engines_of(ctx["fw"], study["cell"])
                    if engine.get("channel_filter") in entries],
        "rows": rows, "points": points, "radio": radio, "estimate_against_stored_channel": fidelity,
        "captures": rows_record["captures"], "version_1_beside": beside, "timed_pair": pair,
        "timing": "the replay is untimed: a row of this step supports no latency statement, and nothing is graded",
        "utc": fr.utc_now()})
    fr.write_json(job / "filter_run.json", run)
    say_line(f"trained_filter: {fr.shown(job / 'filter_run.json')} ({run['sha256'][:16]}): {len(rows)} rows on validation "
             f"windows for {len(passed)} entries; the timed pair is {pair['status']}")
    return 0


# ---------------------------------------------------------------- the other commands
def station_name():
    """The name of the host whose profile says that it is the station, or a placeholder."""
    for path in sorted((ROOT / "configs/hosts").glob("*.json")):
        try:
            if read_json(path).get("protocol_host") == "station":
                return path.stem
        except JobError:
            continue
    return "STATION"


def commands_between_hosts(ctx, station=None):
    """The commands that carry files between the two hosts, as lines, run on the Spark. station is USER@HOST:CHECKOUT
    of the host of the fits: the address of a host is no value of this tree."""
    probe, fits = ctx["probe_root"].relative_to(ROOT), ctx["fits_dir"].relative_to(ROOT)
    station = (station or os.environ.get("ISAC_STATION") or "USER@STATION:CHECKOUT").rstrip("/")
    name = station_name()
    return [
        f"rsync -a --mkpath {probe}/dmrs/ {station}/{probe}/dmrs/",
        f"rsync -a --mkpath --exclude=/second/ {station}/{probe}/{name}/ {probe}/{name}/",
        f"python scripts/trained_filter.py take --source {station}/{fits}",
    ]


def command_plan(ctx, args):
    study, plan = ctx["study"], ctx["plan"]
    print(f"  study: {plan['study']['path']} ({plan['study']['sha256'][:16]}), plan {plan['sha256'][:16]}")
    print(f"  pin: {plan['pin']['name']} at {plan['pin']['commit'][:12]}; the files of the package "
          + ", ".join(f"{Path(name).name} {str(digest)[:12]}" for name, digest in plan["pin"]["files"].items()))
    print(f"  this host: {ctx['host']['name']}, the {ctx['host']['protocol_host']}; the fits on the "
          f"{study['hosts']['fits']}, every engine and row on the {study['hosts']['rows']}")
    for item in study["fits"]:
        recipe = study["recipes"][item["recipe"]]
        print(f"  fit {item['id']}: the recipe {item['recipe']}, seed {item['seed']}, {recipe['epochs']} epochs and "
              f"{recipe['steps']} steps on {recipe['training']} channels, entry {item['entry']}")
    print(f"  probe: {fr.shown(ctx['probe_root'])} " + ("exists" if ctx["probe_root"].is_dir() else "is not made yet"))
    print(f"  fits: {fr.shown(ctx['fits_dir'])} " + ("holds its list" if (ctx["fits_dir"] / FILES_RECORD).is_file() else
                                                   "holds no list yet"))
    print(f"  job: {fr.shown(ctx['job_dir'])} " + ("holds filter_run.json" if (ctx["job_dir"] / "filter_run.json").is_file()
                                                 else "holds no record yet"))
    print(f"  kept job of I-06: {fr.shown(ctx['kept_dir'])} " + ("present" if ctx["kept_dir"].is_dir() else
                                                               "absent on this host"))
    print(f"  set: {fr.shown(ctx['set_dir'])} " + ("present" if (ctx["set_dir"] / "manifest.json").is_file() else
                                                 "absent on this host"))
    print("  approval: " + (f"{fr.shown(APPROVAL)} " + ("is of this plan" if APPROVAL.is_file() and
                            read_json(APPROVAL).get("plan_sha256") == plan["sha256"] else "is absent or of another plan")))
    print("  between the hosts, from the Spark:")
    for line in commands_between_hosts(ctx, getattr(args, "station", None)):
        print(f"    {line}")
    print("trained_filter: the plan resolves; nothing was launched or written")
    return 0


def command_dmrs(ctx, args):
    logs = ctx["probe_root"] / "logs"
    with fr.Host("i18-dmrs", args.host_held, logs / "lock.log"):
        record = form_dmrs(ctx, logs / "dmrs.log")
    print(f"trained_filter: the DM-RS of {record['call']} by the plugin of the pin on {record['gpu'].get('name')}: "
          f"{fr.shown(ctx['probe_root'] / 'dmrs')}. Bring it to the host of the fits before its quick check:")
    print(f"    {commands_between_hosts(ctx, getattr(args, 'station', None))[0]}")
    return 0


def cost_refusal(cost, plan_sha256):
    """Why a cost of a quick check is not one that a job is approved on, or None.

    A cost binds the plan that the tree holds. And it is that of a quick check whose level case
    found the inputs of the model within the declared tolerance of the sixth point of the proof:
    an entry that fails that point has no row, which is known before the fits and not after them.
    """
    if not isinstance(cost, dict) or cost.get("schema") != COST_SCHEMA or cost.get("plan_sha256") != plan_sha256:
        return (f"it is no {COST_SCHEMA} record of the plan {plan_sha256[:16]} that the tree holds: the cost of a changed "
                "plan is measured again")
    if cost.get("level_within_declared_tolerance") is not True:
        return ("its quick check did not find the inputs of the model within the declared tolerance of the sixth point "
                "of the proof (level_within_declared_tolerance is "
                f"{json.dumps(cost.get('level_within_declared_tolerance'))}): every entry would fail that point after its "
                "fit. The cost that is approved is that of make check-i18 on the Spark with its case level passed")
    return None


def command_approve(ctx, args):
    cost = read_json(args.cost)
    refused = cost_refusal(cost, ctx["plan"]["sha256"])
    if refused:
        raise JobError(f"{args.cost} is not approved: {refused}")
    measured = cost.get("hosts", {}).get(args.fits_host) or {}
    route = args.dmrs_route or measured.get("dmrs_route")
    if route not in records.DMRS_ROUTES:
        raise JobError("the cost names no route of the DM-RS on the host of the fits: name it with --dmrs-route")
    platform = args.jax_platform or measured.get("jax_platform")
    if platform not in records.PLATFORMS:
        raise JobError("the cost names no platform of JAX on the host of the fits: its quick check has not passed there, "
                       "or name it with --jax-platform")
    approval = records.approval_of(ctx["plan"]["sha256"], cost, args.by, fr.utc_now(), args.fits_host, route, args.jobs,
                                   args.note, platform)
    fr.write_json(APPROVAL, approval)
    print(f"trained_filter: the cost of the plan {ctx['plan']['sha256'][:16]} is approved by {args.by}: the fits on the "
          f"{args.fits_host} by JAX on {platform}, {args.jobs} side by side, the DM-RS of the trainer by the route {route} "
          f"({fr.shown(APPROVAL)}). Commit it with the step, push, and pull on the host of the fits")
    return 0


def command_take(ctx, args):
    target = ctx["fits_dir"]
    target.mkdir(parents=True, exist_ok=True)
    words = take_command(args.source, target)
    log = target / "take.log"
    status, last = fr.run_logged(words, log, 7200)
    need(status, last, log, "rsync of the directory of the fits")
    _, held = taken(ctx)
    print(f"trained_filter: {held['files']} files of {held['host']} are in {fr.shown(target)}, each with the hash of its "
          "list. Next: python scripts/trained_filter.py run")
    return 0


def command_status(ctx, args):
    command_plan(ctx, args)
    for name in STAGES[:-1]:
        if name == "lower":
            # An entry is lowered inside its proof, so this stage leaves no record of its own and a line of it
            # could only say "not done", behind a finished job as well. The line of the proof says both.
            continue
        path = stage_record(ctx, name)
        print(f"  stage {name}: " + ("done" if path.is_file() else "not done"))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", type=Path, default=None)
    parser.add_argument("--host", help="the name of the host profile to read (default: the name of this host)")
    parser.add_argument("--station", help="USER@HOST:CHECKOUT of the host of the fits, for the commands that the plan "
                                          "prints (default: the environment variable ISAC_STATION)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("status")
    dmrs = commands.add_parser("dmrs")
    approve = commands.add_parser("approve")
    approve.add_argument("--by", required=True)
    approve.add_argument("--cost", required=True, type=Path, help="cost.json of make check-i18 on the Spark")
    approve.add_argument("--fits-host", default="station", choices=records.HOSTS)
    approve.add_argument("--dmrs-route", choices=records.DMRS_ROUTES)
    approve.add_argument("--jax-platform", choices=records.PLATFORMS,
                         help="the platform of JAX of the fits (default: the one that the cost measured on their host)")
    approve.add_argument("--jobs", type=int, default=1, help="how many fits run side by side")
    approve.add_argument("--note")
    fits = commands.add_parser("fits")
    fits.add_argument("--jobs", type=int, default=0)
    take = commands.add_parser("take")
    take.add_argument("--source", required=True, help="HOST:DIR of results/runs/i18-fits-<plan hash> on the host of the fits")
    run = commands.add_parser("run")
    run.add_argument("--no-timed", action="store_true", help="leave the timed pair for a later start")
    for command in (dmrs, fits, run):
        command.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    for command in (fits, run):
        command.add_argument("--allow-uncommitted", action="store_true",
                             help="start on a tree that is not committed: recorded with what Git reports")
    args = parser.parse_args(argv)
    try:
        ctx = resolve(args.study, host_profile(args.host) if args.host else None)
        return {"plan": command_plan, "status": command_status, "dmrs": command_dmrs, "approve": command_approve,
                "fits": command_fits, "take": command_take, "run": command_run}[args.command](ctx, args)
    except (JobError, fr.JobError, records.FilterRecordError, cp.CampaignError, ws.WorkshopError, ValueError,
            OSError) as error:
        print(f"trained_filter: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
