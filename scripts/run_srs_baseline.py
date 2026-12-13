#!/usr/bin/env python3
"""The job of workshop step I-08: the released SRS chain as the baseline (selector srs_sdk_baseline).

A lean pass of Sprints 6.15 and 6.7. The released chain is the detection of the pinned NVIDIA
Aerial ISAC SDK. It runs in an environment of its own, isac-sdk, from its own command, on a
trace that its own writer wrote, and the two environments exchange files: nothing of the SDK is
installed in isac, and the package of this project is never imported there. This tool makes
that environment, proves it, and runs the job of the step on what the accepted job of I-07 kept.
It launches no receiver and reads training and validation entries only.

    python scripts/run_srs_baseline.py env                 make isac-sdk from an export of the pinned commit
    python scripts/run_srs_baseline.py verify              the pin, every installed file, the SDK's own tests
    python scripts/run_srs_baseline.py plan                what the job would run; launches nothing
    python scripts/run_srs_baseline.py run --cost FILE     run or resume the job
    python scripts/run_srs_baseline.py status

The job proves the environment first, once, into verify.json. Then eight stages for each cell,
each of which ends with one record, is never run twice and overwrites nothing:

  export    the validation occasions of the cell from the kept job of I-07, one directory for
            each member of the pair, and the least squares formed again from every grid, held
            against the kept one bit for bit                                         export.json
  trace     baselines/aerial_isac_sdk/to_trace.py, in isac-sdk: the SDK's own writer    trace.json
  shipped   the arm as_shipped: the command of the SDK's walkthrough, as it is      as_shipped.json
  point     the arm at_point: the search of cfar.pfa on the validation negatives, and the
            record that freezes it, with its hash. No positive is read before it    at_point.json
  detect    after the freeze: at_point on the positives, the described point, the controls
                                                                                     detect.json
  timing    the time of an interval as the SDK's own real-time replay states it      timing.json
  chain     the delay-Doppler chain of this project, fitted and thresholded on the same
            occasions; its artifacts name the hash of at_point.json                   chain.json
  rows      the rows of F4 and of the cell srs of F3, the oracle, the floors, the pairs  rows.json

When both cells have their rows the job writes srs_baseline.json and registry.json.

The quick check of the step, make check-i08, runs the smallest instance of this job with --probe
inside its run directory, on a few entries of the same kept job, and writes cost.json. The job
starts with that record. It holds the host by rule G5 of the guard while it runs, and it is in
no gate: make accept-i08 reads what it left.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import channel_sources as cs  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import check_pins  # noqa: E402
import source_stage as kept_tool  # noqa: E402
from source_stage import Host, JobError, digest, line_fit, printable, read_json, set_aside, shown, utc_now, write_once  # noqa: E402

STUDY = "experiments/infocom_ws/baseline/baseline.json"
JOB_SCHEMA = "ws-baseline-job/v1"
COST_SCHEMA = "srs-baseline-cost/v1"
SDK_RUN_SCHEMA = "baseline-sdk-run/v1"
STAGES = ("export", "trace", "shipped", "point", "detect", "timing", "chain", "rows")
RECORDS = {"export": "export.json", "trace": "trace.json", "shipped": "as_shipped.json", "point": "at_point.json",
           "detect": "detect.json", "timing": "timing.json", "chain": "chain.json", "rows": "rows.json"}
VERIFY_FILE, RECORD_FILE, REGISTRY_FILE = "verify.json", "srs_baseline.json", "registry.json"
CASES = ("negatives", "positives")
SIZING = "sizing"
# The job of this step refuses an occasion of which the executing backend produced no estimate: its kept job of
# I-07 dropped none. A unit of the campaign (I-15) replays the occasions again and sets this, so that such an
# occasion takes its time of arrival from the other backend of the replay and is counted in the export.
TOA_FALLBACK = False
# A run of the SDK that has its record is read and not run again, whatever its status: so the job of this step was
# accepted. A unit of the campaign sets this. A run that ended without its results document, in a group whose caller
# stops on such a run, is then no record of the unit (rule 33 of the testing page): it is set aside with its log and
# made again at the next start, as the job of I-08.5 does. The runs as shipped are read as before: there the answer
# of the SDK about its intervals is the outcome.
RUN_AGAIN = False
RESULTS = "observations.json"
IGNORED = ("__pycache__", ".pytest_cache")
SKIPPED = re.compile(r"(\d+) snapshots skipped")
PROBE = r"""
import importlib.metadata, importlib.util, json, platform, sys
import aerial_isac, aerial_isac.pipeline, aerial_isac.sensing
made = {"python": platform.python_version(), "executable": sys.executable, "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "packages": {module.__name__.split(".")[-1]: str(__import__("pathlib").Path(module.__file__).resolve().parent)
                     for module in (aerial_isac.pipeline, aerial_isac.sensing)},
        "sdk": importlib.metadata.version("aerial-isac-sdk"),
        "imports_this_project": importlib.util.find_spec("ocudu_cuda_isac") is not None, "installed": {}}
for name in sys.argv[1:]:
    try:
        made["installed"][name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        made["installed"][name] = None
try:
    import torch
    made["torch"] = {"version": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
                     "cuda": torch.version.cuda,
                     "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
except Exception as error:
    made["torch"] = {"version": None, "error": repr(error)}
print("PROBE " + json.dumps(made, sort_keys=True))
"""


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launch(command, log, timeout, env=None, cwd=None):
    """One command with its output in a log. Returns (status, its last line as printable text)."""
    command = [str(word) for word in command]
    with open(log, "wb") as stream:
        stream.write((shlex.join(command) + "\n").encode())
        stream.flush()
        try:
            status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, env=env, cwd=cwd,
                                    check=False).returncode
        except subprocess.TimeoutExpired:
            status = 124
        except OSError as error:
            stream.write(f"{type(error).__name__}: {error}\n".encode())
            status = 127
    text = Path(log).read_text(errors="replace").strip().splitlines()
    return status, printable(text[-1] if len(text) > 1 else "")


def located(path):
    """A path that a record names as shown(): relative to the checkout, or absolute outside it."""
    return Path(path) if Path(path).is_absolute() else ROOT / path


def said(log):
    """What a command printed, without the line that names it."""
    return "\n".join(Path(log).read_text(errors="replace").splitlines()[1:])


def sdk_env():
    """The environment of a process of isac-sdk: nothing of isac or of a caller's interpreter reaches it."""
    env = {key: value for key, value in os.environ.items()
           if key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP", "PIP_CONSTRAINT")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    return env


# ---------------------------------------------------------------- the environment of the SDK
class Sdk:
    """Where the pinned SDK is on this host: its lock entry, its worktree, its export and its environment."""

    def __init__(self, study):
        self.study = study["sdk"]
        self.item = check_pins.load_lock(ROOT)[sb.SDK_NAME]
        self.commit = self.item["commit"]
        self.worktree = ROOT / self.item["path"]
        self.export = ROOT / self.study["export_root"] / f"{sb.SDK_NAME}-{self.commit[:12]}"
        self.environment = ROOT / self.study["environment"]
        self.python = self.environment / "bin" / "python"
        self.command = self.environment / "bin" / self.study["command"]
        self.detection_file = self.export / self.study["detection_file"]
        self.adapter = ROOT / self.study["adapter"]


def ignored(relative):
    return any(part in IGNORED or part.endswith(".egg-info") for part in Path(relative).parts)


def listing_of(tree):
    """The files of the pinned source: those that Git tracks where the tree is a worktree, every file otherwise."""
    tree = Path(tree)
    if (tree / ".git").exists():
        listed = subprocess.run(["git", "-C", str(tree), "ls-files", "-z"], capture_output=True, check=False)
        if listed.returncode != 0:
            raise JobError(f"git does not list the files of {shown(tree)}: {printable(listed.stderr.decode(errors='replace'))}")
        names = [name for name in listed.stdout.decode().split("\0") if name]
    else:
        names = [path.relative_to(tree).as_posix() for path in tree.rglob("*")
                 if not ignored(path.relative_to(tree)) and path.relative_to(tree).parts[0] != ".git"]
    return sorted(name for name in names if (tree / name).is_file())


def hashes_under(tree, prefix=""):
    """Every file under a tree that is no cache of an interpreter: {prefix + relative path: sha256}."""
    tree = Path(tree)
    return {prefix + path.relative_to(tree).as_posix(): digest(path) for path in sorted(tree.rglob("*"))
            if path.is_file() and not ignored(path.relative_to(tree))}


def make_export(sdk, say=print):
    """An export of the pinned commit under the build directory: the files that the pin tracks, copied."""
    if not sdk.worktree.is_dir() or not listing_of(sdk.worktree):
        raise JobError(f"{shown(sdk.worktree)} holds no source: fetch the locked sources first (make hydrate)")
    names = listing_of(sdk.worktree)
    if sdk.export.is_dir():
        found = sb.compare_files({name: digest(sdk.worktree / name) for name in names}, hashes_under(sdk.export))
        try:
            sb.check_files(found, "the export of the pinned commit")
        except sb.BaselineError as error:
            raise JobError(f"{error}. Remove {shown(sdk.export)} and {shown(sdk.environment)} and run make baseline-env "
                           "again") from None
        say(f"  export: {shown(sdk.export)} holds the {found['compared']} files of the pin")
        return found
    partial = sdk.export.with_name(sdk.export.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    for name in names:
        target = partial / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sdk.worktree / name, target)
    os.replace(partial, sdk.export)
    say(f"  export: {len(names)} files of the commit {sdk.commit[:12]} copied to {shown(sdk.export)}")
    return {"compared": len(names), "differing": [], "missing": [], "extra": []}


def make_environment(study, base=None, pip_args=(), say=print):
    """isac-sdk from an export of the pinned commit, installed as the SDK's README says, at its own pins."""
    sdk = Sdk(study)
    log = ROOT / "build" / "baseline-env"
    log.mkdir(parents=True, exist_ok=True)
    status, last = launch([sys.executable, ROOT / "scripts/check_pins.py", "--worktrees", "--only", sb.SDK_NAME],
                          log / "pins.log", 600)
    if status != 0:
        raise JobError(f"the pin of {sb.SDK_NAME} does not verify: {last}")
    say(f"  pin: {last}")
    make_export(sdk, say)
    if not (sdk.environment / "pyvenv.cfg").is_file():
        if sdk.environment.exists():
            raise JobError(f"{shown(sdk.environment)} exists and is no environment: remove it and run again")
        status, last = launch([base or sys.executable, "-m", "venv", "--prompt", sdk.environment.name, sdk.environment],
                              log / "venv.log", 600, sdk_env())
        if status != 0:
            raise JobError(f"the environment was not created: {last} ({shown(log / 'venv.log')})")
    command = [sdk.python, "-m", "pip", "install", "--disable-pip-version-check", *pip_args, "-c",
               sdk.export / sdk.study["constraints"], "-e", f"{sdk.export}[{sdk.study['extra']}]", "pytest"]
    say("  pip: " + shlex.join(str(word) for word in command))
    status, last = launch(command, log / "pip.log", 3600, sdk_env())
    if status != 0:
        raise JobError(f"the SDK was not installed: {last} ({shown(log / 'pip.log')})")
    say(f"  installed: {last}")
    return sdk


def requirements_of(path):
    """The versions that the SDK's own requirements file pins: {name: version}."""
    pinned = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        found = re.fullmatch(r"\s*([A-Za-z0-9_.-]+)==([^\s#;]+)\s*(#.*)?", line)
        if found:
            pinned[found.group(1).lower()] = found.group(2)
    return pinned


def probe(sdk, log, names=()):
    """What the interpreter of isac-sdk says of itself and of the SDK it imports."""
    status, last = launch([sdk.python, "-I", "-c", PROBE, *names], log, 600, sdk_env())
    lines = [line for line in said(log).splitlines() if line.startswith("PROBE ")]
    if status != 0 or not lines:
        raise JobError(f"the environment {shown(sdk.environment)} does not import the SDK: {last} ({shown(log)}). Make it "
                       "with make baseline-env")
    return json.loads(lines[-1][6:])


def installed_files(facts):
    """The files that the environment imports as aerial_isac, under the names they have in the pin."""
    made = {}
    for name, root in sorted(facts["packages"].items()):
        made.update(hashes_under(root, f"src/aerial_isac/{name}/"))
    return made


def verify(study, directory, tests=True, say=print):
    """Prove the environment against the pin. Returns the baseline-verify/v1 record, passed or not."""
    sdk, directory = Sdk(study), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, ROOT / "scripts/check_pins.py", "--worktrees", "--only", sb.SDK_NAME]
    status, last = launch(command, directory / "pins.log", 600)
    pins = {"command": [shown(word) if isinstance(word, Path) else str(word) for word in command[1:]], "status": status,
            "line": last}
    names = listing_of(sdk.worktree) if sdk.worktree.is_dir() else []
    pinned = {name: digest(sdk.worktree / name) for name in names}
    wanted = requirements_of(sdk.worktree / sdk.study["constraints"]) if names else {}
    facts = probe(sdk, directory / "probe.log", sorted(wanted))
    prefixes = tuple(f"src/aerial_isac/{name}/" for name in facts["packages"])
    files = sb.compare_files({name: value for name, value in pinned.items() if name.startswith(prefixes)},
                             installed_files(facts))
    files["sha256"] = sb.sha256_of(installed_files(facts))
    files["roots"] = {name: shown(root) for name, root in sorted(facts["packages"].items())}
    export = sb.compare_files(pinned, hashes_under(sdk.export)) if sdk.export.is_dir() else \
        {"compared": 0, "differing": [], "missing": sorted(pinned), "extra": []}
    export["path"] = shown(sdk.export)
    installed = {name: version for name, version in facts["installed"].items() if version is not None}
    requirements = {"file": sdk.study["constraints"], "sha256": pinned.get(sdk.study["constraints"]),
                    "pinned": {name: wanted[name] for name in sorted(installed)}, "installed": installed,
                    "not_installed": sorted(name for name, version in facts["installed"].items() if version is None),
                    "differing": [{"name": name, "pinned": wanted[name], "installed": installed[name].split("+")[0]}
                                  for name in sorted(installed) if installed[name].split("+")[0] != wanted[name]]}
    declared = [item["test"] for item in sdk.study["tests_expected_to_fail"]]
    ran = {"command": None, "status": None, "passed": 0, "failed": 0, "skipped": 0, "errors": 0, "seconds": None,
           "summary": "the SDK's own tests were not run", "failures": [], "declared_to_fail": declared, "undeclared": []}
    if tests:
        command = [sdk.python, *sdk.study["tests"], "-p", "no:cacheprovider"]
        begun = time.monotonic()
        status, last = launch(command, directory / "tests.log", sdk.study["tests_timeout_s"], sdk_env(), cwd=sdk.export)
        text = said(directory / "tests.log")
        counted = sb.parse_pytest(text) or {"passed": 0, "failed": 0, "skipped": 0, "errors": 0, "summary": last}
        failures = sorted({printable(line.split(" ", 1)[1].split(" - ")[0], 300) for line in text.splitlines()
                           if line.startswith(("FAILED ", "ERROR "))})
        ran = dict(counted, command=[shown(sdk.python), *command[1:]], status=status, seconds=time.monotonic() - begun,
                   cwd=shown(sdk.export), failures=failures, declared_to_fail=declared,
                   undeclared=[name for name in failures if name not in declared])
    record = {"schema": sb.VERIFY_SCHEMA, "index": sb.INDEX,
              "sdk": {"name": sb.SDK_NAME, "commit": sdk.commit, "url": sdk.item["url"], "version": facts["sdk"],
                      "path": sdk.item["path"]},
              "pins": pins, "files": files, "export": export, "requirements": requirements, "tests": ran,
              "environment": {"path": shown(sdk.environment), "python": facts["python"], "torch": facts["torch"],
                              "imports_this_project": facts["imports_this_project"],
                              "isolated": facts["prefix"] != facts["base_prefix"],
                              "detection_file": {"path": sdk.study["detection_file"],
                                                 "sha256": pinned.get(sdk.study["detection_file"])}},
              "host": platform.node(), "utc": utc_now(), "passed": False, "reasons": []}
    if facts["imports_this_project"]:
        record["reasons"].append("the environment of the SDK imports the package of this project: the two exchange files")
    if not record["environment"]["isolated"]:
        record["reasons"].append("the environment of the SDK is no virtual environment of its own")
    if record["environment"]["detection_file"]["sha256"] is None:
        record["reasons"].append(f"the pin holds no {sdk.study['detection_file']}")
    record["passed"] = not record["reasons"]
    problem = sb.check(lambda: sb.check_verify(record, sdk.commit))
    if problem:
        record["reasons"].insert(0, problem)
        record["passed"] = False
    say(f"  verify: {files['compared']} imported files and {export['compared']} files of the export compared with the "
        f"pin {sdk.commit[:12]}, {len(files['differing']) + len(export['differing'])} differ; tests: {ran['summary']}; "
        + ("passed" if record["passed"] else f"NOT passed: {record['reasons'][0]}"))
    return record


# ---------------------------------------------------------------- the plan
def source_of(study, source=None):
    """The accepted job of I-07 that this step reads: (its plan or None, its directory, whether the directory holds it).

    The job is named by the hash of its plan, as the card of the step names it. Its study file
    is held against the hash that this study names: that file is an input of that plan and is
    not edited. Nothing of the kept job enters the hash of this plan, so that a plan can be shown
    on a host without the job.
    """
    job_of = study["job_of"]
    if digest(ROOT / job_of["study"]) != job_of["study_sha256"]:
        raise JobError(f"{job_of['study']} has another hash than {job_of['study_sha256'][:16]}, which the study of this "
                       f"step names: the accepted job of {sb.SOURCE_INDEX} was run on that file, and it is not edited")
    directory = Path(source) if source else ROOT / "results" / "runs" / f"i07-sources-{job_of['plan_sha256_16']}"
    if not (directory / "job.json").is_file():
        return None, directory, False
    kept = read_json(directory / "job.json").get("plan") or {}
    if kept.get("sha256") != cs.sha256_of({key: value for key, value in kept.items() if key != "sha256"}):
        raise JobError(f"{shown(directory)} holds a plan that does not have the hash it names")
    if kept.get("mode") != "job" or (kept.get("study") or {}).get("sha256") != job_of["study_sha256"] \
            or kept["sha256"][:16] != job_of["plan_sha256_16"]:
        raise JobError(f"{shown(directory)} holds the job of the plan {str(kept.get('sha256'))[:16]} in the mode "
                       f"{kept.get('mode')!r}, and the study of this step names the accepted job of the plan "
                       f"{job_of['plan_sha256_16']}")
    if not kept_tool.complete(kept, directory):
        raise JobError(f"the job of {sb.SOURCE_INDEX} in {shown(directory)} is not complete")
    return kept, directory, True


def resolve(study_path=None, probe=False):
    """Everything the job is made of, resolved and hashed, before anything is launched. Returns (plan, study, protocol)."""
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import srs_baseline as evaluator
    from ocudu_cuda_isac.sensing import features

    study_path = Path(study_path or ROOT / STUDY)
    study = sb.check_study(read_json(study_path))
    protocol = ws.load_json(ROOT / study["records"] / ws.PROTOCOL_FILE)
    lock = check_pins.load_lock(ROOT)[sb.SDK_NAME]
    budget_of = study["chain"]["budget_of"]
    budget = dict(read_json(ROOT / budget_of["study"])["budget"][budget_of["chain"]])
    if probe:
        budget["min_per_class"] = study["probe"]["min_per_class"]
    occasions = study["interval"]["occasions"]
    made = {}
    for name, chosen in study["cells"].items():
        profile = cells.load(name)
        try:
            resource = evaluator.resource_of(profile)
        except evaluator.ExportError as error:
            raise JobError(str(error)) from None
        period_ns = evaluator.occasion_period_ns(resource)
        region = sb.search_region(resource["srs"]["pilots"], resource["srs"]["comb_size"], resource["carrier"]["scs_hz"],
                                  study["search_region"]["delay_bound_ns"], period_ns * 1e-9)
        specs = {stage: {window["tag"]: evaluator.spec_of(sb.CELL_SHORT[name], window["tag"], window["occasions"], resource,
                                                         study["chain"], region["delay_bins"], stage)
                         for window in study["windows"]} for stage in (sb.STAGE, study["oracle_stage"])}
        made[name] = {
            "cell": name, "short": sb.CELL_SHORT[name], "set": chosen["set"], "profile_sha256": cells.profile_sha256(profile),
            "resource": resource, "search_region": region,
            "interval": {"occasions": occasions, "period_ms": period_ns / 1e6, "duration_ms": occasions * period_ns / 1e6,
                         "member_period_s": (1 + study["trace"]["gap_intervals"]) * occasions * period_ns / 1e9},
            "specs": specs,
            "spec_sha256": {stage: {tag: features.spec_sha256(spec) for tag, spec in tags.items()}
                            for stage, tags in specs.items()}}
    plan = {"schema": JOB_SCHEMA, "index": sb.INDEX, "mode": "probe" if probe else "job",
            "study": {"path": shown(study_path), "sha256": digest(study_path)},
            "source": {"index": sb.SOURCE_INDEX, "study_sha256": study["job_of"]["study_sha256"],
                       "plan_sha256_16": study["job_of"]["plan_sha256_16"]},
            "sdk": {"name": sb.SDK_NAME, "commit": lock["commit"], "url": lock["url"]},
            "protocol": {"protocol": protocol["protocol"], "version": protocol["version"], "status": protocol["status"]},
            "group": study["group"], "take": study["probe"]["entries"] if probe else None,
            "sizes": study["probe"]["sizes"] if probe else None, "budget": budget,
            "budget_sha256": sb.sha256_of({"chain": budget_of["chain"], "budget": budget, "windows": study["windows"],
                                           "static": study["chain"]["static"]}),
            "cells": made}
    plan["sha256"] = sb.sha256_of(plan)
    return plan, study, protocol


def default_job(plan):
    return ROOT / "results" / "runs" / f"i08-baseline-{plan['sha256'][:16]}"


def binding_of(plan):
    """What a cost binds of a plan: the study, the pin of the SDK and the cells. Nothing that a host measured."""
    return sb.sha256_of({"index": plan["index"], "study_sha256": plan["study"]["sha256"], "sdk": plan["sdk"]["commit"],
                         "cells": {name: item["profile_sha256"] for name, item in plan["cells"].items()}})


def describe(plan, study, job, source=None, say=print):
    """What the job would run. Returns the things of this host that it needs and that are missing, as text."""
    sdk = Sdk(study)
    kept, directory, present = source_of(study, source)
    say(f"run_srs_baseline: plan {plan['sha256'][:16]} ({plan['mode']}), study {plan['study']['path']} "
        f"{plan['study']['sha256'][:16]}, protocol {plan['protocol']['protocol']} {plan['protocol']['version']}")
    say(f"  job directory: {shown(job)}")
    say(f"  reads: the job of {sb.SOURCE_INDEX} of the plan {plan['source']['plan_sha256_16']} in {shown(directory)}, "
        + ("present and complete" if present else "NOT on this host"))
    say(f"  SDK: {sb.SDK_NAME} at {sdk.commit[:12]}; export {shown(sdk.export)} "
        + ("exists" if sdk.export.is_dir() else "is NOT made") + f"; environment {shown(sdk.environment)} "
        + ("exists" if sdk.python.is_file() else "is NOT made: make baseline-env"))
    for name, item in plan["cells"].items():
        region, interval = item["search_region"], item["interval"]
        say(f"  {name}: set {item['set']}, interval of {interval['occasions']} occasions, {interval['duration_ms']:g} ms, "
            f"one member every {interval['member_period_s']:g} s of the trace; search region {region['delay_bins']} delay "
            f"bins of {region['delay_resolution_ns']:.2f} ns, {region['delay_ns'][0]:.1f} to {region['delay_ns'][1]:.1f} ns, "
            f"and {region['doppler_hz'][0]:g} to {region['doppler_hz'][1]:g} Hz; windows "
            + ", ".join(f"{window['tag']} ({window['occasions']} occasions, {window['role']})" for window in study["windows"]))
    say(f"  arms: as_shipped {shlex.join(study['arms']['as_shipped']['flags'])}; at_point changes "
        f"{', '.join(study['arms']['at_point']['changes'])}; controls "
        + (", ".join(control["id"] for control in study["controls"]) or "none")
        + f"; time of arrival from {study['trace']['time_of_arrival']}; device {study['run']['device']}")
    if plan["mode"] == "probe":
        say(f"  quick job: {plan['take']} entries of each cell, runs of {plan['sizes']} members, "
            f"{study['probe']['bisections']} bisections of a search where the job has "
            f"{study['arms']['at_point']['search']['bisections']}")
    missing = []
    if not present:
        missing.append(f"the job of {sb.SOURCE_INDEX}")
    if not sdk.python.is_file():
        missing.append("the environment isac-sdk")
    return missing


# ---------------------------------------------------------------- one cell of a job
class Cell:
    """What the stages of one cell share."""

    def __init__(self, plan, study, name, job, source, say):
        self.plan, self.study, self.name, self.say = plan, study, name, say
        self.item, self.job, self.directory = plan["cells"][name], Path(job), Path(job) / name
        self.short, self.quick = self.item["short"], plan["mode"] == "probe"
        self.sdk, self.source_dir = Sdk(study), Path(source)
        self.resource, self.region, self.interval = self.item["resource"], self.item["search_region"], self.item["interval"]
        self._source, self._exports = None, {}

    def record(self, stage):
        return self.directory / RECORDS[stage]

    def source(self):
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator

        if self._source is None:
            try:
                self._source = evaluator.Source(self.source_dir, self.name)
            except evaluator.ExportError as error:
                raise JobError(str(error)) from None
        return self._source

    def rows(self, group):
        return self.source().rows(group, (self.plan["take"] or {}).get(group))

    def exported(self, case):
        """The export of one member of the pair: (its record, the times of arrival of each member in ns)."""
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator

        if case not in self._exports:
            self._exports[case] = evaluator.read_export(self.directory / "export" / case)
        return self._exports[case]

    def close(self):
        if self._source is not None:
            self._source.close()


def fresh(cell, *paths):
    """Set aside what an interrupted stage left in the places it writes."""
    for path in paths:
        moved = set_aside(path)
        if moved:
            cell.say(f"  {cell.name}: an interrupted attempt was set aside as {moved.name}")


def stage_export(cell):
    from ocudu_cuda_isac.episodes import srs_baseline as evaluator

    out, begun = cell.directory, time.monotonic()
    fresh(cell, out / "export")
    rows = cell.rows(cell.plan["group"])
    backend = cell.source().replay["backends"]
    executing = read_json(cell.source_dir / "job.json")["plan"]["executing_backend"]
    if executing not in backend:
        raise JobError(f"{cell.name}: the job of {sb.SOURCE_INDEX} names the executing backend {executing!r} and kept no "
                       "estimate of it")
    try:
        path, sequence = cell.source().sequence()
        beside = next((name for name in sorted(backend) if name != executing), None) if TOA_FALLBACK else None
        record = evaluator.export(cell.source(), rows, out / "export", cell.study, cell.resource, executing,
                                  {"index": sb.SOURCE_INDEX, "plan_sha256_16": cell.plan["source"]["plan_sha256_16"],
                                   "job": shown(cell.source_dir), "set": cell.item["set"]}, beside)
    except evaluator.ExportError as error:
        raise JobError(f"{cell.name}: {error}") from None
    record.update(index=sb.INDEX, mode=cell.plan["mode"], plan_sha256=cell.plan["sha256"], set=cell.item["set"],
                  executing_backend=executing, sequence={"file": shown(path), "sha256": sequence},
                  resource=cell.resource, seconds=time.monotonic() - begun, utc=utc_now())
    write_once(cell.record("export"), record)
    control = record["control"]
    cell.say(f"  {cell.name} export: {record['entries']} entries, {record['occasions']['records']} occasions of both "
             f"members; the least squares formed again differs on {control['o2_differ']} of {control['o2_elements']} "
             f"elements of the kept one; scale {record['scale']['value']:.4g}; the time of arrival of a record, from "
             f"{record['time_of_arrival']['source']}, moves within an interval by "
             + ", ".join(f"{item['toa_span_within_an_interval_ns']['median']:.3g} ns in the median and "
                         f"{item['toa_span_within_an_interval_ns']['max']:.3g} ns at most ({name})"
                         for name, item in record["cases"].items()))


def stage_trace(cell):
    out, sdk, trace = cell.directory, cell.sdk, cell.study["trace"]
    export = read_json(cell.record("export"))
    wanted = {name: (name, None) for name in CASES}
    if cell.quick:
        wanted[SIZING] = ("negatives", cell.plan["sizes"][0])
    made = {}
    for name, (case, members) in wanted.items():
        where = out / "trace" / name
        if not (where / "trace.json").is_file():
            fresh(cell, where)
            command = [sdk.python, "-I", sdk.adapter / "to_trace.py", "--export", out / "export" / case, "--output-dir",
                       where] + (["--members", members] if members else [])
            begun = time.monotonic()
            status, last = launch(command, out / f"trace-{name}.log", sdk.study["timeout_s"], sdk_env())
            if status != 0 or not (where / "trace.json").is_file():
                raise JobError(f"{cell.name}: to_trace.py ended with status {status} on {name}: {last} "
                               f"({shown(out / f'trace-{name}.log')})")
            write_once(where / "seconds.json", {"seconds": time.monotonic() - begun})
        report = read_json(where / "trace.json")
        if report["export"]["sha256"] != export["cases"][case]["export_sha256"] \
                or digest(where / report["trace"]["file"]) != report["trace"]["sha256"]:
            raise JobError(f"{cell.name}: the trace {name} is not that of the export of this job")
        if not trace["rms_band"][0] <= report["rms_on_the_comb"] <= trace["rms_band"][1]:
            raise JobError(f"{cell.name}: the root mean square of a sample of the trace {name}, "
                           f"{report['rms_on_the_comb']:.3g}, lies outside the declared band")
        made[name] = {"directory": f"trace/{name}", "case": case, "members": report["members"],
                      "records": report["records"], "bytes": report["trace"]["bytes"], "sha256": report["trace"]["sha256"],
                      "rms_on_the_comb": report["rms_on_the_comb"], "round_trip": report["round_trip"],
                      "time_of_arrival_us": report["time_of_arrival_us"], "software": report["software"],
                      "report_sha256": digest(where / "trace.json"), "seconds": read_json(where / "seconds.json")["seconds"]}
    write_once(cell.record("trace"), {"schema": "srs-baseline-trace-stage/v1", "index": sb.INDEX, "cell": cell.name,
                                      "mode": cell.plan["mode"], "plan_sha256": cell.plan["sha256"], "traces": made,
                                      "adapter": {"file": shown(sdk.adapter / "to_trace.py"),
                                                  "sha256": digest(sdk.adapter / "to_trace.py")}, "utc": utc_now()})
    cell.say(f"  {cell.name} trace: " + ", ".join(
        f"{name} {item['records']} records in {item['bytes'] / 1e6:.0f} MB, round trip of "
        f"{item['round_trip']['records']} within "
        f"{item['round_trip']['largest_error_over_the_rounding_of_half_precision']:.3f} of the rounding"
        for name, item in made.items()))


# ---------------------------------------------------------------- a run of the SDK
def common_arguments(cell, trace):
    carrier = cell.resource["carrier"]
    return ["--capture", cell.directory / "trace" / trace / "srs_iq.trace", "--carrier-hz", repr(carrier["carrier_hz"]),
            "--scs-hz", repr(carrier["scs_hz"]), "-c", cell.sdk.detection_file]


def flags_of(settings):
    flags = []
    for name, value in settings.items():
        flags += [name] if value is True else [name, *(value if isinstance(value, list) else [value])]
    return flags


def point_flags(cell, pfa, extra=()):
    """The flags of at_point: those of as_shipped with the listed settings changed, and no other."""
    settings = sb.settings_of(cell.study["arms"]["as_shipped"]["flags"])
    settings["--cpi-slots"] = str(cell.interval["occasions"])
    settings["--snapshot-interval-s"] = repr(cell.interval["member_period_s"])
    settings["--pfa"] = pfa
    return flags_of(settings) + list(extra)


def run_sdk(cell, group, name, trace, flags, tool=None):
    """One run of a command of the SDK in a directory of its own. A run that has its record is read and not run again."""
    directory = cell.directory / "runs" / group / name
    if (directory / "run.json").is_file():
        kept = read_json(directory / "run.json")
        if not RUN_AGAIN or group == "as_shipped" or (kept["status"] == 0 and kept["results"]):
            return kept
    fresh(cell, directory)
    directory.mkdir(parents=True)
    sdk = cell.sdk
    command = [sdk.command, tool or sdk.study["detect"], *common_arguments(cell, trace), *flags, "--device",
               cell.study["run"]["device"], "-o", directory / "out"]
    begun = time.monotonic()
    status, last = launch(command, directory / "sdk.log", sdk.study["timeout_s"], sdk_env(), cwd=directory)
    seconds = time.monotonic() - begun
    results = directory / "out" / RESULTS
    skipped = SKIPPED.search(said(directory / "sdk.log"))
    record = {"schema": SDK_RUN_SCHEMA, "cell": cell.name, "group": group, "name": name, "trace": trace,
              "command": [str(word) for word in command], "flags": [str(word) for word in flags], "status": status,
              "last_line": last, "seconds": seconds, "log": shown(directory / "sdk.log"),
              "skipped_by_the_sdk": int(skipped.group(1)) if skipped else 0,
              "results": {"file": shown(results), "sha256": digest(results), "bytes": results.stat().st_size}
              if status == 0 and results.is_file() else None, "utc": utc_now()}
    write_once(directory / "run.json", record)
    return record


def print_config(cell, group, name, flags):
    """The effective configuration that the SDK prints for some flags: its own statement of what a run would use."""
    directory = cell.directory / "runs" / group
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / f"{name}.config.log"
    command = [cell.sdk.command, cell.sdk.study["detect"], *common_arguments(cell, "negatives"), *flags, "--print-config"]
    status, last = launch(command, log, cell.sdk.study["timeout_s"], sdk_env(), cwd=directory)
    text = said(log)
    try:
        if status != 0:
            raise ValueError(last)
        return json.loads(text[text.index("{"):]), [str(word) for word in command]
    except ValueError as error:
        raise JobError(f"{cell.name}: the SDK did not print its configuration for {name}: {error} ({shown(log)})") from None


def decisions_of(cell, run, case):
    """The results document of a run as decisions, one per member of its trace."""
    export, toa = cell.exported(case)
    results = read_json(located(run["results"]["file"]))
    members = export["members"]
    if run["trace"] == SIZING:
        members = members[:cell.plan["sizes"][0]]
    try:
        return sb.import_results(results, members, cell.interval["occasions"], cell.region,
                                 cell.resource["carrier"]["carrier_hz"], toa)
    except sb.BaselineError as error:
        raise JobError(f"{cell.name}: the results of {run['group']}/{run['name']} are refused: {error}") from None


def condition_counts(cell, decisions):
    """The decisions of an arm by noise level and clutter state: [detected, target-present, alerts, target-absent]."""
    conditions = {}
    for case in CASES:
        for member in cell.exported(case)[0]["members"]:
            condition = member.get("condition") or {}
            conditions[member["episode_id"]] = {"clutter": str(condition.get("clutter", "none")),
                                                "snr_db": condition.get("snr_db")}
    scores = [None if not item["eligible"] else 1.0 if item["alert"] else 0.0 for item in decisions]
    return sc.by_condition(scores, [item["label"] for item in decisions], [item["episode_id"] for item in decisions],
                           conditions, 0.5)


def shipped_interval(flags):
    named = sb.settings_of(flags)
    return int(named["--cpi-slots"]) if "--cpi-slots" in named else None


def stage_shipped(cell):
    study = cell.study
    flags = list(study["arms"]["as_shipped"]["flags"])
    configuration, command = print_config(cell, "as_shipped", "as_shipped", flags)
    runs = {case: run_sdk(cell, "as_shipped", case, case, flags) for case in CASES}
    decided, reason, counts = all(run["status"] == 0 and run["results"] for run in runs.values()), None, None
    if decided:
        try:
            counts = sb.counts_of([item for case in CASES for item in decisions_of(cell, runs[case], case)])
        except JobError as error:
            decided, reason = False, str(error)
    else:
        first = next(run for run in runs.values() if run["status"] != 0 or not run["results"])
        reason = (f"the SDK's own command, as shipped, decided on no interval of this trace and ended with status "
                  f"{first['status']}: {first['last_line']!r}. It asks for intervals of {shipped_interval(flags)} "
                  f"occasions, and a member holds {cell.interval['occasions']}")
    record = {"schema": sb.RUN_SCHEMA, "index": sb.INDEX, "arm": "as_shipped", "cell": cell.name, "set": cell.item["set"],
              "mode": cell.plan["mode"], "plan_sha256": cell.plan["sha256"], "state": "decided" if decided else "blocked",
              "reason": reason, "flags": flags, "from": study["arms"]["as_shipped"]["from"],
              "commands": [runs[case]["command"] for case in CASES], "configuration_command": command,
              "configuration": configuration,
              "detection_file": {"path": study["sdk"]["detection_file"], "sha256": digest(cell.sdk.detection_file)},
              "interval": {"occasions": shipped_interval(flags)}, "detection": counts,
              "runs": {case: {key: runs[case][key] for key in ("status", "last_line", "seconds", "log",
                                                               "skipped_by_the_sdk", "results")} for case in CASES},
              "utc": utc_now()}
    write_once(cell.record("shipped"), record)
    cell.say(f"  {cell.name} as_shipped: " + ("decided" if decided else f"blocked: {printable(reason, 240)}"))


def search_arm(cell, group, extra=()):
    """The declared search of cfar.pfa on the validation negatives for some flags: (operating point, search, counts)."""
    shipped = read_json(cell.record("shipped"))
    members = len(cell.exported("negatives")[0]["members"])
    try:
        point = sc.rule_point(members, cell.quick)
    except dm.DomainError as error:
        raise JobError(f"{cell.name}: {error}") from None
    counted = {}

    def evaluate(text):
        run = run_sdk(cell, group, f"search-{text}", "negatives", point_flags(cell, text, extra))
        if run["status"] != 0 or not run["results"]:
            raise JobError(f"{cell.name}: the SDK ended with status {run['status']} at cfar.pfa {text}: "
                           f"{run['last_line']} ({run['log']})")
        counted[text] = dict(sb.counts_of(decisions_of(cell, run, "negatives"))["target_absent"],
                             command=run["command"], seconds=run["seconds"], skipped_by_the_sdk=run["skipped_by_the_sdk"])
        return counted[text]["alerts"]

    # The quick job runs the same search with the fewer bisections that the study declares for it.
    declared = dict(cell.study["arms"]["at_point"]["search"])
    if cell.quick:
        declared["bisections"] = cell.study["probe"]["bisections"]
    try:
        found = sb.search_pfa(evaluate, float(shipped["configuration"]["cfar"]["pfa"]), declared, point["allowed"])
        found["declared"] = declared
    except (sb.BaselineError, KeyError, TypeError, ValueError) as error:
        raise JobError(f"{cell.name}: the search of {group} did not run: {error}") from None
    return point, found, counted


def stage_point(cell):
    study, listed = cell.study, list(cell.study["arms"]["at_point"]["changes"])
    shipped = read_json(cell.record("shipped"))
    export = read_json(cell.record("export"))
    point, found, counted = search_arm(cell, "at_point")
    chosen = found["pfa"] or found["steps"][0]["pfa"]
    flags = point_flags(cell, chosen)
    configuration, command = print_config(cell, "at_point", "at_point", flags)
    try:
        changed = sb.check_changed(sb.changed_settings(shipped["flags"], flags), listed)
        differing = sb.config_changes(shipped["configuration"], configuration, listed)
    except sb.BaselineError as error:
        raise JobError(f"{cell.name}: {error}") from None
    tally = counted[chosen]
    reason = None if found["met"] else (
        f"the rule of the operating point is not met within the declared search: at cfar.pfa {found['steps'][-1]['pfa']}, "
        f"its lower bound, {found['steps'][-1]['alerts']} of {tally['of']} validation negatives alert, and "
        f"{point['allowed']} are allowed")
    record = {
        "schema": sb.RUN_SCHEMA, "index": sb.INDEX, "arm": "at_point", "cell": cell.name, "set": cell.item["set"],
        "mode": cell.plan["mode"], "plan_sha256": cell.plan["sha256"], "state": "decided" if found["met"] else "blocked",
        "reason": reason, "flags": flags, "listed": listed, "changed": changed, "configuration_changes": differing,
        "configuration": configuration, "configuration_command": command,
        "detection_file": {"path": study["sdk"]["detection_file"], "sha256": digest(cell.sdk.detection_file)},
        "operating_point": dict(point, met=found["met"], alerts=tally["alerts"] if found["met"] else None,
                                eligible=tally["eligible"], skipped=tally["skipped"], pfa=found["pfa"]),
        "search": found,
        "commands": [counted[step["pfa"]]["command"] for step in found["steps"]],
        "negatives": {step["pfa"]: {key: counted[step["pfa"]][key] for key in ("of", "eligible", "skipped", "alerts",
                                                                              "quiet", "seconds")}
                      for step in found["steps"]},
        "interval": dict(cell.interval), "search_region": cell.region, "antennas": cell.resource["antennas"],
        "occasions": export["occasions"], "time_of_arrival": export["time_of_arrival"],
        "sdk": dict(cell.plan["sdk"]), "verify_sha256": digest(cell.job / VERIFY_FILE),
        "read_before_the_freeze": {"target_absent": True, "target_present": False,
                                   "what": "every run of the search read the trace of the target-absent members alone"},
        "frozen_utc": utc_now(), "frozen_monotonic_ns": time.monotonic_ns()}
    record["sha256"] = sb.sha256_of(record)
    write_once(cell.record("point"), record)
    cell.say(f"  {cell.name} at_point: {found['runs']} runs on {tally['of']} validation negatives; "
             + (f"cfar.pfa {found['pfa']} lets {tally['alerts']} alert where {point['allowed']} are allowed"
                + (f" (the {found['at_bound']} bound of the search)" if found["at_bound"] else "")
                if found["met"] else f"blocked: {reason}") + f"; frozen as {record['sha256'][:16]}")


def both_cases(cell, group, name, pfa, extra=()):
    """The decisions of both members of the pair at one value: the negatives of the search, and the positives now."""
    flags = point_flags(cell, pfa, extra)
    runs = {"negatives": run_sdk(cell, group, f"search-{pfa}", "negatives", flags),
            "positives": run_sdk(cell, group, f"positives-{pfa}", "positives", flags)}
    for case, run in runs.items():
        if run["status"] != 0 or not run["results"]:
            raise JobError(f"{cell.name}: the SDK ended with status {run['status']} on the {case} of {name}: "
                           f"{run['last_line']} ({run['log']})")
    decisions = [item for case in CASES for item in decisions_of(cell, runs[case], case)]
    path = cell.directory / "decisions" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in decisions), encoding="ascii")
    return {"pfa": pfa, "flags": flags, "commands": [runs[case]["command"] for case in CASES],
            "detection": sb.counts_of(decisions), "by_condition": condition_counts(cell, decisions),
            "decisions": {"file": f"decisions/{name}.jsonl", "sha256": digest(path), "lines": len(decisions)},
            "runs": {case: {key: runs[case][key] for key in ("status", "seconds", "log", "skipped_by_the_sdk", "results")}
                     for case in CASES}}


def stage_detect(cell):
    point = read_json(cell.record("point"))
    fresh(cell, cell.directory / "decisions")
    made = {"arms": {}, "points": {}, "controls": {}}
    if point["state"] == "decided":
        made["arms"]["at_point"] = both_cases(cell, "at_point", "at_point", point["search"]["pfa"])
    made["points"]["shipped_file"] = dict(
        both_cases(cell, "at_point", "shipped_file", point["search"]["steps"][0]["pfa"]),
        what=cell.study["points"]["shipped_file"],
        alerts_allowed=point["operating_point"]["allowed"])
    for control in cell.study["controls"]:
        rule, found, counted = search_arm(cell, control["id"], control["flags"])
        entry = {"what": control["what"], "added_flags": control["flags"], "search": found,
                 "operating_point": dict(rule, met=found["met"], pfa=found["pfa"], alerts=found["alerts"]),
                 "commands": [counted[step["pfa"]]["command"] for step in found["steps"]], "arm_of_a_pair": False}
        if found["met"]:
            entry.update(both_cases(cell, control["id"], control["id"], found["pfa"], control["flags"]))
        made["controls"][control["id"]] = entry
    write_once(cell.record("detect"), {"schema": "srs-baseline-detect/v1", "index": sb.INDEX, "cell": cell.name,
                                       "mode": cell.plan["mode"], "plan_sha256": cell.plan["sha256"],
                                       "baseline_record_sha256": point["sha256"], "after_the_freeze": True,
                                       "utc": utc_now(), **made})
    said_ = []
    for name, entry in [("at_point", made["arms"].get("at_point")), ("shipped_file", made["points"]["shipped_file"])] \
            + list(made["controls"].items()):
        if entry and "detection" in entry:
            present, absent = entry["detection"]["target_present"], entry["detection"]["target_absent"]
            said_.append(f"{name} at {entry['pfa']}: {present['detected']} of {present['eligible']} detected, "
                         f"{absent['alerts']} of {absent['eligible']} alerts")
        else:
            said_.append(f"{name}: no decision")
    cell.say(f"  {cell.name} detect: " + "; ".join(said_))


def stage_timing(cell):
    point, trace = read_json(cell.record("point")), read_json(cell.record("trace"))
    verified = read_json(cell.job / VERIFY_FILE)
    pfa = point["search"]["pfa"] or point["search"]["steps"][0]["pfa"]
    flags = point_flags(cell, pfa)
    replay = run_sdk(cell, "timing", "realtime", "negatives", flags, cell.sdk.study["realtime"])
    stated = sb.parse_per_cpi(said(located(replay["log"]))) if replay["status"] == 0 else None
    whole = run_sdk(cell, "at_point", f"search-{pfa}", "negatives", flags)
    points = [(trace["traces"]["negatives"]["members"], whole["seconds"])]
    if cell.quick:
        small = run_sdk(cell, "timing", "sizing", SIZING, flags)
        if small["status"] != 0:
            raise JobError(f"{cell.name}: the run of the smaller size ended with status {small['status']}: "
                           f"{small['last_line']} ({small['log']})")
        points.append((trace["traces"][SIZING]["members"], small["seconds"]))
    start, rate, how = line_fit(points)
    torch = verified["environment"]["torch"]
    runtime = (f"{sb.SDK_NAME} {verified['sdk']['version']} at {verified['sdk']['commit'][:12]}, torch "
               f"{torch.get('version')} on {cell.study['run']['device']}"
               + (f" ({torch.get('device')}, CUDA {torch.get('cuda')})" if torch.get("device") else "")
               + f", Python {verified['environment']['python']}, on {platform.node()}")
    record = {
        "schema": "srs-baseline-timing/v1", "index": sb.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
        "plan_sha256": cell.plan["sha256"], "flags": flags,
        "sdk_reported": None if stated is None else dict(
            stated, command=replay["command"], intervals=trace["traces"]["negatives"]["members"],
            what="the line per CPI of aerial-isac detect-realtime without pacing: the detection of one interval, as the "
                 "SDK times it after its own warm-up; reading the trace is outside it"),
        "realtime": {key: replay[key] for key in ("status", "last_line", "seconds", "log")},
        "process": {"runs": [{"intervals": x, "seconds": y} for x, y in points], "seconds_per_run": start,
                    "seconds_per_interval": rate, "fit": how,
                    "what": "the wall time of a run of aerial-isac detect-measured, which holds the start of the "
                            "interpreter and the reading of the trace"},
        "time_per_interval": {"seconds": stated["median_ms"] / 1e3 if stated else rate,
                              "source": "sdk_reported" if stated else "process", "runtime": runtime},
        "beside": "no latency of this project: its delay-Doppler chain has no native unit, and the staged call of the "
                  "pin's SRS estimator is a call in one process",
        "utc": utc_now()}
    write_once(cell.record("timing"), record)
    cell.say(f"  {cell.name} timing: " + (f"the SDK states {stated['median_ms']:.2f} ms per interval in the median, "
                                          f"{stated['p99_ms']:.2f} ms at the 99th percentile" if stated else
                                          f"the real-time replay gave no line ({replay['last_line']}); a run costs "
                                          f"{start:.1f} s and {1e3 * rate:.1f} ms per interval ({how})")
             + f"; {runtime}")


# ---------------------------------------------------------------- the chain of this project
def tally_of(scores, labels, level, expected):
    present = [value for value, label in zip(scores, labels) if label == 1]
    absent = [value for value, label in zip(scores, labels) if label == 0]
    return {"target_present": {"of": expected["present"], "eligible": len(present),
                               "skipped": expected["present"] - len(present),
                               "detected": sum(value > level for value in present),
                               "missed": sum(value <= level for value in present)},
            "target_absent": {"of": expected["absent"], "eligible": len(absent), "skipped": expected["absent"] - len(absent),
                              "alerts": sum(value > level for value in absent),
                              "quiet": sum(value <= level for value in absent)}}


def stage_chain(cell):
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import srs_baseline as evaluator
    from ocudu_cuda_isac.sensing import features, presence

    out, plan, study = cell.directory, cell.plan, cell.study
    baseline = read_json(cell.record("point"))
    if baseline["sha256"] != sb.sha256_of({key: value for key, value in baseline.items() if key != "sha256"}):
        raise JobError(f"{cell.name}: the record of at_point does not have the hash it names")
    fresh(cell, out / "chain")
    where, begun = out / "chain", time.monotonic()
    specs, oracle_specs = cell.item["specs"][sb.STAGE], cell.item["specs"][study["oracle_stage"]]
    accounts, occasions = {}, 0
    try:
        for role in ws.OPEN_GROUPS:
            rows = cell.rows(role)
            made, accounts[role], _ = evaluator.windows(cell.source(), rows, specs, cell.resource, cell.item["set"], sb.STAGE)
            occasions += 2 * sum(row["opportunities"] for row in rows)
            for tag, samples in made.items():
                presence.write_samples(where / "samples" / tag / f"{role}.jsonl", samples)
        _, oracle_account, answers = evaluator.windows(cell.source(), cell.rows(plan["group"]), oracle_specs, cell.resource,
                                                       cell.item["set"], study["oracle_stage"])
    except (evaluator.ExportError, presence.PresenceError, features.FeaturesError) as error:
        raise JobError(f"{cell.name}: the windows of the chain were not formed: {error}") from None
    seconds_windows = time.monotonic() - begun
    trainer = load_script("i08_train_presence", ROOT / "scripts" / "train_presence.py")
    heads, begun = [], time.monotonic()
    members = len(cell.rows(plan["group"]))
    for window in study["windows"]:
        tag = window["tag"]
        per_member = study["interval"]["occasions"] // window["occasions"]
        negatives = accounts[plan["group"]][tag]["target_absent"]
        try:
            point = sc.operating_point(negatives, window["common"], cell.quick) if window["common"] \
                else sc.rule_point(negatives, cell.quick)
        except dm.DomainError as error:
            raise JobError(f"{cell.name}: {error}") from None
        least = 1 if not point["resolved"] else min(point["negatives"], point["needed"] if point["ranked_at_target"]
                                                    else ws.EXPECTED_ALERTS)
        directory, config = where / "fits" / tag / "head", where / "fits" / tag / "head.settings.json"
        settings = dict(plan["budget"], schema=presence.SETTINGS_SCHEMA,
                        head_id=f"ws-{cell.short}-dd-srs-{tag}-{baseline['sha256'][:16]}",
                        threshold={"target_false_alarm": point["target"], "min_negatives": least})
        write_once(config, settings)
        paths = {role: where / "samples" / tag / f"{role}.jsonl" for role in ws.OPEN_GROUPS}
        try:
            trainer.train(paths["training"], paths["validation"], specs[tag], settings, directory)
            freeze = read_json(directory / "freeze.json")
            head = presence.open_artifact(directory / "artifact", freeze["artifact"]["sha256"])
            samples = presence.read_samples(paths["validation"])
            logits = dmx.score_dd(head, samples)
        except (presence.PresenceError, features.FeaturesError, dmx.DomainMatrixError) as error:
            raise JobError(f"{cell.name}: the head of the window {tag} was not fitted: {error}") from None
        scores = write_once(where / "scores" / f"{tag}.json", {
            "schema": dmx.SCORES_SCHEMA, "cell": cell.name, "chain": sb.CHAIN_PROJECT, "window": tag,
            "trained_on": sb.STAGE, "artifact_sha256": freeze["artifact"]["sha256"], "group": plan["group"],
            "windows": [row["window"] for row in samples], "labels": [row["label"] for row in samples],
            "pairs": [row["pair"] for row in samples], "logits": logits})
        write_once(where / "oracle" / f"{tag}.json", answers[tag])
        heads.append({
            "id": settings["head_id"], "cell": cell.name, "chain": sb.CHAIN_PROJECT, "window": tag,
            "role": window["role"], "occasions": window["occasions"], "windows_per_member": per_member,
            "trained_on": sb.STAGE, "directory": str(directory.relative_to(out)),
            "artifact_sha256": freeze["artifact"]["sha256"], "weights_sha256": freeze["artifact"]["weights_sha256"],
            "normalizer_sha256": freeze["artifact"]["normalizer_sha256"], "threshold": freeze["threshold"],
            "settings_sha256": freeze["settings_sha256"], "budget_sha256": plan["budget_sha256"],
            "spec_sha256": freeze["input"]["spec_sha256"], "columns": freeze["input"]["columns"],
            "samples": {role: freeze["manifests"][role]["samples_sha256"] for role in ws.OPEN_GROUPS},
            "fit": freeze["fit"], "reload": freeze["reload"], "frozen_utc": freeze["frozen_utc"],
            "frozen_monotonic_ns": freeze["frozen_monotonic_ns"], "operating_point": point,
            "expected": {"present": members * per_member, "absent": members * per_member},
            "scores": {"file": str(scores.relative_to(out)), "sha256": digest(scores)},
            "oracle": {"file": f"chain/oracle/{tag}.json", "sha256": digest(where / "oracle" / f"{tag}.json"),
                       "account": {key: oracle_account[tag][key] for key in ("members", "windows", "counts")}},
            "account": {role: accounts[role][tag] for role in ws.OPEN_GROUPS}})
    record = {"schema": "srs-baseline-chain/v1", "index": sb.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "baseline_record_sha256": baseline["sha256"],
              "baseline_frozen_utc": baseline["frozen_utc"],
              "fitted_after_the_freeze": all(head["frozen_utc"] >= baseline["frozen_utc"] for head in heads),
              "budget": plan["budget"], "budget_sha256": plan["budget_sha256"], "heads": heads,
              "reads": "the least squares on the comb of the SRS occasions, which the export of this job formed again "
                       "from the stored grid and held against the kept one bit for bit",
              "tool": "the function train of scripts/train_presence.py, the tool that Sprint 3.4 accepted, called in "
                      "this process",
              "seconds": {"windows": seconds_windows, "fits": time.monotonic() - begun, "occasions": occasions},
              "utc": utc_now(), "graded": False}
    write_once(cell.record("chain"), record)
    cell.say(f"  {cell.name} chain: " + ", ".join(
        f"{head['window']} {head['account']['training']['windows']} training and "
        f"{head['account'][plan['group']]['windows']} validation windows, threshold at "
        f"{head['threshold']['allowed']} of {head['threshold']['negatives']} negatives" for head in heads)
        + f"; artifacts name the record {baseline['sha256'][:16]} of at_point")


def stage_rows(cell):
    from fractions import Fraction

    from ocudu_cuda_isac.episodes import srs_baseline as evaluator

    out, plan, study = cell.directory, cell.plan, cell.study
    export, shipped, point = (read_json(cell.record(stage)) for stage in ("export", "shipped", "point"))
    found, timing, chain = (read_json(cell.record(stage)) for stage in ("detect", "timing", "chain"))
    conditions = sc.conditions_of({"episodes": cell.rows(plan["group"])})
    members = len(cell.exported("negatives")[0]["members"])

    def base(identifier, role, family, chain_name, arm, reads, state, reason, interval, rule, detection, by, made_of,
             acquisition, cells=(), stage=sb.STAGE):
        return sb.check_row({
            "schema": sb.ROW_SCHEMA, "id": identifier, "role": role, "family": family, "cells": list(cells),
            "cell": cell.name, "set": cell.item["set"], "group": plan["group"], "chain": chain_name, "arm": arm,
            "stage": stage, "reads": reads, "state": state, "reason": reason, "interval": interval,
            "search_region": cell.region, "antennas": cell.resource["antennas"], "occasions": export["occasions"],
            "operating_point": rule, "detection": detection, "by_condition": by, "acquisition": acquisition,
            "baseline_record_sha256": point["sha256"], "made_of": made_of, "label": sb.LABEL, "graded": False})

    interval = {key: cell.interval[key] for key in ("occasions", "period_ms", "duration_ms")}
    by_tag = {head["window"]: head for head in chain["heads"]}
    paired = next(window for window in study["windows"] if window["role"] == sb.FAMILY)
    acquired = by_tag[paired["tag"]]["account"][plan["group"]]["acquisition_us"]
    acquisition = {"window_ms": None if acquired is None else acquired / 1000.0, "occasions": paired["occasions"],
                   "windows_per_member": 1,
                   "what": "from the first sample of the interval to the end of its last, by the times of its occasions"}
    sdk_reads = ("the stored grid of the SRS symbol in an E3 trace, in half precision at the one scale of the cell; the "
                 "SDK despreads it with its own pilot")
    rows, pairs, refusals = [], [], []
    # The two arms of the baseline.
    for arm, record in (("as_shipped", shipped), ("at_point", point)):
        decided = found["arms"].get(arm) if arm == "at_point" else None
        made_of = {"record": RECORDS["shipped" if arm == "as_shipped" else "point"],
                   "sha256": digest(cell.record("shipped" if arm == "as_shipped" else "point")),
                   "flags": record["flags"], "changed": point["changed"] if arm == "at_point" else [],
                   "listed": point["listed"] if arm == "at_point" else [], "sdk": plan["sdk"]["commit"],
                   "detection_file_sha256": record["detection_file"]["sha256"]}
        if arm == "at_point" and record["state"] == "decided":
            rule = {key: record["operating_point"][key] for key in ("group", "negatives", "allowed", "target", "met",
                                                                     "alerts", "pfa")}
            rows.append(base(sb.row_id(cell.name, sb.CHAIN_SDK, arm), "F4", "F4", sb.CHAIN_SDK, arm, sdk_reads, "decided",
                             None, interval, rule, decided["detection"], decided["by_condition"], made_of, acquisition,
                             [sb.row_id(cell.name, sb.CHAIN_SDK, arm)]))
        elif arm == "as_shipped" and record["state"] == "decided":
            # The SDK decided on the members as shipped: its own interval is that of a member. It has no search.
            tally = record["detection"]["target_absent"]
            rule = {"group": plan["group"], "negatives": tally["of"], "allowed": point["operating_point"]["allowed"],
                    "target": None, "met": tally["alerts"] <= point["operating_point"]["allowed"],
                    "alerts": tally["alerts"], "pfa": str(record["configuration"]["cfar"]["pfa"])}
            rows.append(base(sb.row_id(cell.name, sb.CHAIN_SDK, arm), "F4", "F4", sb.CHAIN_SDK, arm, sdk_reads, "decided",
                             None, dict(interval, occasions=record["interval"]["occasions"]), rule, record["detection"],
                             None, made_of, acquisition, [sb.row_id(cell.name, sb.CHAIN_SDK, arm)]))
        else:
            rows.append(base(sb.row_id(cell.name, sb.CHAIN_SDK, arm), "F4", "F4", sb.CHAIN_SDK, arm, sdk_reads, "blocked",
                             record["reason"], dict(interval, occasions=record["interval"]["occasions"]), None, None, None,
                             made_of, None, [sb.row_id(cell.name, sb.CHAIN_SDK, arm)]))
    # The described point and the controls: rows beside the arms, arms of no pair.
    for role, name, entry in [("point", "shipped_file", found["points"]["shipped_file"])] \
            + [("control", name, entry) for name, entry in found["controls"].items()]:
        made_of = {"record": RECORDS["detect"], "sha256": digest(cell.record("detect")), "flags": entry.get("flags"),
                   "changed": [], "listed": [], "sdk": plan["sdk"]["commit"], "what": entry["what"]}
        if "detection" not in entry:
            rows.append(base(sb.row_id(cell.name, sb.CHAIN_SDK, role=role, name=name), role, "F4", sb.CHAIN_SDK, name,
                             sdk_reads, "blocked", "the rule of the operating point is not met within the declared search",
                             interval, None, None, None, made_of, None))
            continue
        absent = entry["detection"]["target_absent"]
        allowed = point["operating_point"]["allowed"]
        rule = {"group": plan["group"], "negatives": absent["of"], "allowed": allowed,
                "target": point["operating_point"]["target"], "met": absent["alerts"] <= allowed, "alerts": absent["alerts"],
                "pfa": entry["pfa"]}
        rows.append(base(sb.row_id(cell.name, sb.CHAIN_SDK, role=role, name=name), role, "F4", sb.CHAIN_SDK, name,
                         sdk_reads, "decided", None, interval, rule, entry["detection"], entry["by_condition"], made_of,
                         acquisition))
    # The chain of this project on each of its windows, and the oracle beside it.
    floors, decided_of = {}, {}
    for window in study["windows"]:
        tag, head = window["tag"], by_tag[window["tag"]]
        scores = read_json(out / head["scores"]["file"])
        logits, labels = scores["logits"], scores["labels"]
        level, expected = head["threshold"]["logit"], head["expected"]
        tally = tally_of(logits, labels, level, expected)
        area = dm.area_under_curve(logits, labels)
        floor = floors[tag] = sb.floor_of(area, study["floor"])
        rule = {"group": plan["group"], "negatives": head["threshold"]["negatives"], "allowed": head["threshold"]["allowed"],
                "target": head["threshold"]["target_false_alarm"],
                "met": head["threshold"]["exceeding"] <= head["threshold"]["allowed"],
                "alerts": tally["target_absent"]["alerts"], "threshold_logit": level,
                "resolved": head["operating_point"]["resolved"],
                "ranked_at_target": head["operating_point"]["ranked_at_target"], "common": None}
        if window["common"]:
            allowed = head["operating_point"]["common"]["allowed"]
            common = sc.threshold_at(logits, labels, allowed, Fraction(window["common"]["alerts"], window["common"]["of"]))
            rule["common"] = dict(window["common"], allowed=allowed, threshold_logit=common["logit"],
                                  detection=tally_of(logits, labels, common["logit"], expected))
        made_of = {"artifact_sha256": head["artifact_sha256"], "head_id": head["id"], "spec_sha256": head["spec_sha256"],
                   "settings_sha256": head["settings_sha256"], "budget_sha256": head["budget_sha256"],
                   "columns": head["columns"], "trained_on": sb.STAGE, "window": tag, "area_under_curve": area,
                   "floor": floor, "frozen_utc": head["frozen_utc"]}
        taken = head["account"][plan["group"]]["acquisition_us"]
        acquired_here = {"window_ms": None if taken is None else taken / 1000.0, "occasions": window["occasions"],
                         "windows_per_member": head["windows_per_member"], "what": acquisition["what"]}
        here = dict(interval, occasions=window["occasions"], duration_ms=window["occasions"] * interval["period_ms"])
        reads = ("the least squares on the comb, formed from the stored grid of the SRS symbol: the bytes of the kept "
                 "least squares of " + sb.SOURCE_INDEX)
        state, reason = ("decided", None) if floor["holds"] else (
            "blocked", f"the area under the curve on the {plan['group']} entries is {area if area is None else round(area, 4)}"
                       f", under the floor {floor['floor']} of rule 14: the chain is the arm of no pair")
        identifier = sb.row_id(cell.name, sb.CHAIN_PROJECT, role=window["role"])
        rows.append(base(identifier, window["role"], window["role"], sb.CHAIN_PROJECT, None, reads, state, reason, here,
                         rule if state == "decided" else None, tally if state == "decided" else None,
                         sc.by_condition(logits, labels, scores["pairs"], conditions, level) if state == "decided" else None,
                         made_of, acquired_here if state == "decided" else None, [identifier],
                         stage=sb.STAGE if window["role"] == sb.FAMILY else "o2_pilot_ls"))
        if window["role"] == sb.FAMILY:
            decided_of = {(name.split("/")[1], name.split("/")[2]): (True, value > level)
                          for name, value in zip(scores["windows"], logits)}
        answers = read_json(out / head["oracle"]["file"])
        counted = evaluator.oracle_counts(answers, expected)
        rows.append(base(sb.row_id(cell.name, sb.CHAIN_PROJECT, role="oracle", name=tag), "oracle", window["role"],
                         sb.CHAIN_PROJECT, None, "the stored channel g H on the comb: nothing is fitted, and a window "
                         "with moving power is an alert", "decided", None, here,
                         {"group": plan["group"], "negatives": counted["target_absent"]["of"], "allowed": 0, "target": None,
                          "met": False, "alerts": counted["target_absent"]["alerts"]}, counted, None,
                         {"oracle": True, "answers_sha256": head["oracle"]["sha256"], "window": tag}, acquired_here,
                         stage=study["oracle_stage"]))
    # The pairs of F4: an arm of the baseline with the chain of this project, under the pair checker.
    by_id = {row["id"]: row for row in rows}
    project = by_id[sb.row_id(cell.name, sb.CHAIN_PROJECT)]
    for arm in sb.ARMS:
        first = by_id[sb.row_id(cell.name, sb.CHAIN_SDK, arm)]
        try:
            pair = sb.check_pair(first, project)
        except sb.BaselineError as error:
            refusals.append({"first": first["id"], "second": project["id"], "reason": str(error)})
            continue
        if arm not in found["arms"]:
            refusals.append({"first": first["id"], "second": project["id"],
                             "reason": "the arm holds no decision on the members of the trace"})
            continue
        decisions = [json.loads(text) for text in (out / found["arms"][arm]["decisions"]["file"]).read_text(
            encoding="ascii").splitlines()]
        mine = {(item["episode_id"], item["case"]): (item["eligible"], bool(item["alert"])) for item in decisions}
        table = {label: sb.pair_table({key: value for key, value in mine.items() if key[1] == case},
                                      {key: value for key, value in decided_of.items() if key[1] == case})
                 for label, case in (("target_absent", "a"), ("target_present", "b"))}
        pairs.append(dict(pair, table=table, members=2 * members))
    record = {"schema": "srs-baseline-rows/v1", "index": sb.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "baseline_record_sha256": point["sha256"], "rows": rows, "pairs": pairs,
              "not_paired": refusals, "floors": floors, "time_per_interval": timing["time_per_interval"],
              "label": sb.LABEL, "graded": False, "utc": utc_now()}
    write_once(cell.record("rows"), record)
    cell.say(f"  {cell.name} rows: {len(rows)} rows, {sum(row['state'] == 'blocked' for row in rows)} blocked, "
             f"{len(pairs)} pair(s) of {sb.FAMILY}; floors: "
             + ", ".join(f"{tag} {floor['value'] if floor['value'] is None else round(floor['value'], 3)} "
                         f"({'holds' if floor['holds'] else 'under ' + str(floor['floor'])})"
                         for tag, floor in floors.items()))


RUNNERS = {"export": stage_export, "trace": stage_trace, "shipped": stage_shipped, "point": stage_point,
           "detect": stage_detect, "timing": stage_timing, "chain": stage_chain, "rows": stage_rows}


# ---------------------------------------------------------------- the record of the step
def write_record(plan, study, job):
    """srs_baseline.json and registry.json, from the records of every cell. Checked before they are written."""
    job = Path(job)
    verified = read_json(job / VERIFY_FILE)
    paired = next(window["tag"] for window in study["windows"] if window["role"] == sb.FAMILY)
    cells, artifacts, baselines = {}, [], []
    for name, item in plan["cells"].items():
        out = job / name
        export, trace, shipped, point, found, timing, chain, rows = (read_json(out / RECORDS[stage]) for stage in STAGES)
        decided = found["arms"].get("at_point")
        cells[name] = {
            "set": item["set"], "interval": item["interval"], "search_region": item["search_region"],
            "occasions": export["occasions"], "time_of_arrival": export["time_of_arrival"],
            "read_as_written": export["control"],
            "trace": {case: {key: trace["traces"][case][key] for key in ("records", "bytes", "sha256", "round_trip",
                                                                         "rms_on_the_comb")} for case in CASES},
            "arms": {
                "as_shipped": {"state": shipped["state"], "reason": shipped["reason"], "flags": shipped["flags"],
                               "commands": shipped["commands"], "interval": shipped["interval"],
                               "detection": shipped["detection"], "record_sha256": digest(out / RECORDS["shipped"]),
                               "detection_file": shipped["detection_file"]},
                "at_point": {"state": point["state"], "reason": point["reason"], "flags": point["flags"],
                             "commands": point["commands"] + (decided["commands"][1:] if decided else []),
                             "interval": point["interval"], "record_sha256": point["sha256"],
                             "frozen_utc": point["frozen_utc"], "listed": point["listed"], "changed": point["changed"],
                             "configuration_changes": point["configuration_changes"],
                             "configuration": point["configuration"], "operating_point": point["operating_point"],
                             "search": {key: point["search"][key] for key in ("runs", "pfa", "alerts", "allowed",
                                                                              "at_bound", "monotone", "steps", "rule")},
                             "detection": decided["detection"] if decided else None,
                             "by_condition": decided["by_condition"] if decided else None,
                             "detection_file": point["detection_file"]}},
            "points": {key: {name_: entry[name_] for name_ in ("pfa", "detection", "by_condition", "what", "commands")}
                       for key, entry in found["points"].items()},
            "controls": {key: {name_: entry.get(name_) for name_ in ("what", "added_flags", "operating_point", "pfa",
                                                                      "detection", "by_condition", "commands")}
                         for key, entry in found["controls"].items()},
            "chain": {"baseline_record_sha256": chain["baseline_record_sha256"],
                      "fitted_after_the_freeze": chain["fitted_after_the_freeze"], "reads": chain["reads"],
                      "heads": [{key: head[key] for key in ("id", "window", "role", "artifact_sha256", "threshold",
                                                            "frozen_utc", "spec_sha256")} for head in chain["heads"]]},
            "rows": rows["rows"], "pairs": rows["pairs"], "not_paired": rows["not_paired"], "floors": rows["floors"],
            "floor": rows["floors"][paired], "time_per_interval": timing["time_per_interval"],
            "timing": {"sdk_reported": timing["sdk_reported"], "process": timing["process"], "beside": timing["beside"]}}
        for head in chain["heads"]:
            artifacts.append({"id": head["id"], "cell_profile": name, "set": item["set"], "chain": sb.CHAIN_PROJECT,
                              "window": head["window"], "family": head["role"], "trained_on": head["trained_on"],
                              "built_in": sb.INDEX, "sha256": head["artifact_sha256"], "budget_sha256": head["budget_sha256"],
                              "baseline_record_sha256": chain["baseline_record_sha256"],
                              "threshold": {key: head["threshold"][key] for key in ("logit", "target_false_alarm",
                                                                                    "negatives", "allowed")}})
        baselines.append({"cell_profile": name, "set": item["set"], "chain": sb.CHAIN_SDK, "arm": "at_point",
                          "state": point["state"], "sha256": point["sha256"], "pfa": point["search"]["pfa"],
                          "flags": point["flags"], "detection_file_sha256": point["detection_file"]["sha256"],
                          "frozen_utc": point["frozen_utc"]})
    stated = study["stated_cell"]
    record = {
        "schema": sb.RECORD_SCHEMA, "index": sb.INDEX, "selector": sb.SELECTOR, "family": sb.FAMILY,
        "mode": plan["mode"], "plan_sha256": plan["sha256"], "study": plan["study"], "source": plan["source"],
        "protocol": plan["protocol"],
        "sdk": {"name": sb.SDK_NAME, "commit": plan["sdk"]["commit"], "url": plan["sdk"]["url"],
                "version": verified["sdk"]["version"], "verify": verified, "verify_sha256": digest(job / VERIFY_FILE)},
        "cells": cells,
        "stated_comparison": {"cell": stated, "pairs": [[pair["first"], pair["second"]] for pair in cells[stated]["pairs"]]
                              if stated in cells else None,
                              "beside_it_and_never_pooled": sorted(name for name in cells if name != stated)},
        "differs_from_the_examples_of_the_sdk": {
            "examples": "the SDK's own examples sound every 2.5 ms over an interval of 256 slots",
            "here": "one occasion per 5 ms, and an entry holds one interval of "
                    f"{study['interval']['occasions']} occasions",
            "intervals": {name: {arm: cell["arms"][arm]["interval"]["occasions"] for arm in sb.ARMS}
                          for name, cell in cells.items()}},
        "label": sb.LABEL, "graded": False, "host": platform.node(), "utc": utc_now()}
    try:
        sb.check_record(record)
    except sb.BaselineError as error:
        raise JobError(f"the record of the step is refused: {error}") from None
    write_once(job / REGISTRY_FILE, {"schema": "baseline-registry/v1", "index": sb.INDEX, "plan_sha256": plan["sha256"],
                                     "artifacts": artifacts, "baselines": baselines, "utc": utc_now()})
    write_once(job / RECORD_FILE, record)
    return record


# ---------------------------------------------------------------- cost
def cost_of(probe_plan, probe_job, plan, study, source):
    """What the job costs on this host, from a finished quick job: the srs-baseline-cost/v1 record.

    A run of the SDK costs its start and its intervals (rule 23 of the testing page): the quick
    job holds runs of two sizes, and a line through them separates the two. The export, the
    trace and the windows of the chain grow with the occasions. The entries of the job are
    counted from the kept job of I-07, of which no array is opened.
    """
    search_runs = 2 + study["arms"]["at_point"]["search"]["bisections"]
    searched = 1 + len(study["controls"])
    runs = 2 + searched * (search_runs + 1) + 2
    occasions = study["interval"]["occasions"]
    tests = read_json(Path(probe_job) / VERIFY_FILE)["tests"]["seconds"] or 0.0
    cells, hours, total = {}, tests / 3600.0, 0
    for name in plan["cells"]:
        out = Path(probe_job) / name
        export, trace, timing, chain = (read_json(out / RECORDS[stage]) for stage in ("export", "trace", "timing", "chain"))
        entries = read_json(Path(source) / name / "entries.json")["entries"]
        count = {role: sum(row["group"] == role for row in entries) for role in ws.OPEN_GROUPS}
        records = 2 * count[plan["group"]] * occasions
        measured = export["occasions"]["records"]
        written = sum(trace["traces"][case]["seconds"] for case in CASES) + export["seconds"]
        size = sum(trace["traces"][case]["bytes"] for case in CASES) \
            + sum(export["cases"][case]["grid"]["bytes"] for case in CASES)
        start, rate = timing["process"]["seconds_per_run"], timing["process"]["seconds_per_interval"]
        chain_occasions = 2 * (count["training"] + 2 * count[plan["group"]]) * occasions
        per_occasion = chain["seconds"]["windows"] / max(chain["seconds"]["occasions"], 1)
        seconds = runs * (start + rate * count[plan["group"]]) + records * written / max(measured, 1) \
            + chain_occasions * per_occasion + chain["seconds"]["fits"]
        cells[name] = {"entries": count, "records": records, "runs_of_the_sdk_at_most": runs, "hours": seconds / 3600.0,
                       "bytes": int(size * records / max(measured, 1)),
                       "measured": {"seconds_per_run": start, "seconds_per_interval": rate, "fit": timing["process"]["fit"],
                                    "runs": timing["process"]["runs"], "seconds_per_record_written": written / max(measured, 1),
                                    "seconds_per_occasion_of_the_chain": per_occasion, "seconds_of_the_fits": chain["seconds"]["fits"]}}
        hours += seconds / 3600.0
        total += cells[name]["bytes"]
    bound = study["cost"]["approval_above"]
    return {"schema": COST_SCHEMA, "index": plan["index"], "host": platform.node(), "utc": utc_now(),
            "job": {"plan_sha256": plan["sha256"], "binding_sha256": binding_of(plan)},
            "measured_by": {"plan_sha256": probe_plan["sha256"], "job": shown(probe_job), "processes": 1},
            "hours": hours, "bytes": total, "tests_seconds": tests, "cells": cells, "approval_above": dict(bound),
            "needs_approval": hours > bound["hours"] or total > bound["bytes"],
            "rule": "for each cell: the runs of the SDK that the declared search allows at most, each its start and its "
                    "intervals; the records written to the export and the trace; the occasions of the chain; and the "
                    "SDK's own tests once. Each rate was measured by the quick job of this tree as one process on this "
                    "host: an estimate, and no expectation of a gate"}


def check_start(plan, study, cost, approved_by, say=print):
    """May the job start? It names the cost of the quick check of this tree, and above the bound who approved it."""
    if not isinstance(cost, dict) or cost.get("schema") != COST_SCHEMA:
        raise JobError(f"the cost is no {COST_SCHEMA} record: it is cost.json of make check-i08")
    if (cost.get("job") or {}).get("binding_sha256") != binding_of(plan):
        raise JobError(f"the cost was written for the study {str((cost.get('job') or {}).get('binding_sha256'))[:16]}, and "
                       f"the tree holds {binding_of(plan)[:16]}: write the cost of this tree first, with make check-i08")
    bound = study["cost"]["approval_above"]
    say(f"run_srs_baseline: the quick check wrote about {60 * cost['hours']:.0f} min and {cost['bytes'] / 1e9:.1f} GB for "
        f"this job on {cost.get('host')}")
    if cost["hours"] > bound["hours"] or cost["bytes"] > bound["bytes"]:
        if not approved_by or not str(approved_by).isascii():
            raise JobError(f"the cost of this job lies above {bound['hours']:g} h or {bound['bytes'] / 1e9:g} GB: review "
                           "it, then start the job with --approved-by NAME")
        say(f"  above the bound of the study; approved by {approved_by}")
    else:
        say(f"  below {bound['hours']:g} h and {bound['bytes'] / 1e9:g} GB: the job asks for no approval")


# ---------------------------------------------------------------- the job
def ensure_verified(study, job, say=print):
    """The environment is proven once in a job, and held against that proof at every later start."""
    path = Path(job) / VERIFY_FILE
    if path.is_file():
        record = read_json(path)
        facts = probe(Sdk(study), Path(job) / "verify" / "probe-resume.log")
        if sb.sha256_of(installed_files(facts)) != record["files"]["sha256"]:
            raise JobError(f"the environment of the SDK changed since this job verified it ({shown(path)}): a changed "
                           "environment runs in a job of its own")
        return record
    record = verify(study, Path(job) / "verify", tests=True, say=say)
    if not record["passed"]:
        (Path(job) / "verify" / "refused.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                                           encoding="ascii")
        raise JobError(f"the environment of the SDK is not proven: {record['reasons'][0]} "
                       f"({shown(Path(job) / 'verify' / 'refused.json')})")
    write_once(path, record)
    return record


def state(plan, job):
    return {name: {stage: (Path(job) / name / RECORDS[stage]).is_file() for stage in STAGES} for name in plan["cells"]}


def complete(plan, job):
    return all(all(found.values()) for found in state(plan, job).values()) and (Path(job) / VERIFY_FILE).is_file() \
        and (Path(job) / RECORD_FILE).is_file()


def run(plan, study, job, source=None, host_held=False, only_cells=None, only_stages=None, cost=None, approved_by=None,
        say=print):
    """Run or resume a job. Returns 0 when every stage of every cell has its record and the record of the step is written."""
    job = Path(job)
    _, directory, present = source_of(study, source)
    if not present:
        raise JobError(f"the job of {sb.SOURCE_INDEX} of the plan {study['job_of']['plan_sha256_16']} is not in "
                       f"{shown(directory)}: this step reads what that job kept, and replays nothing")
    if not Sdk(study).python.is_file():
        raise JobError(f"the environment {study['sdk']['environment']} is not made: make baseline-env")
    stages = [stage for stage in STAGES if only_stages is None or stage in only_stages]
    names = [name for name in plan["cells"] if only_cells is None or name in only_cells]
    if plan["mode"] == "job" and any(not (job / name / RECORDS[stage]).is_file() for name in names for stage in stages):
        if cost is None:
            raise JobError("the job starts with the cost that the quick check of this tree wrote: run --cost FILE, with "
                           "cost.json of make check-i08")
        check_start(plan, study, cost, approved_by, say)
    job.mkdir(parents=True, exist_ok=True)
    if (job / "job.json").is_file():
        known = read_json(job / "job.json")
        if known.get("plan", {}).get("sha256") != plan["sha256"]:
            raise JobError(f"{shown(job)} holds the job of the plan {str(known.get('plan', {}).get('sha256'))[:16]}, and "
                           f"this plan is {plan['sha256'][:16]}: a changed study runs in a directory of its own")
    else:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=False).stdout.strip() or None
        write_once(job / "job.json", {"schema": JOB_SCHEMA, "plan": plan, "created_utc": utc_now(),
                                      "host": platform.node(), "commit": commit, "python": platform.python_version(),
                                      "source": shown(directory), "cost": cost, "approved_by": approved_by})
    with Host(job.name, host_held, job / f"lock-{utc_now().replace(':', '')}.log"):
        ensure_verified(study, job, say)
        for name in names:
            cell = Cell(plan, study, name, job, directory, say)
            try:
                for stage in stages:
                    if cell.record(stage).is_file():
                        say(f"run_srs_baseline: {name} {stage}: done ({shown(cell.record(stage))})")
                        continue
                    earlier = [before for before in STAGES[:STAGES.index(stage)] if not cell.record(before).is_file()]
                    if earlier:
                        raise JobError(f"{name}: the stage {stage} needs the record of the stage {earlier[0]} first")
                    say(f"run_srs_baseline: {name} {stage}: started {utc_now()}")
                    begun = time.monotonic()
                    cell.directory.mkdir(parents=True, exist_ok=True)
                    RUNNERS[stage](cell)
                    say(f"run_srs_baseline: {name} {stage}: finished in {time.monotonic() - begun:.0f} s")
            finally:
                cell.close()
    if all(all(found.values()) for found in state(plan, job).values()) and not (job / RECORD_FILE).is_file():
        write_record(plan, study, job)
    return 0 if complete(plan, job) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("env", "verify", "plan", "run", "status"))
    parser.add_argument("--study", type=Path, help=f"the declared study (default: {STUDY})")
    parser.add_argument("--job", type=Path, help="the job directory (default: results/runs/i08-baseline-<plan hash>)")
    parser.add_argument("--source", type=Path, help="the directory of the job of I-07 (default: the one its plan names)")
    parser.add_argument("--probe", action="store_true", help="the smallest instance: a few entries, runs of two sizes")
    parser.add_argument("--cell", action="append", choices=tuple(sb.CELL_SHORT), help="only this cell (repeatable)")
    parser.add_argument("--stage", action="append", choices=STAGES, help="only this stage (repeatable)")
    parser.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    parser.add_argument("--cost", type=Path, help="run: cost.json of make check-i08, written on this host")
    parser.add_argument("--approved-by", help="run: who approved a cost above the bound of the study")
    parser.add_argument("--python", help="env: the base interpreter of isac-sdk (default: this interpreter)")
    parser.add_argument("--pip-arg", action="append", default=[], help="env: a further argument of pip install (repeatable)")
    parser.add_argument("--skip-tests", action="store_true", help="verify: leave out the SDK's own tests; such a record "
                                                                  "does not pass and no job reads it")
    parser.add_argument("--output", type=Path, help="verify: a directory for the record and the logs")
    args = parser.parse_args(argv)
    try:
        if args.command in ("env", "verify"):
            study = sb.check_study(read_json(args.study or ROOT / STUDY))
            if args.command == "env":
                print(f"run_srs_baseline: the environment of {sb.SDK_NAME}")
                sdk = make_environment(study, args.python, args.pip_arg)
                print(f"run_srs_baseline: {shown(sdk.environment)} is made; prove it with: python "
                      "scripts/run_srs_baseline.py verify")
                return 0
            out = args.output or ROOT / "build" / "baseline-env" / "verify"
            record = verify(study, out, tests=not args.skip_tests)
            (out / VERIFY_FILE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")
            print(f"run_srs_baseline: the environment is " + ("proven" if record["passed"] else
                                                              f"NOT proven: {record['reasons'][0]}")
                  + f" ({shown(out / VERIFY_FILE)})")
            return 0 if record["passed"] else 1
        plan, study, _ = resolve(args.study, args.probe)
        job = args.job or default_job(plan)
        if args.command == "plan":
            missing = describe(plan, study, job, args.source)
            print("run_srs_baseline: the plan resolves; " + ("on this host it lacks " + " and ".join(missing) if missing
                                                               else "this host holds what it reads")
                  + "; nothing was launched or written")
            return 0
        if args.command == "status":
            describe(plan, study, job, args.source)
            print(f"  verify: {'done' if (Path(job) / VERIFY_FILE).is_file() else 'open'}")
            for name, found in state(plan, job).items():
                print(f"  {name}: " + ", ".join(f"{stage} {'done' if found[stage] else 'open'}" for stage in STAGES))
            print("run_srs_baseline: the job is " + ("complete" if complete(plan, job) else "not complete"))
            return 0 if complete(plan, job) else 1
        cost = read_json(args.cost) if args.cost else None
        status = run(plan, study, job, args.source, args.host_held, args.cell, args.stage, cost, args.approved_by)
        print(f"run_srs_baseline: the job in {shown(job)} is " + ("complete" if status == 0 else
                                                                  "not complete: stages remain"))
        return status
    except (JobError, sb.BaselineError, cs.SourceMatrixError, dm.DomainError, ws.WorkshopError, ValueError, OSError) as error:
        print(f"run_srs_baseline: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
