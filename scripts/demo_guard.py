#!/usr/bin/env python3
"""Guard of the accepted demonstration (Sprint 4.7, selector demo_guard): one record and five checks.

The demonstration that Sprints 0 to 4.5 and 5.2 accepted is defined by one record,
demo-baseline/v1 in experiments/demo/baseline.json. Every later patch of the study is checked
against it, so that what ./build-demo.sh, ./start-demo.sh and ./stop-demo.sh deploy stays what
was accepted. Each check prints lines as a gate does, PASS, FAIL and NOTE, and ends with
status 0 only when none of its lines failed:

    python scripts/demo_guard.py static      no hardware and no build: the frozen files, the native file
                                             lists, the Makefile recipes, the schema names, the launch
                                             specification of each scenario and the demonstration suite,
                                             against the record. It also says whether that suite is owed
    python scripts/demo_guard.py built       on a hardware host: ./build-demo.sh --check, both receipts,
                                             the adapter tools, the units of the cuSense plan, the engine
                                             and the recorded inputs, against the record
    python scripts/demo_guard.py deployed    on a hardware host: one warm-up loop and one graded loop of
                                             the operation continuous with the KPI stream on and the page
                                             off, then the reference records through sense_host of this
                                             tree: the same input gives the same logit within 1e-6 and
                                             the same location cell
    python scripts/demo_guard.py lock        rule G5: may a run of the study start on this host? --hold RUN
                                             takes the host for a process, --release gives it back
    python scripts/demo_guard.py write       once, on the DGX Spark, at the accepted tree: deploy as the
                                             check deployed does, keep the reference, write the record
    python scripts/demo_guard.py amend --tag TAG --reason TEXT
                                             rule G4: the next record, after the tree before the amendment
                                             was tagged; it lists what changed

The record and every comparison without hardware are src/ocudu_cuda_isac/evaluation/baseline.py.
This file asks the machine: it resolves the launch specifications through the runner on a bench
double, reads the receipts, deploys with scripts/run_demo.py in this process and runs sense_host
on the reference records. write, deployed and amend hold the host while they deploy, and each
writes a new directory under results/runs with the prefix guard-, or the one --run-dir names.
A deployment needs NumPy and PyTorch in this interpreter; static, lock and their imports need
the standard library only. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import baseline as bl  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402

TICKET = "S4.7"
CHECK_SCHEMA = "demo-guard-check/v1"
CHECKS = ("static", "built", "deployed", "lock")
LOOPS = 2  # one warm-up loop and one graded loop
REFERENCE_SCENARIO, REPLAYING_SCENARIO, MEDIAN_SCENARIO = "capture_only", "ai_only", "concurrent"
REFERENCE_ARCHIVE = "tail-o3"
ROWS = ("environment", "sources", "torch", "onnx", "receiver", "adapter", "sensing core", "inputs")
# What stands in for a host when the launch specification of a scenario is resolved without one.
DOUBLE = {"adapter": "@adapter", "core": "@core", "plans": "@plans", "artifact": "@artifact",
          "artifact_sha256": "@artifact-sha256", "engine": "@engine", "head": "@head", "visit": "@visit",
          "kept": "@kept", "python": "@python", "opportunities": 0, "device": "cuda", "engine_backend": "tensorrt"}
VISIT_FILES = ("spec.json", "launch.json", "rows.json", "scorecard.json", "recount.request.json", "recount.json",
               "visit.json")


class GuardError(ValueError):
    """A check could not be run as it was asked. What it says is the reason."""


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


class Lines:
    """The lines of a check, in the form of a gate: PASS, FAIL and NOTE."""

    def __init__(self, say=print):
        self.say, self.lines, self.results = say, [], []

    def take(self, check, findings):
        """Print the findings of one check. Returns whether none of them failed."""
        for item in findings:
            line = {"pass": "PASS", "fail": "FAIL", "note": "NOTE"}[item["state"]] \
                + f"  {TICKET} {check} {item['name']}: {item['detail']}"
            self.lines.append(line)
            self.results.append(dict(item, check=check))
            self.say(line)
        return bl.passed(findings)


# ---------------------------------------------------------------- the tree: Git and the launch specifications
def git(root, *arguments):
    """One Git command in a checkout: (status, output). A host without Git has the status 127."""
    try:
        done = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return 127, b""
    return done.returncode, done.stdout


def commit_of(root):
    status, out = git(root, "rev-parse", "HEAD")
    return out.decode("ascii", "replace").strip() if status == 0 and out.strip() else None


def tagged_baseline(root, tag):
    """The hash of the baseline that the tree of a tag holds, or None: for a host without Git, no such tag, no record."""
    status, data = git(root, "show", f"{tag}:{bl.BASELINE_FILE}")
    return hashlib.sha256(data).hexdigest() if status == 0 and data else None


def tag_finding(root, record, sha256):
    """Rule G4: the tree of a baseline is tagged, and the tag is the fallback for a showing."""
    tag = bl.tag_of(record)
    status, _ = git(root, "rev-parse", "-q", "--verify", f"refs/tags/{tag}")
    if status != 0:
        return bl.finding("tag", "note",
                          f"this checkout holds no tag {tag}" + (": it has no Git" if status == 127 else "")
                          + f". Once the baseline is committed, tag its tree: git tag -a {tag} -m \"Baseline "
                          f"{record['version']} of the accepted demonstration\"")
    held = tagged_baseline(root, tag)
    return bl.finding("tag", "pass" if held == sha256 else "fail",
                      f"the tag {tag} holds this baseline, {sha256[:16]}: its tree is the fallback for a showing"
                      if held == sha256 else
                      f"the tag {tag} holds " + (f"another baseline, {held[:16]}" if held else "no baseline")
                      + f", and the baseline in force is {sha256[:16]}: a tag names the tree that its baseline was "
                        "committed in")


def resolve_launch(root=ROOT):
    """The launch specification of every scenario as scripts/run_demo.py resolves it, with host paths removed.

    The runner resolves a specification from what its preparation found on a host: the tools,
    the plans, the artifact, the engine and the frozen head. Here a bench double stands in for
    that: every one of them is a name, the offered schedule holds no opportunity, and the
    device and the engine are those of the DGX Spark. Everything else is the runner itself:
    its Bench, the specification of the accepted Sprint 4.1 gate that it calls and the checks of
    scripts/run_m1.py. Returns {"order", "scenarios", "double", ...}, or {"problem": text}.
    """
    root = Path(root)
    try:
        import run_demo
        gate = run_demo.driver("launch")
        profile = read_json(root / bl.PROFILE)
        operation, scenarios, bounds, _ = dep.of_profile(profile)
        config = gate.load_config(root / bounds["launch_config"])
        config["episodes"] = dict(scenarios["list"][0]["episodes"])
        streams = {name: config["rings"][name]["stream"] for name in ("o2", "o3")}
        plans = Path(DOUBLE["plans"])
        setup = types.SimpleNamespace(
            config=config, rehearsal=False, device=DOUBLE["device"], engine=DOUBLE["engine_backend"],
            opportunities=DOUBLE["opportunities"], head=None,
            tools=dict({name: Path(DOUBLE["adapter"]) / name for name in gate.ADAPTER_TOOLS},
                       **{name: Path(DOUBLE["core"]) / name for name in gate.CORE_TOOLS}),
            plans={"tap": {"path": plans / gate.PLAN_TAP,
                           "plan": {"ring": {"stream": streams["o2"]}, "estimate": {"ring": {"stream": streams["o3"]}}}},
                   "dsp": {"path": plans / gate.PLAN_DSP, "plan": {"ring": None, "estimate": None}}},
            artifact_dir=Path(DOUBLE["artifact"]), artifact=types.SimpleNamespace(sha256=DOUBLE["artifact_sha256"]),
            engine_dir=Path(DOUBLE["engine"]))
        bench = run_demo.Bench(root / bl.PROFILE)
        bench.gate, bench.setup, bench.live = gate, setup, bounds["live_decisions"]
        bench.head = {"spec": Path(DOUBLE["head"]) / "spec.json", "artifact": Path(DOUBLE["head"]) / "artifact"}
        made, where = {}, Path(DOUBLE["visit"])
        for entry in scenarios["list"]:
            asked = dep.launch_arguments(entry)
            item = gate.Arm(asked["arm"], entry["name"], where, control=asked["control"], fault=asked["fault"],
                            sharing=asked["sharing"])
            feed = Path(DOUBLE["kept"]) / entry["replays"] / REFERENCE_ARCHIVE if entry["replays"] else None
            spec = json.loads(json.dumps(bench._spec(item, entry, feed, where))
                              .replace(json.dumps(sys.executable)[1:-1], DOUBLE["python"]))
            made[entry["name"]] = {"entry": entry, "asked": asked, "processes": dep.expected_processes(entry),
                                   "label": dep.expected_label(entry), "spec": spec}
        named = [text for text in strings_of(made) if text.startswith("/") or str(root) in text]
        if named:
            raise GuardError(f"a resolved specification names the host path {named[0]}")
        return {"order": [entry["name"] for entry in scenarios["list"]], "scenarios": made, "operation": operation,
                "live_decisions": bool(bounds["live_decisions"]), "double": dict(DOUBLE)}
    except Exception as error:  # whatever the runner raises on a tree it cannot resolve is the finding
        return {"problem": f"{type(error).__name__}: {error}"}


def strings_of(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from strings_of(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings_of(item)
    elif isinstance(value, str):
        yield value


def scratch_copy(root, target):
    """A copy of what the check static and the demonstration suite read of a tree, in a new directory.

    A fault is seeded in such a copy and never in the checkout: no tracked file is written by a
    gate, and nothing has to be reverted when one is interrupted.
    """
    root, target = Path(root), Path(target)
    for tree in bl.WATCHED_TREES:
        if (root / tree).is_dir():
            shutil.copytree(root / tree, target / tree,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.egg-info"))
    for name in bl.SHARED_FILES + tuple(bl.read_files(root)):
        if (root / name).is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, target / name)
    return target


# ---------------------------------------------------------------- static
def static_findings(root, record, sha256, source, tags=True):
    """The check static: a tree against a record. tags is False where the record is not the baseline of the checkout.

    A rehearsal writes a record of its own, which no tree was ever tagged with: the tags of the
    checkout it runs in name the baseline of that checkout and are not read for it.
    """
    written = record["written"]
    found = [bl.finding("baseline", "pass",
                        f"{source} is version {record['version']} of {bl.SCHEMA}, {sha256[:16]}, written on "
                        f"{written.get('host')} at {written.get('utc')}"
                        + (f", commit {str(written.get('commit'))[:12]}" if written.get("commit") else "")
                        + f": {record['reason']}"
                        + ("" if record["previous"] is None else
                           f"; it replaced version {record['previous']['version']} "
                           f"{record['previous']['sha256'][:16]}, whose tree is tagged {record['previous']['tag']}"))]
    found += bl.compare_static(record, root, resolve_launch(root))
    found.append(bl.suite_state(record, root, bl.load_receipt(root)))
    found.append(tag_finding(root, record, sha256) if tags else
                 bl.finding("tag", "note", "rehearsal: this record is not the baseline of the checkout, and the tags of "
                                           "the checkout are not read for it"))
    return found


# ---------------------------------------------------------------- the host of a deployment
class Site:
    """How the guard deploys on this host: the profile, the builds, the controls, and whether it is a rehearsal."""

    def __init__(self, root=ROOT, profile=None, adapter_build=None, core_build=None, s36_run=None, s35_run=None,
                 rehearsal=False, state=None):
        self.root, self.profile, self.rehearsal = Path(root), profile, rehearsal
        self.adapter_build, self.core_build, self.s36_run, self.s35_run = adapter_build, core_build, s36_run, s35_run
        # Where the states of rule G5 lie: the checkout. A rehearsal names a directory of its own, so that it
        # neither reads nor takes the host that a deployment of this checkout may hold while it runs.
        self.state = Path(state) if state is not None else self.root

    def runner_arguments(self):
        made = []
        for flag, value in (("--profile", self.profile), ("--adapter-build", self.adapter_build),
                            ("--core-build", self.core_build), ("--s36-run", self.s36_run), ("--s35-run", self.s35_run)):
            if value is not None:
                made += [flag, str(value)]
        return made + (["--rehearsal"] if self.rehearsal else [])

    def launch_config(self):
        """The launch configuration that the profile names: where the builds and the MPS daemon of a deployment lie."""
        profile = read_json(self.profile or self.root / bl.PROFILE)
        return read_json(self.root / profile["deployment"]["launch_config"])

    def builds(self):
        config = self.launch_config()
        return (Path(self.adapter_build or self.root / config["adapter_build"]),
                Path(self.core_build or self.root / config["core_build"]))


def mps_clients(site):
    """The clients that the MPS control daemon of this checkout lists, or None when no daemon answers."""
    import run_m1
    try:
        config = site.launch_config().get("mps") or {}
    except (OSError, ValueError, KeyError):
        config = {}
    mps = run_m1.Mps(run_m1.Host(), site.root / config["pipe_dir"] if config.get("pipe_dir") else None,
                     site.root / config["log_dir"] if config.get("log_dir") else None)
    found = mps.inventory()
    if not found["daemon"]["alive"]:
        return None
    return sorted({pid for listed in found["clients"].values() for pid in listed})


def lock_findings(site, me=None):
    return bl.lock_findings(site.state, bl.Host(), mps_clients(site), me)


class Held:
    """The host, held by this process for the time of a deployment (rule G5). Raises GuardError when it is not free."""

    def __init__(self, site, run):
        self.site, self.run = site, run

    def __enter__(self):
        found = lock_findings(self.site, os.getpid())
        if not bl.passed(found):
            raise GuardError("the host is not free: " + "; ".join(item["detail"] for item in found
                                                                 if item["state"] == "fail"))
        bl.hold(self.site.state, self.run, os.getpid(), bl.Host(), utc())
        return self

    def __exit__(self, *exception):
        bl.release(self.site.state, os.getpid())
        return False


def deploy(site, out, loops=LOOPS, say=print):
    """One deployment by the runner, in this process: the loops, the KPI stream on, the page off. (status, bundle)."""
    import run_demo
    arguments = ["--loops", str(loops), "--kpi", "on", "--gui", "off", "--output-dir", str(out)] + site.runner_arguments()
    say(f"demo_guard: python scripts/run_demo.py {shlex.join(arguments)}")
    with Held(site, run_of(site.root, out)):
        try:
            status = run_demo.main(arguments)
        except SystemExit as stop:
            status = stop.code
    bundle = None
    if (Path(out) / dep.START_FILE).is_file():
        bundle = dep.open_bundle(out, run_demo.KNOWN_MODELS, strict=False)
    return status, bundle


def graded_visits(bundle):
    return [item for item in bundle.ended() if item["graded_loop"]]


def spec_of(bundle, visit):
    return read_json(bundle.directory / visit["directory"] / "spec.json")


def place(root, path):
    """A path of this host as a record names it: relative to the checkout, through any link that leads to it.

    The checkout is found among the directories above the path, each resolved: a path that
    names it by a link, as the records of a checkout that was renamed do, has the same place
    as one that names it directly. What follows the checkout is kept as it is named, so a
    directory of the checkout that is a link to another disk stays a place of the checkout.
    A path outside the checkout is returned as it is. A record that is written on the
    reference host holds none: write refuses it.
    """
    home, head, rest = os.path.realpath(root), os.path.abspath(path), []
    while True:
        if os.path.realpath(head) == home:
            return "/".join(reversed(rest)) or "."
        above, name = os.path.split(head)
        if above == head:
            break
        head, rest = above, rest + [name]
    try:
        return Path(os.path.realpath(path)).relative_to(home).as_posix()
    except ValueError:
        return str(path)


def label_of(out):
    """The name of a deployment of the guard: its directory and the one above it."""
    return "/".join(Path(out).parts[-2:])


def run_of(root, directory):
    """How a record names a directory of evidence: by its place in the checkout, or by its last two names outside it."""
    inside = place(root, directory)
    return label_of(directory) if inside.startswith("/") else inside


def named(path):
    """A file as it is named: the directory resolved through every link, the name kept.

    The interpreter of an environment is a link to the interpreter of the host: what a launch
    names is the link.
    """
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


def normalized(spec, bundle, visit, root):
    """The launch specification of a visit with host paths removed: its directory, its deployment, the checkout.

    Every path is compared resolved, so that a checkout or a directory of evidence that is
    reached through a link gives the same specification as one that is named directly.
    """
    where, home = os.path.realpath(bundle.directory / visit["directory"]), os.path.realpath(bundle.directory)
    python = named(sys.executable)

    def name(text):
        if not text.startswith("/"):
            return text
        if named(text) == python:
            return DOUBLE["python"]
        real = os.path.realpath(text)
        if real == where or real.startswith(where + "/"):
            return DOUBLE["visit"] + real[len(where):]
        if real == home or real.startswith(home + "/"):
            return "@deployment" + re.sub(r"^/loops/\d{4}/", "/loops/@loop/", real[len(home):])
        inside = place(root, text)
        return text if inside.startswith("/") else f"@checkout/{inside}"

    def walk(value):
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        return name(value) if isinstance(value, str) else value

    return dict(walk(spec), label=visit["scenario"])


def sensor_of(spec):
    """How a visit ran sense_host: the tool, the artifact, the device, the engine. Raises GuardError without one."""
    for process in spec["consumers"]:
        if process["kind"] == "sense_host":
            command = process["command"]

            def value(flag):
                return command[command.index(flag) + 1] if flag in command else None

            return {"tool": command[0], "artifact": value("--artifact"), "device": value("--device"),
                    "engine": value("--engine"), "expect": value("--expect-sha256"), "engine_dir": value("--engine-dir")}
    raise GuardError("the launch specification names no sense_host")


def archive_sha256(directory):
    """One hash for the files of a record archive, by their names in it."""
    directory = Path(directory)
    names = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file())
    return bl.text_sha256("".join(f"{name}:{bl.file_sha256(directory / name)}\n" for name in names)), len(names)


def replay(sensor, records, out):
    """The records of an archive through sense_host, in order and without a ring, as the gate of Sprint 3.6 runs it.

    Returns what the sensor scored: the windows with the digest of their input, their logit
    and their cell, and the units that its report names. The output is verified by the reader
    of the sprint that defined it. Raises GuardError.
    """
    import run_demo
    out = Path(out)
    out.mkdir(parents=True)
    command = [sensor["tool"], "--archive", str(records), "--artifact", sensor["artifact"], "--output-dir", str(out),
               "--device", sensor["device"], "--engine", sensor["engine"], "--evidence", "audit", "--expect-sha256",
               sensor["expect"]] + (["--engine-dir", sensor["engine_dir"]] if sensor["engine_dir"] else [])
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise GuardError(f"sense_host could not replay {records}: {error}") from None
    Path(str(out) + ".log").write_text(shlex.join(command) + "\n" + done.stdout + done.stderr, encoding="utf-8")
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or done.stdout.strip().splitlines() or ["no output"])[-1]
        raise GuardError(f"sense_host ended with status {done.returncode} on {records}: {last[:300]}")
    try:
        output = run_demo.readers()["cusense"].open_output(out)
    except Exception as error:  # the reader has its own error type, and a host without NumPy has another
        raise GuardError(f"the output of sense_host on {records} does not verify: {type(error).__name__}: {error}") from None
    return {"windows": [bl.window_of(line) for line in output.scored],
            "units": {stage: {"entry": item["entry"], "unit_sha256": item.get("unit_sha256")}
                      for stage, item in sorted(output.report["entries"].items())},
            "runtime": {key: output.report["runtime"].get(key) for key in ("entry", "engine_backend", "device")},
            "counts": output.report["counts"]}


def observed_schemas(bundle):
    """The schema that each file of a deployment names: {file: schema}. A file of a visit is named once."""
    made, home = {}, bundle.directory
    for name in (dep.START_FILE, dep.MANIFEST_FILE):
        if (home / name).is_file():
            made[name] = read_json(home / name).get("schema")
    for name in (dep.VISITS_FILE, dep.LOOPS_FILE, "kpi.jsonl"):
        if (home / name).is_file():
            first = (home / name).read_text(encoding="ascii").splitlines()[:1]
            made[name] = json.loads(first[0]).get("schema") if first else None
    for visit in bundle.ended():
        for name in VISIT_FILES:
            path = home / visit["directory"] / name
            if path.is_file():
                found = read_json(path).get("schema")
                if made.setdefault(f"<visit>/{name}", found) != found:
                    made[f"<visit>/{name}"] = "more than one"
    return made


def set_of(directory, set_id):
    """The episode set that an entry lies in: the nearest directory above it whose manifest names the set."""
    for above in list(Path(directory).parents)[:4]:
        try:
            if read_json(above / "manifest.json").get("set_id") == set_id:
                return above
        except (OSError, ValueError, AttributeError):
            continue
    return Path(directory).parent


def inputs_of(site, bundle, sensor):
    """The recorded inputs that a deployment replays, as a record names them: by their place in the checkout."""
    root, controls = site.root, bundle.start["prepared"]["controls"]
    made = {"s36_run": None, "s35_run": None, "episode_set": None, "artifact": None}
    if controls.get("s36_run"):
        run = Path(controls["s36_run"])
        engine = Path(sensor["engine_dir"]) / "engine.json" if sensor["engine_dir"] else None
        made["s36_run"] = {"name": run.name, "path": place(root, run),
                           "engine_json": None if engine is None else place(root, engine),
                           "engine_json_sha256": None if engine is None else bl.file_sha256(engine)}
    if controls.get("s35_run"):
        out = Path(controls["s35_run"])
        run = out.parent if (out.parent / "summary.txt").is_file() else out
        split = read_json(out / "split.json")
        places = sorted({str(set_of(row["directory"], split.get("set_id"))) for row in split["episodes"]})
        made["s35_run"] = {"name": run.name, "path": place(root, run), "split": place(root, out / "split.json"),
                           "split_sha256": bl.file_sha256(out / "split.json")}
        made["episode_set"] = {"name": split.get("set_id"), "path": place(root, places[0]) if len(places) == 1 else None,
                               "episodes": len(split["episodes"]), "sets": len(places)}
    made["artifact"] = {"path": place(root, sensor["artifact"]), "sha256": sensor["expect"],
                        "model_json_sha256": bl.file_sha256(Path(sensor["artifact"]) / "model.json")}
    return made


def adapter_tools(site):
    """The executables of the adapter that the demonstration deploys, by hash, from its verified receipt."""
    import native_adapter
    receipt = native_adapter.verified_receipt(site.builds()[0])
    return {name: item["sha256"] for name, item in sorted(receipt["executables"].items())}


def core_tools(site):
    import native_core
    receipt = native_core.verified_receipt(site.builds()[1])
    return {name: item["sha256"] for name, item in sorted(receipt["executables"].items())}, receipt


def deployment_problems(bundle, status, names, rehearsal):
    """Why a deployment is not the demonstration functioning: [problems]. An empty list: every visit functions."""
    if bundle is None or bundle.manifest is None:
        return [f"the runner ended with status {status} and left no deployment: see the lines of its preparation above"]
    wrong = list(bundle.problems[:2])
    if status != 0 or bundle.manifest.get("exit_status") != 0:
        wrong.append(f"the runner ended with status {status}")
    wrong += bl.functioning(bundle.visits, names, LOOPS)
    wrong += bl.decodes(bundle.ended(), resident=not rehearsal)[2]
    return wrong


def hardware_facts(site, bundle, out):
    """What write records from the hardware: one deployment and the reference that is kept of it.

    out is the new directory of this record under results/runs. The kept O3 records of the
    capture-only visit of the graded loop are copied into out/reference/records, replayed
    through sense_host as that deployment launched it, and named by run and by hash.
    """
    root, prepared = site.root, bundle.start["prepared"]
    graded = {item["scenario"]: item for item in graded_visits(bundle)}
    names = [entry["name"] for entry in bundle.start["scenarios"]["list"]]
    kept = bundle.directory / graded[REFERENCE_SCENARIO]["directory"] / REFERENCE_ARCHIVE
    if not kept.is_dir():
        raise GuardError(f"the visit {graded[REFERENCE_SCENARIO]['visit']} kept no records of the O3 ring")
    sensor = sensor_of(spec_of(bundle, graded[REPLAYING_SCENARIO]))
    reference = Path(out) / "reference"
    shutil.copytree(kept, reference / "records")
    scored = replay(sensor, reference / "records", reference / "sensor")
    digest, files = archive_sha256(reference / "records")
    if not scored["windows"]:
        raise GuardError("sense_host scored no window of the reference records")
    tools = {"launched": dict(sorted(prepared["tools"].items())), "adapter": None, "core": None}
    if not site.rehearsal:
        tools["adapter"], tools["core"] = adapter_tools(site), core_tools(site)[0]
    return {
        "host": {"node": platform.node(), "machine": platform.machine(), "rehearsal": bool(site.rehearsal)},
        "deployment": {"run": run_of(root, bundle.directory), "operation": bundle.start["operation"], "loops": LOOPS,
                       "graded_loop": graded[MEDIAN_SCENARIO]["loop"], "kpi": True, "page": False,
                       "scenarios_sha256": bundle.start["scenarios_sha256"],
                       "levels_sha256": prepared["levels_sha256"]},
        "tools": tools,
        "model": prepared["model"], "engine": prepared["engine"], "runtime": prepared["runtime"],
        "units": scored["units"],
        "inputs": inputs_of(site, bundle, sensor),
        # The offered schedule is the same in every deployment of a tree. The replay plan is not recorded: it
        # names its run and the place of its files, so its hash is that of one deployment.
        "schedule": {key: (prepared.get("schedule") or {}).get(key)
                     for key in ("opportunities", "duration_us", "offered_sha256")},
        "episodes": {key: (prepared.get("episodes") or {}).get(key) for key in ("group", "pairs", "opportunities", "windows")},
        "counts": {name: bl.fixed_counts(graded[name]["counts"]) for name in names},
        "schemas": observed_schemas(bundle),
        "launch": {name: normalized(spec_of(bundle, graded[name]), bundle, graded[name], root) for name in names},
        "reference": {"run": run_of(root, out), "directory": place(root, reference / "records"),
                      "files": files, "sha256": digest, "scenario": REFERENCE_SCENARIO,
                      "visit": graded[REFERENCE_SCENARIO]["visit"], "sensor": scored["runtime"],
                      "windows": scored["windows"]},
        "medians": dict(bl.medians_of(graded[MEDIAN_SCENARIO]), scenario=MEDIAN_SCENARIO,
                        tripwires_us=dict(bl.TRIPWIRES_US), status="proposed"),
    }


def host_paths(site, hardware):
    """The host paths that a record would hold: a committed record names a place in the checkout and nothing else."""
    return sorted({text for text in strings_of(hardware) if text.startswith("/")})


def reference_place(site, record):
    return site.root / record["hardware"]["reference"]["directory"]


# ---------------------------------------------------------------- write and amend
def candidate(site, out, say=print):
    """Deploy at this tree and collect both parts of a record: (static part, hardware part). Raises GuardError."""
    launch = resolve_launch(site.root)
    if "problem" in launch:
        raise GuardError(f"the launch specifications cannot be resolved: {launch['problem']}")
    static = bl.collect(site.root, launch)
    out = Path(out)
    if out.exists():
        raise GuardError(f"{out} already exists. Evidence is never overwritten.")
    out.mkdir(parents=True)
    status, bundle = deploy(site, out / "deployment", say=say)
    names = launch["order"]
    wrong = deployment_problems(bundle, status, names, site.rehearsal)
    if wrong:
        raise GuardError("the tree does not deploy the demonstration, and nothing is recorded: " + "; ".join(wrong[:3]))
    hardware = hardware_facts(site, bundle, out)
    named = host_paths(site, hardware)
    if named and not site.rehearsal:
        raise GuardError(f"the record would hold the host path {named[0]}: an input of the demonstration lies outside "
                         "the checkout, or under a path that no link leads to (make relink)")
    return static, hardware


def written_by(site, command):
    return {"utc": utc(), "host": platform.node(), "commit": commit_of(site.root), "by": f"scripts/demo_guard.py {command}",
            "python": platform.python_version()}


def write(site, out, path, reason, say=print):
    """The first record of a tree: (record, its hash). Raises GuardError and BaselineError."""
    if Path(path).exists():
        raise GuardError(f"{path} exists already: a baseline is written once. It changes by an amendment under rule G4: "
                         "python scripts/demo_guard.py amend --tag TAG --reason TEXT")
    static, hardware = candidate(site, out, say)
    record = bl.new_record(static, hardware, reason, written_by(site, "write"))
    return record, bl.write_record(path, record)


def amend(site, out, path, tag, reason, say=print):
    """The next record under rule G4: (record, its hash, what changed). The tree before it has to be tagged."""
    previous, previous_sha256 = bl.load_record(path)
    held = tagged_baseline(site.root, tag) if tag else None
    # Refused before anything is deployed: no reason, no tag, or a tag that does not hold the baseline in force.
    bl.check_amendment(previous, previous_sha256, reason, tag, held)
    static, hardware = candidate(site, out, say)
    record, listed = bl.amend(previous, previous_sha256, static, hardware, reason, written_by(site, "amend"), tag, held)
    text = bl.record_text(record)
    scratch = Path(str(path) + ".next")
    scratch.write_text(text, encoding="ascii")
    os.replace(scratch, path)
    return record, bl.text_sha256(text), listed


# ---------------------------------------------------------------- built
def build_check(site):
    """./build-demo.sh --check: every row ok and nothing built."""
    try:
        done = subprocess.run(["bash", str(site.root / "build-demo.sh"), "--check"], capture_output=True, text=True,
                              timeout=900, check=False, cwd=site.root)
    except (OSError, subprocess.TimeoutExpired) as error:
        return bl.finding("check", "fail", f"./build-demo.sh --check could not run: {error}")
    rows = {}
    for line in done.stdout.splitlines():
        for name in ROWS:
            if line.startswith("build-demo:   ") and line[23:].startswith(name + " "):
                rows[name] = line.split()[1]
    wrong = [f"{name} {rows.get(name, 'not reported')}" for name in ROWS if rows.get(name) != "ok"]
    return bl.finding("check", "fail" if wrong or done.returncode != 0 else "pass",
                      f"./build-demo.sh --check ended with status {done.returncode}: {', '.join(wrong) or 'every row ok'}. "
                      f"{(done.stderr.strip().splitlines() or [''])[-1][:200]}" if wrong or done.returncode != 0 else
                      f"./build-demo.sh --check reports the {len(ROWS)} rows ok, {', '.join(ROWS)}, and builds nothing: "
                      "./start-demo.sh can deploy", rows=rows, status=done.returncode)


def registry_of(tool):
    """The units that a sense_host lists with --registry: {"stage/entry": hash}. It creates no CUDA context."""
    done = subprocess.run([str(tool), "--registry"], capture_output=True, text=True, timeout=120, check=False)
    if done.returncode != 0:
        raise GuardError(f"{tool} --registry ended with status {done.returncode}")
    return {f"{item['stage']}/{item['entry']}": item["unit_sha256"] for item in json.loads(done.stdout)}


def built_findings(site, record):
    """The check built: the builds and the recorded inputs of this host against the record."""
    hardware, root, found = record["hardware"], site.root, []
    if hardware is None:
        return [bl.finding("hardware", "fail", "the baseline holds no hardware part: it was not written on a hardware host")]
    if site.rehearsal:
        found.append(bl.finding("check", "note", "rehearsal: ./build-demo.sh --check and the receipt of the adapter are "
                                                 "not read on a host without the builds"))
    else:
        found.append(build_check(site))
        try:
            tools = adapter_tools(site)
            held = hardware["tools"]["adapter"] or {}
            changed = sorted(name for name in held if tools.get(name) != held[name])
            found.append(bl.finding("adapter", "fail" if changed else "pass",
                                    f"{', '.join(changed)} of {site.builds()[0].name} " + ("has" if len(changed) == 1 else
                                                                                           "have")
                                    + " other bytes than the baseline: a shared source or a flag changed. The adapter "
                                      "tools of the demonstration come back from a rebuild with the bytes of the baseline "
                                      "(rule G3)" if changed else
                                    f"{site.builds()[0].name} verifies against its receipt and the tree, and its "
                                    f"{len(held)} tools have the bytes of the baseline: "
                                    + ", ".join(f"{name} {held[name][:12]}" for name in sorted(held)), changed=changed))
        except Exception as error:  # the builder says what to rebuild
            found.append(bl.finding("adapter", "fail", f"the receipt of the adapter does not verify: {error}"))
    # ---- The sensing core: its receipt binds the tree, and its bytes change when the core grows.
    tool = None
    try:
        tools, receipt = core_tools(site)
        tool = receipt["executables"]["sense_host"]["path"]
        held = hardware["tools"]["core"] or hardware["tools"]["launched"]
        changed = sorted(name for name in held if name in tools and tools[name] != held[name])
        found.append(bl.finding("core", "pass",
                                f"{site.builds()[1].name} verifies against its receipt and the tree, sources "
                                f"{receipt['sources_sha256'][:16]}"
                                + (f"; {', '.join(changed)} " + ("has" if len(changed) == 1 else "have")
                                   + " other bytes than the baseline, as a core that grew has: rule G3 holds sense_host "
                                     "by behavior, and the check deployed replays the reference" if changed else
                                   "; its tools have the bytes of the baseline"), changed=changed))
    except Exception as error:
        found.append(bl.finding("core", "fail", f"the receipt of the sensing core does not verify: {error}"))
    # ---- The units of the cuSense plan, by the hash that the binary names for each.
    if tool is not None:
        try:
            listed = registry_of(tool)
            wrong = [f"{stage}/{item['entry']}" for stage, item in sorted(hardware["units"].items())
                     if listed.get(f"{stage}/{item['entry']}") != item["unit_sha256"]]
            found.append(bl.finding("units", "fail" if wrong else "pass",
                                    f"the unit(s) {', '.join(wrong)} of the cuSense plan have another hash than the "
                                    "baseline, or are gone: an existing unit changed (rule G3)" if wrong else
                                    f"sense_host --registry names the {len(hardware['units'])} units of the cuSense plan "
                                    "with the hashes of the baseline: "
                                    + ", ".join(f"{stage} {item['entry']}" for stage, item in sorted(hardware["units"].items())),
                                    changed=wrong))
        except Exception as error:
            found.append(bl.finding("units", "fail", f"the units of sense_host cannot be read: {error}"))
    # ---- The recorded inputs: where the record names them, with the bytes it names.
    inputs, wrong, said = hardware["inputs"], [], []

    def there(name, relative, sha256=None, directory=False):
        path = None if relative is None else root / relative
        if path is None:
            return False  # a rehearsal names what it could not place
        if not (path.is_dir() if directory else path.is_file()):
            wrong.append(f"{name} is not at {relative}")
        elif sha256 is not None and bl.file_sha256(path) != sha256:
            wrong.append(f"{name} at {relative} has other bytes")
        else:
            return True
        return False

    if inputs["s36_run"] is not None and there("the Sprint 3.6 run", inputs["s36_run"]["path"], directory=True):
        there("its engine manifest", inputs["s36_run"]["engine_json"], inputs["s36_run"]["engine_json_sha256"])
        said.append(inputs["s36_run"]["name"])
    if inputs["s35_run"] is not None and there("the Sprint 3.5 run", inputs["s35_run"]["path"], directory=True):
        there("its split", inputs["s35_run"]["split"], inputs["s35_run"]["split_sha256"])
        said.append(inputs["s35_run"]["name"])
    if inputs["episode_set"] is not None and inputs["episode_set"]["path"] is not None \
            and there("the episode set", inputs["episode_set"]["path"], directory=True):
        said.append(f"the episode set {Path(inputs['episode_set']['path']).name}")
    if inputs["artifact"]["path"] is not None:
        there("the model.json of the artifact", inputs["artifact"]["path"] + "/model.json",
              inputs["artifact"]["model_json_sha256"])
    engine = hardware["engine"]
    if engine is not None and inputs["s36_run"] is not None and inputs["s36_run"]["engine_json"] is not None \
            and (root / inputs["s36_run"]["engine_json"]).is_file() \
            and read_json(root / inputs["s36_run"]["engine_json"]).get("sha256") != engine.get("sha256"):
        wrong.append("the engine of the Sprint 3.6 run names another hash than the baseline")
    reference = reference_place(site, record)
    if not reference.is_dir():
        wrong.append(f"the reference records are not at {record['hardware']['reference']['directory']}")
    elif archive_sha256(reference)[0] != hardware["reference"]["sha256"]:
        wrong.append("the reference records have other bytes than the baseline names")
    else:
        said.append(f"the {hardware['reference']['files']} files of the reference records of "
                    f"{hardware['reference']['run']}")
    found.append(bl.finding("inputs", "fail" if wrong else "pass",
                            f"{'; '.join(wrong[:4])}. Rule G6: a recorded input stays where the accepted records name it"
                            if wrong else
                            "the recorded inputs are where the baseline names them, with its bytes: " + ", ".join(said)
                            + (f"; the engine {str(engine.get('sha256'))[:16]}" if engine else ""), problems=wrong))
    return found


# ---------------------------------------------------------------- deployed
def deployed_findings(site, record, out, say=print):
    """The check deployed: one deployment of this tree and the replay of the reference, against the record."""
    hardware = record["hardware"]
    if hardware is None:
        return [bl.finding("hardware", "fail", "the baseline holds no hardware part: it was not written on a hardware host")]
    out = Path(out)
    if out.exists():
        raise GuardError(f"{out} already exists. Evidence is never overwritten.")
    out.mkdir(parents=True)
    names = record["launch"]["order"]
    status, bundle = deploy(site, out / "deployment", say=say)
    wrong = deployment_problems(bundle, status, names, site.rehearsal)
    if bundle is None or bundle.manifest is None:
        return [bl.finding("loops", "fail", wrong[0])]
    visits = bundle.ended()
    released, decoded, _ = bl.decodes(visits, resident=not site.rehearsal)
    found = [bl.finding("loops", "fail" if wrong else "pass",
                        "; ".join(wrong[:3]) if wrong else
                        f"python scripts/run_demo.py --loops {LOOPS} --kpi on --gui off deployed {len(visits)} visits: "
                        f"each of {len(names)} scenarios functions in the warm-up loop and in the graded loop, in list "
                        f"order, and the runner ended with status 0; {decoded} of {released} released blocks of the "
                        "scenarios with a receiver decoded to their original bytes"
                        + ("" if site.rehearsal else " on the resident CUDA path"), problems=wrong,
                        deployment=run_of(site.root, bundle.directory))]
    graded = {item["scenario"]: item for item in graded_visits(bundle)}
    if set(graded) != set(names):
        return found + [bl.finding("counts", "fail", "the graded loop holds no visit of "
                                   + ", ".join(sorted(set(names) - set(graded))))]
    prepared = bundle.start["prepared"]
    # ---- What the schedule and the entries fix before a run.
    wrong = bl.compare_counts(hardware["counts"], {name: bl.fixed_counts(graded[name]["counts"]) for name in names})
    schedule = {key: (prepared.get("schedule") or {}).get(key) for key in hardware["schedule"]}
    wrong += [f"the schedule: {path} is {now} and the baseline holds {before}"
              for path, before, now in bl.differences(hardware["schedule"], schedule)]
    fixed = sum(len(item) for item in hardware["counts"].values())
    found.append(bl.finding("counts", "fail" if wrong else "pass",
                            f"{'; '.join(wrong[:4])}. Rule G8: the counts that the schedule fixes do not change" if wrong
                            else
                            f"the {fixed} counts that the schedule and the entries fix are those of the baseline in each "
                            f"of {len(names)} scenarios of the graded loop, and the deployment offers its schedule: "
                            f"{schedule.get('opportunities')} releases, {str(schedule.get('offered_sha256'))[:16]}",
                            problems=wrong))
    # ---- The schemas of what was written, and the launch specification of each visit of the graded loop.
    seen = observed_schemas(bundle)
    wrong = [f"{name} is {seen.get(name)!r} and the baseline holds {hardware['schemas'][name]!r}"
             for name in sorted(hardware["schemas"]) if seen.get(name) != hardware["schemas"][name]]
    found.append(bl.finding("schemas", "fail" if wrong else "pass",
                            f"{'; '.join(wrong[:4])}. Rule G8: the schemas that a deployment writes do not change" if wrong
                            else f"the {len(hardware['schemas'])} files of a deployment and of a visit name the schemas of "
                                 "the baseline: " + ", ".join(sorted(set(hardware["schemas"].values()))), problems=wrong))
    wrong = []
    for name in names:
        now = normalized(spec_of(bundle, graded[name]), bundle, graded[name], site.root)
        wrong += [f"{name}: {path} is {json.dumps(after)} and the baseline holds {json.dumps(before)}"
                  for path, before, after in bl.differences(hardware["launch"][name], now)[:2]]
    found.append(bl.finding("launch", "fail" if wrong else "pass",
                            f"{'; '.join(wrong[:4])}. Rule G8: what the runner resolves for a scenario does not change"
                            if wrong else
                            f"the launch specification of each of {len(names)} visits of the graded loop is the one that "
                            "the baseline holds of its scenario, apart from the directory of the visit", problems=wrong))
    # ---- The tools that were launched. The adapter keeps its bytes; the sensing core is held by behavior.
    before, now = hardware["tools"]["launched"], prepared["tools"]
    adapter = sorted(name for name in ("pilot_ls", "obs_tail") if now.get(name) != before.get(name))
    core = sorted(name for name in ("sense_host", "sense_feed") if now.get(name) != before.get(name))
    if site.rehearsal:
        found.append(bl.finding("tools", "note", "rehearsal: the tools of the adapter are doubles, and their bytes are "
                                                 "not compared"))
    else:
        found.append(bl.finding("tools", "fail" if adapter else "pass",
                                f"{', '.join(adapter)} of the deployment " + ("has" if len(adapter) == 1 else "have")
                                + " other bytes than the baseline (rule G3)" if adapter else
                                "the deployment launched pilot_ls and obs_tail with the bytes of the baseline"
                                + (f"; {', '.join(core)} changed, which a core that grew does: it is held by the replay "
                                   "below" if core else ", and sense_host and sense_feed with theirs"),
                                adapter=adapter, core=core))
    # ---- The reference through sense_host of this tree: the same input gives the same logit and the same cell.
    try:
        scored = replay(sensor_of(spec_of(bundle, graded[REPLAYING_SCENARIO])), reference_place(site, record),
                        out / "replay")
        compared = bl.compare_windows(hardware["reference"]["windows"], scored["windows"])
        units = [f"{stage}/{item['entry']}" for stage, item in sorted(hardware["units"].items())
                 if (scored["units"].get(stage) or {}).get("unit_sha256") != item["unit_sha256"]]
        wrong = compared["problems"] + ([f"the sensor names another hash for the unit(s) {', '.join(units)}"]
                                        if units else [])
        found.append(bl.finding("replay", "fail" if wrong else "pass",
                                f"{'; '.join(wrong[:3])}"
                                + (f", and {len(wrong) - 3} more" if len(wrong) > 3 else "")
                                + ". Rule G3: sense_host is held by its behavior" if wrong else
                                f"sense_host of this tree scored the {compared['reference']} windows of the reference "
                                f"records of {hardware['reference']['run']}: {compared['compared']} were given the input "
                                f"of the baseline, by its digest, and each has the logit of the baseline within "
                                f"{bl.LOGIT_TOLERANCE:g}, the largest difference {compared['largest']:.3g}, and its "
                                "location cell"
                                + (f"; {len(compared['other_input'])} were given another input, which is no finding"
                                   if compared["other_input"] else ""),
                                compared=compared["compared"], other_input=compared["other_input"],
                                largest=compared["largest"], problems=wrong))
    except GuardError as error:
        found.append(bl.finding("replay", "fail", str(error)))
    # ---- Recorded, not graded: the medians of the graded loop beside those of the baseline.
    now = bl.medians_of(graded[MEDIAN_SCENARIO])
    then = hardware["medians"]

    def us(value):
        return "none" if value is None else f"{value:.1f}"

    crossed = bl.moved(then, now)
    found.append(bl.finding("medians", "note",
                            f"recorded and not graded, {MEDIAN_SCENARIO} of the graded loop, in us, now and in the "
                            f"baseline: PUSCH service {us(now['pusch_service'])} and {us(then.get('pusch_service'))}, "
                            f"cuSense boundary {us(now['cusense_boundary'])} and {us(then.get('cusense_boundary'))}, first "
                            f"sample to decision {us(now['first_sample_to_decision'])} and "
                            f"{us(then.get('first_sample_to_decision'))}. "
                            + ("; ".join(f"{name} moved by {abs(after - before):.1f} us, beyond the proposed tripwire of "
                                         f"{limit:g} us: the acceptance record of the patch explains it"
                                         for name, before, after, limit in crossed) if crossed else
                               "No median moved beyond its proposed tripwire, "
                               + " and ".join(f"{limit:g} us for {name}" for name, limit in sorted(bl.TRIPWIRES_US.items())))
                            + ". Nothing fails here: no level is calibrated", medians=now, moved=[item[0] for item in crossed]))
    return found


# ---------------------------------------------------------------- command line
def check_record(check, findings, record, sha256, more=None):
    owed = next((item.get("owed") for item in findings if item["name"] == "demonstration suite"), None)
    return dict({"schema": CHECK_SCHEMA, "check": check, "utc": utc(), "host": platform.node(),
                 "passed": bl.passed(findings), "baseline": None if record is None else
                 {"version": record["version"], "sha256": sha256}, "demonstration_suite_owed": owed,
                 "findings": findings}, **(more or {}))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def common(command, deploys=False):
        command.add_argument("--baseline", type=Path, help=f"the record (default: {bl.BASELINE_FILE})")
        command.add_argument("--record", type=Path, help="new file for the findings of this check, as JSON")
        if deploys:
            command.add_argument("--run-dir", type=Path, help="new directory of this check (default: results/runs/guard-...)")
            command.add_argument("--profile", type=Path, help="the profile of the demonstration (default: the checkout's)")
            command.add_argument("--adapter-build", type=Path)
            command.add_argument("--core-build", type=Path)
            command.add_argument("--s36-run", type=Path)
            command.add_argument("--s35-run", type=Path)
            command.add_argument("--rehearsal", action="store_true",
                                 help="development host: the host twin of the core and no GPU; nothing of it is a check")

    one = commands.add_parser("static", help="the tree against the record: no hardware and no build")
    common(one)
    one.add_argument("--root", type=Path, help="the files of another tree, with the runner of this checkout")
    common(commands.add_parser("built", help="the builds and the recorded inputs of this host against the record"), True)
    common(commands.add_parser("deployed", help="one deployment and the replay of the reference against the record"), True)
    one = commands.add_parser("lock", help="rule G5: may a run of the study start on this host?")
    one.add_argument("--hold", metavar="RUN", help="take the host for the run of this name")
    one.add_argument("--pid", type=int, help="with --hold: the process that holds it (default: the caller of this tool)")
    one.add_argument("--release", action="store_true", help="give the host back")
    one.add_argument("--record", type=Path)
    one = commands.add_parser("write", help="once, at the accepted tree: deploy and write the record")
    common(one, True)
    one.add_argument("--reason", default="the demonstration that Sprints 0 to 4.5 and 5.2 accepted, with the guard of "
                                         "Sprint 4.7")
    one = commands.add_parser("amend", help="rule G4: the next record, behind a tag of the tree before the amendment")
    common(one, True)
    one.add_argument("--tag", help="the tag of the tree before the amendment: it holds the baseline in force")
    one.add_argument("--reason", help="why an accepted source changed")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    lines = Lines(lambda line: print(line, flush=True))
    root = Path(getattr(args, "root", None) or ROOT).resolve()
    site = Site(root, getattr(args, "profile", None), getattr(args, "adapter_build", None),
                getattr(args, "core_build", None), getattr(args, "s36_run", None), getattr(args, "s35_run", None),
                getattr(args, "rehearsal", False))
    path = getattr(args, "baseline", None) or root / bl.BASELINE_FILE
    record_file = getattr(args, "record", None)
    if record_file is not None and record_file.exists():
        parser.exit(2, f"demo_guard: {record_file} already exists. Evidence is never overwritten.\n")
    run_dir = getattr(args, "run_dir", None) or ROOT / "results" / "runs" / (
        f"guard-{platform.node()}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    try:
        if args.command == "lock":
            if args.release:
                gone = bl.release(root, args.pid)
                print("demo_guard: " + ("the hold of the host was removed" if gone else "no hold of the host was found"))
                return 0
            pid = args.pid if args.pid is not None else os.getppid()
            found = lock_findings(site, pid if args.hold else None)
            ok = lines.take("lock", found)
            if ok and args.hold:
                bl.hold(root, args.hold, pid, bl.Host(), utc())
                print(f"demo_guard: the run {args.hold} holds this host for the process {pid} ({bl.STUDY_STATE}). Give "
                      "it back: python scripts/demo_guard.py lock --release")
            if record_file is not None:
                write_json(record_file, check_record("lock", found, None, None))
            return 0 if ok else 1
        if args.command == "write":
            record, sha256 = write(site, run_dir, path, args.reason)
            reference = record["hardware"]["reference"]
            print(f"demo_guard: wrote version {record['version']} of {bl.SCHEMA}, {sha256[:16]}: {path}\n"
                  f"demo_guard: it lists {len(record['frozen'])} frozen files, {len(record['native']['files'])} native "
                  f"files, {len(record['suite']['files'])} files of the demonstration suite with {record['suite']['cases']} "
                  f"cases and {len(record['shared'])} shared files, {len(record['recipes']['targets'])} recipes, "
                  f"{len(record['schemas'])} schema names and the launch specification of {len(record['launch']['order'])} "
                  f"scenarios; the reference is {reference['files']} files and {len(reference['windows'])} windows of "
                  f"{reference['visit']}\ndemo_guard: evidence: {run_dir}\n"
                  f"demo_guard: commit it, then tag its tree: git tag -a {bl.tag_of(record)} -m \"Baseline "
                  f"{record['version']} of the accepted demonstration\"")
            return 0
        if args.command == "amend":
            record, sha256, listed = amend(site, run_dir, path, args.tag, args.reason or "")
            print(f"demo_guard: wrote version {record['version']} of {bl.SCHEMA}, {sha256[:16]}, behind the tag {args.tag}: "
                  f"{record['reason']}")
            for group, items in sorted(listed.items()):
                print(f"demo_guard: changed in {group}: " + ", ".join(items[:8])
                      + (f" and {len(items) - 8} more" if len(items) > 8 else ""))
            print(f"demo_guard: evidence: {run_dir}\ndemo_guard: rerun the gates of the sprints that froze what changed "
                  f"(RERUN=1), commit, and tag the new tree: git tag -a {bl.tag_of(record)}")
            return 0
        if not Path(path).is_file():
            parser.exit(2, f"demo_guard: {path} does not exist: no baseline is recorded yet. The gate of Sprint 4.7 "
                           "writes it on the DGX Spark, at the accepted tree: make accept-s4.7\n")
        record, sha256 = bl.load_record(path)
        if args.command == "static":
            try:
                source = path.resolve().relative_to(root).as_posix()
            except ValueError:
                source = str(path)
            found = static_findings(root, record, sha256, source)
        elif args.command == "built":
            found = built_findings(site, record)
        else:
            found = deployed_findings(site, record, run_dir)
            print(f"demo_guard: evidence: {run_dir}")
        ok = lines.take(args.command, found)
        if record_file is not None:
            write_json(record_file, check_record(args.command, found, record, sha256))
        return 0 if ok else 1
    except (GuardError, bl.BaselineError) as error:
        parser.exit(2, f"demo_guard: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
