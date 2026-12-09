#!/usr/bin/env python3
"""Sprint 4.7 integration driver (selector demo_guard). Hardware command, not part of unit discovery.

It runs the guard of the accepted demonstration on the tree it guards: the record
demo-baseline/v1 of rule G1 is written where the tree holds none, the unchanged tree is checked
against it as the guard's own control, three faults are seeded one at a time, and the
demonstration is deployed once more behind them. The record and the checks are those of
scripts/demo_guard.py, called as every later gate of the study calls them. Eight cases, each
graded on its own:

  lock        rule G5: no deployment is live on this host, the MPS control daemon of the
              checkout lists no client and no run of the study holds it. The guard then holds
              the host for each of its deployments
  write       where the tree holds no baseline: one warm-up loop and one graded loop of the
              operation continuous, with the KPI stream on and the page off; the kept O3 records
              of the capture-only visit of the graded loop become the reference, sense_host
              scores each of their windows, and the candidate record is written into the output
              directory. Where the tree holds a baseline, that one is in force and nothing is
              written
  static      the unchanged tree against the record: the frozen files, the native file lists,
              the Makefile recipes, the schema names, the launch specification of each scenario
              and the demonstration suite
  built       ./build-demo.sh --check, both receipts, the adapter tools, the units of the
              cuSense plan, the engine and the recorded inputs against the record
  deployed    a second deployment of two loops, independent of the first: every visit
              functions, the counts that the schedule fixes are those of the record, every
              released block decodes to its original bytes, and sense_host of this tree gives,
              for the same input, the logit of the record within 1e-6 and its location cell
  faults      three faults, each seeded alone and removed again: a changed comment in a source
              file of the sensing core, which static reports as amended and the receipt of the
              core no longer verifies; another cadence of the KPI stream in the profile, which
              static names; and a second CUDA process on the GPU, which lock names. The first
              two are seeded in a copy of the tree: no tracked file is written by this driver
  again       deployed once more, behind the faults
  records     demo_guard.json: the hash of the record, the lines of the three checks, each
              seeded fault with the check that caught it, the medians beside those of the
              record, and the tag that the tree takes once the record is committed

    python tests/integration/demo_guard.py --config configs/integration/demo_guard.json \\
        --output-dir results/runs/s47-spark-001/demo_guard

The output directory must be new. The exit status is 0 only when every check of every case
passed. No latency and no detection rate is graded: the service levels are proposed, the
medians are recorded beside those of the record, and a median beyond its tripwire is a note.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import demo_guard as guard  # noqa: E402
import run_demo  # noqa: E402
from ocudu_cuda_isac.evaluation import baseline as bl  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402
from ocudu_cuda_isac.evaluation.deployment import DeploymentError  # noqa: E402

CONFIG_SCHEMA = "integration-config/demo_guard/v1"
GRADE_SCHEMA = "integration-grade/demo_guard/v1"
RECORD_SCHEMA = "demo-guard/v1"
RECORD_FILE = "demo_guard.json"
CANDIDATE_FILE = "baseline.json"
CASES = ("lock", "write", "static", "built", "deployed", "faults", "again", "records")
CONFIG_FIELDS = {"schema", "selector", "profile", "baseline", "loops", "reason", "faults", "expect"}
FAULTS = ("source", "profile", "client")
OPEN = ("the record in the tree and its tag: experiments/demo/baseline.json is committed with the acceptance of this "
        "sprint, and its tree is tagged demo-baseline-1",
        "calibrated service levels: stage T8 of the study calibrates them, and until then every median here is recorded "
        "and not graded")


class ConfigError(ValueError):
    """The configuration or the run setup is unusable. Nothing was graded."""


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Grade:
    """Collects PASS, FAIL and NOTE lines. A case passes only when it has no FAIL line."""

    def __init__(self):
        self.lines, self.results = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self._line(("PASS" if passed else "FAIL") + f"  S4.7 {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, told):
        self._line(f"NOTE  S4.7 {case} {told}")

    def take(self, case, findings):
        """The findings of a check of the guard, each as a check of this case. Returns whether none failed."""
        for item in findings:
            if item["state"] == "note":
                self.note(case, f"{item['name']}: {item['detail']}")
            else:
                self.check(case, item["name"], item["state"] == "pass", item["detail"])
        return bl.passed(findings)

    def _line(self, line):
        self.lines.append(line)
        print(line, flush=True)


def load_config(path):
    try:
        config = read_json(path)
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != "demo_guard":
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object with exactly: "
                          + ", ".join(sorted(CONFIG_FIELDS)))
    try:
        faults, expect = config["faults"], config["expect"]
        if config["loops"] != guard.LOOPS:
            raise ConfigError(f"loops is {guard.LOOPS}: the check deployed runs one warm-up loop and one graded loop")
        if set(faults) != set(FAULTS) or set(faults["source"]) != {"file", "append"} \
                or set(faults["profile"]) != {"find", "replace"} or set(faults["client"]) != {"ready_timeout_s"}:
            raise ConfigError("faults names source with file and append, profile with find and replace, and client with "
                              "ready_timeout_s")
        if bl.tree_of(faults["source"]["file"]) is None or faults["profile"]["find"] == faults["profile"]["replace"] \
                or not faults["source"]["append"]:
            raise ConfigError("the source fault changes a file of a native tree, and the profile fault changes one value "
                              "of the profile of the tree")
        if set(expect) != {"scenarios", "min_reference_windows"} \
                or any(type(value) is not int or value < 1 for value in expect.values()) \
                or type(faults["client"]["ready_timeout_s"]) is not int or faults["client"]["ready_timeout_s"] < 1:
            raise ConfigError("expect names scenarios and min_reference_windows, each a positive integer")
        if not all(isinstance(config[key], str) and config[key].strip() for key in ("profile", "baseline", "reason")):
            raise ConfigError("profile and baseline name files of the checkout, and reason says why the record is written")
    except (KeyError, TypeError) as error:
        raise ConfigError(f"the configuration is incomplete or unusable: {error!r}") from None
    return config


class Setup:
    """What every case shares: the configuration, the host, the record in force and what each check found."""

    def __init__(self, config, out, args):
        self.config, self.out, self.args, self.rehearsal = config, out, args, args.rehearsal
        profile = Path(config["profile"])
        self.profile_path = profile if profile.is_absolute() else ROOT / profile
        # A rehearsal keeps the states of rule G5 in its own directory: it runs no process on the GPU, and a
        # deployment of this checkout that is live beside it is none of its business.
        self.site = guard.Site(ROOT, None if self.profile_path == ROOT / bl.PROFILE else self.profile_path,
                               args.adapter_build, args.core_build, args.s36_run, args.s35_run, args.rehearsal,
                               out / "host" if args.rehearsal else None)
        named = Path(args.baseline) if args.baseline else Path(config["baseline"])
        self.tree_baseline = named if named.is_absolute() else ROOT / named
        self.path = self.record = self.sha256 = None
        self.written = False
        self.findings, self.faults = {}, []

    def sensor(self):
        """How the deployments of this gate ran sense_host: from the launch of a visit of the newest one."""
        for name in ("again", "deployed", "write"):
            home = self.out / name / "deployment"
            if (home / dep.START_FILE).is_file():
                bundle = dep.open_bundle(home, run_demo.KNOWN_MODELS, strict=False)
                graded = {item["scenario"]: item for item in guard.graded_visits(bundle)}
                if guard.REPLAYING_SCENARIO in graded:
                    return guard.sensor_of(guard.spec_of(bundle, graded[guard.REPLAYING_SCENARIO]))
        raise guard.GuardError("no deployment of this gate launched sense_host")


# ---------------------------------------------------------------- cases
def run_lock(setup, grader):
    found = guard.lock_findings(setup.site)
    free = bl.passed(found)
    grader.check("lock", "free", free,
                 "this host is free for a deployment of the guard: " + "; ".join(item["detail"] for item in found)
                 + ". The guard holds it for each of its deployments, so that ./start-demo.sh is refused meanwhile"
                 if free else "; ".join(item["detail"] for item in found if item["state"] == "fail"))
    return {"findings": found}


def run_write(setup, grader):
    name, config = "write", setup.config
    if setup.tree_baseline.is_file():
        setup.path = setup.tree_baseline
        setup.record, setup.sha256 = bl.load_record(setup.path)
        held = setup.record["hardware"] is not None
        grader.check(name, "in force", held,
                     f"the tree holds version {setup.record['version']} of {bl.SCHEMA}, {setup.sha256[:16]}, written on "
                     f"{setup.record['written'].get('host')} at {setup.record['written'].get('utc')}: a baseline is "
                     "written once, so this gate writes none and checks the tree against the one in force" if held else
                     f"{setup.path} holds no hardware part: it was not written by this gate on a hardware host")
        return {"written": False, "version": setup.record["version"], "sha256": setup.sha256}
    static, hardware = guard.candidate(setup.site, setup.out / name, say=lambda line: print(line, flush=True))
    reference, schedule = hardware["reference"], hardware["schedule"]
    names = list(hardware["counts"])
    grader.check(name, "deployment", len(names) == config["expect"]["scenarios"],
                 f"python scripts/run_demo.py --loops {guard.LOOPS} --kpi on --gui off deployed the accepted tree as "
                 f"{hardware['deployment']['run']}: each of {len(names)} scenarios functions in the warm-up loop and in the "
                 f"graded loop, on the schedule {str(schedule['offered_sha256'])[:16]} of {schedule['opportunities']} "
                 f"releases, with the model {str(hardware['model'].get('artifact_sha256'))[:16]}"
                 + ("" if hardware["engine"] is None else f" and the engine {str(hardware['engine'].get('sha256'))[:16]}")
                 + f"; the guard held the host meanwhile ({bl.STUDY_STATE})")
    windows = reference["windows"]
    grader.check(name, "reference", len(windows) >= config["expect"]["min_reference_windows"],
                 f"the {reference['files']} files that obs_tail kept of the O3 ring in {reference['visit']} are the "
                 f"reference, {reference['sha256'][:16]}, copied to {reference['directory']}: "
                 f"sense_host, {reference['sensor']['entry']} on {reference['sensor']['engine_backend']}, scored "
                 f"{len(windows)} of their windows, and the record keeps the digest of the input, the logit and the "
                 f"location cell of each; logits from {min(item['logit'] for item in windows):.6f} to "
                 f"{max(item['logit'] for item in windows):.6f}"
                 if len(windows) >= config["expect"]["min_reference_windows"] else
                 f"sense_host scored {len(windows)} windows of the reference records, and the gate needs "
                 f"{config['expect']['min_reference_windows']}")
    record = bl.new_record(static, hardware, config["reason"], guard.written_by(setup.site, "write"))
    setup.path = setup.out / CANDIDATE_FILE
    setup.sha256, setup.record, setup.written = bl.write_record(setup.path, record), record, True
    units = hardware["units"]
    grader.check(name, "record", True,
                 f"{CANDIDATE_FILE} is version 1 of {bl.SCHEMA}, {setup.sha256[:16]}: {len(record['frozen'])} frozen "
                 f"files, {len(record['native']['files'])} files of the three native trees, "
                 f"{len(record['suite']['files'])} files of the demonstration suite with {record['suite']['cases']} cases "
                 f"in {len(record['suite']['modules'])} modules, {len(record['shared'])} shared files, "
                 f"{len(record['recipes']['targets'])} recipes, {len(record['schemas'])} schema names and the launch "
                 f"specification of {len(record['launch']['order'])} scenarios; from the hardware "
                 + ("the tools of the adapter, " if hardware["tools"]["adapter"] else "")
                 + f"the {len(units)} units of the cuSense plan, the recorded inputs, "
                 f"{sum(len(item) for item in hardware['counts'].values())} counts that the schedule fixes and the "
                 "reference. It is the candidate: the gate puts it into the tree when it ends ACCEPTED")
    return {"written": True, "version": 1, "sha256": setup.sha256, "deployment": hardware["deployment"]["run"],
            "reference_windows": len(windows)}


def run_static(setup, grader):
    found = guard.static_findings(ROOT, setup.record, setup.sha256, setup.path.name, tags=not setup.rehearsal)
    setup.findings["static"] = found
    grader.take("static", found)
    return {"passed": bl.passed(found), "owed": next((item.get("owed") for item in found
                                                      if item["name"] == "demonstration suite"), None)}


def run_built(setup, grader):
    found = guard.built_findings(setup.site, setup.record)
    setup.findings["built"] = found
    grader.take("built", found)
    return {"passed": bl.passed(found)}


def run_deployed(setup, grader, case="deployed"):
    found = guard.deployed_findings(setup.site, setup.record, setup.out / case, say=lambda line: print(line, flush=True))
    setup.findings[case] = found
    grader.take(case, found)
    medians = next((item.get("medians") for item in found if item["name"] == "medians"), None)
    return {"passed": bl.passed(found), "medians": medians,
            "deployment": next((item.get("deployment") for item in found if item["name"] == "loops"), None)}


def verify_core(tree, build):
    """The receipt of the sensing core against the sources of a tree, by the builder of that tree: (status, said)."""
    done = subprocess.run([sys.executable, str(tree / "scripts/native_core.py"), "verify", "--build-dir", str(build)],
                          capture_output=True, text=True, timeout=600, check=False)
    return done.returncode, (done.stderr.strip().splitlines() or ["the receipt verifies"])[-1]


def second_client(setup, where):
    """A second CUDA process on the GPU: sense_host, warm and a client of the MPS daemon, with no ring to read.

    Returns (process, mps daemon to stop or None). The process waits for a ring that never
    comes, which leaves the time to ask the lock, and is ended by the caller.
    """
    import run_m1
    config, sensor = setup.site.launch_config()["mps"], setup.sensor()
    mps = run_m1.Mps(run_m1.Host(), ROOT / config["pipe_dir"], ROOT / config["log_dir"])
    state = mps.start()
    (where / "sensor").mkdir(parents=True)
    command = [sensor["tool"], "--socket", str(where / "no-ring.sock"), "--artifact", sensor["artifact"], "--output-dir",
               str(where / "sensor"), "--device", sensor["device"], "--engine", sensor["engine"], "--expect-sha256",
               sensor["expect"], "--ready-file", str(where / "ready"), "--connect-ms", "120000", "--idle-ms", "120000"] \
        + (["--engine-dir", sensor["engine_dir"]] if sensor["engine_dir"] else [])
    with open(where / "sense_host.log", "wb") as log:
        log.write((shlex.join(command) + "\n").encode())
        log.flush()
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **mps.env()),
                                   start_new_session=True)
    deadline = time.monotonic() + setup.config["faults"]["client"]["ready_timeout_s"]
    while not (where / "ready").exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    if not (where / "ready").exists():
        process.kill()
        process.wait()
        if state == "started":
            mps.stop()
        raise guard.GuardError(f"sense_host did not become ready as a second CUDA process (status {process.poll()}): see "
                               f"{where / 'sense_host.log'}")
    return process, mps if state == "started" else None


def run_faults(setup, grader):
    name, config, out = "faults", setup.config["faults"], setup.out / "faults"
    out.mkdir()
    core_build = setup.site.builds()[1]
    tree = guard.scratch_copy(ROOT, out / "tree")
    source = f"a copy of the tree ({tree.relative_to(setup.out)})"

    def static(label):
        found = guard.static_findings(tree, setup.record, setup.sha256, setup.path.name, tags=not setup.rehearsal)
        write_json(out / f"static-{label}.json", found)
        return found

    # ---- The copy is the tree: unchanged, it passes static and the receipt of the core verifies against it.
    clean = static("clean")
    status, said = verify_core(tree, core_build)
    whole = bl.passed(clean) and status == 0
    grader.check(name, "copy", whole,
                 f"the faults of the tree are seeded in {source}, {len(bl.snapshot(tree))} files, and never in the "
                 "checkout: unchanged, it passes the check static, and the receipt of the sensing core verifies against "
                 "its sources. No tracked file is written by this gate" if whole else
                 f"the unchanged copy does not pass: static {'passed' if bl.passed(clean) else 'failed'}, the receipt of "
                 f"the core: {said[:300]}")
    if not whole:
        return {}

    # ---- 1. A changed comment in a source file of the sensing core.
    path = tree / config["source"]["file"]
    kept = path.read_bytes()
    path.write_bytes(kept + config["source"]["append"].encode("ascii"))
    found = {item["name"]: item for item in static("source")}
    status, said = verify_core(tree, core_build)
    relative = Path(config["source"]["file"]).relative_to(bl.tree_of(config["source"]["file"])).as_posix()
    caught = found["native"]["state"] == "fail" and any(config["source"]["file"] in item for item in found["native"]["amended"]) \
        and status != 0 and "the sources changed since the build" in said and relative in said
    setup.faults.append({"fault": "source", "seeded": f"one comment line appended to {config['source']['file']}",
                         "caught_by": ["static", "built"] if caught else [], "static": found["native"]["detail"],
                         "built": said})
    path.write_bytes(kept)
    reverted = bl.passed(static("source-reverted")) and verify_core(tree, core_build)[0] == 0
    grader.check(name, "source", caught and reverted,
                 f"a changed comment in {config['source']['file']}: static reports it as amended (\""
                 f"{found['native']['detail'][:160]}\"), and the receipt of the sensing core no longer verifies, as the "
                 f"check built reads it (\"{said[:200]}\"). Reverted, both pass again" if caught and reverted else
                 f"the changed comment was not caught by both checks, or the copy did not pass again: static "
                 f"{found['native']['state']}, receipt status {status}: {said[:200]}")

    # ---- 2. Another cadence of the KPI stream in the profile.
    path = tree / bl.PROFILE
    text = path.read_text(encoding="ascii")
    if text.count(config["profile"]["find"]) != 1:
        grader.check(name, "profile", False, f"the profile does not hold {config['profile']['find']!r} once: the fault "
                                             "changes one value")
    else:
        path.write_text(text.replace(config["profile"]["find"], config["profile"]["replace"]), encoding="ascii")
        found = {item["name"]: item for item in static("profile")}
        caught = found["frozen"]["state"] == "fail" \
            and found["frozen"]["amended"] == [f"{bl.PROFILE} (other bytes)"]
        setup.faults.append({"fault": "profile", "seeded": f"{config['profile']['find']} became "
                                                           f"{config['profile']['replace']} in {bl.PROFILE}",
                             "caught_by": ["static"] if caught else [], "static": found["frozen"]["detail"]})
        path.write_text(text, encoding="ascii")
        reverted = bl.passed(static("profile-reverted"))
        grader.check(name, "profile", caught and reverted,
                     f"{config['profile']['find']} became {config['profile']['replace']} in the profile: static names "
                     f"the file (\"{found['frozen']['detail'][:160]}\"). Reverted, it passes again" if caught and reverted
                     else f"the changed profile was not named by static, or the copy did not pass again: "
                          f"{found['frozen']['detail'][:200]}")

    # ---- 3. A second CUDA process on the GPU.
    where, process, mps = out / "client", None, None
    where.mkdir()
    before = os.environ.get("MPS_PACING_FAULT")
    try:
        if setup.rehearsal:
            # No GPU: the MPS double of the rehearsal lists a foreign client when it is told to.
            os.environ["MPS_PACING_FAULT"] = "foreign-client"
            seeded, pid = "the MPS double of the rehearsal lists a client that no arm started", None
        else:
            process, mps = second_client(setup, where)
            seeded, pid = f"sense_host, process {process.pid}, warm on the GPU as a client of the MPS daemon", process.pid
        found, deadline = [], time.monotonic() + 15.0
        while True:
            found = guard.lock_findings(setup.site)
            listed = next(item for item in found if item["name"] == "mps")
            if listed["state"] == "fail" or time.monotonic() > deadline:
                break
            time.sleep(0.25)
        caught = listed["state"] == "fail" and (pid is None or pid in listed["clients"])
    finally:
        if process is not None:
            # Asked to end first: a client that is killed while it holds a context can leave its server in a fault.
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if mps is not None:
            mps.stop()
        if before is None:
            os.environ.pop("MPS_PACING_FAULT", None)
        else:
            os.environ["MPS_PACING_FAULT"] = before
    write_json(where / "lock.json", found)
    setup.faults.append({"fault": "client", "seeded": seeded, "caught_by": ["lock"] if caught else [],
                         "lock": listed["detail"]})
    free, deadline = False, time.monotonic() + 15.0
    while not free and time.monotonic() < deadline:
        free = bl.passed(guard.lock_findings(setup.site))
        if not free:
            time.sleep(0.25)
    grader.check(name, "client", caught and free,
                 f"a second CUDA process on the GPU, {seeded}: lock refuses and names it (\"{listed['detail'][:160]}\"). "
                 "Ended, the host is free again" if caught and free else
                 f"the second CUDA process was not named by lock, or the host was not free again behind it: "
                 f"{listed['detail'][:200]}")
    return {"faults": [dict(item) for item in setup.faults]}


def run_records(setup, grader, measured):
    name, record = "records", setup.record
    lines = {case: [f"{item['state']} {item['name']}: {item['detail']}" for item in found]
             for case, found in setup.findings.items()}
    caught = {item["fault"]: item["caught_by"] for item in setup.faults}
    tag = bl.tag_of(record)
    made = {
        "schema": RECORD_SCHEMA, "selector": "demo_guard", "run_id": setup.out.name, "graded": False,
        "rehearsal": setup.rehearsal,
        "baseline": {"schema": bl.SCHEMA, "version": record["version"], "sha256": setup.sha256,
                     "written_by_this_gate": setup.written,
                     "file": CANDIDATE_FILE if setup.written else str(setup.path), "in_the_tree": bl.BASELINE_FILE,
                     "reason": record["reason"], "written": record["written"]},
        "checks": {case: {"passed": bl.passed(found), "lines": lines[case]} for case, found in setup.findings.items()},
        "faults": setup.faults,
        "deployments": {case: (measured.get(case) or {}).get("deployment") for case in ("write", "deployed", "again")},
        "reference": {key: record["hardware"]["reference"][key] for key in ("run", "directory", "files", "sha256", "visit")}
        | {"windows": len(record["hardware"]["reference"]["windows"])},
        "medians_us": {"status": "recorded, not graded: no level is calibrated", "scenario": guard.MEDIAN_SCENARIO,
                       "tripwires": dict(bl.TRIPWIRES_US),
                       "baseline": {key: record["hardware"]["medians"].get(key) for key in bl.medians_of(None)},
                       "deployed": (measured.get("deployed") or {}).get("medians"),
                       "again": (measured.get("again") or {}).get("medians")},
        "demonstration_suite_owed": (measured.get("static") or {}).get("owed"),
        "tag": {"name": tag, "state": "set by a person once the record is committed in the tree",
                "command": f"git tag -a {tag} -m \"Baseline {record['version']} of the accepted demonstration\""},
        "every_later_gate": ["python scripts/demo_guard.py static, first", "python scripts/demo_guard.py built, after its "
                             "builds", "python scripts/demo_guard.py deployed, last"],
        "open": list(OPEN)}
    write_json(setup.out / RECORD_FILE, made)
    whole = all(caught.get(fault) for fault in FAULTS) and all(made["checks"].get(case, {}).get("passed")
                                                               for case in ("static", "built", "deployed", "again"))
    grader.check(name, "record", whole,
                 f"{RECORD_FILE} holds the hash of the baseline, {setup.sha256[:16]}, version {record['version']}, "
                 + ("written by this gate" if setup.written else "in force before this gate")
                 + f"; the lines of the checks static, built and deployed on the unchanged tree and of deployed once "
                 f"more, {sum(len(item) for item in lines.values())} lines; and the three seeded faults, each with the "
                 "check that caught it: " + ", ".join(f"{fault} by {' and '.join(caught[fault])}" for fault in FAULTS)
                 + f". The tree takes the tag {tag} once the record is committed" if whole else
                 "a check of the unchanged tree did not pass, or a seeded fault was not caught: "
                 + ", ".join(f"{fault} by {' and '.join(caught.get(fault) or ['nothing'])}" for fault in FAULTS))
    return {"record": RECORD_FILE, "faults_caught": caught}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for the run")
    parser.add_argument("--baseline", type=Path, help="the record of the tree (default: the configuration)")
    parser.add_argument("--adapter-build", type=Path, help="adapter build against the patched receiver")
    parser.add_argument("--core-build", type=Path, help="build of the sensing core")
    parser.add_argument("--s36-run", type=Path, help="run directory of the accepted Sprint 3.6 gate (default: the newest)")
    parser.add_argument("--s35-run", type=Path, help="run directory of the accepted Sprint 3.5 gate (a rehearsal names it)")
    parser.add_argument("--rehearsal", action="store_true",
                        help="development host: doubles of the launcher and the host twin of the core; the hardware "
                             "gate stays open")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.exit(2, f"demo_guard: {args.output_dir} already exists. Evidence is never overwritten.\n")
    try:
        config = load_config(args.config)
        run_demo.readers()
    except (ConfigError, DeploymentError) as error:
        parser.exit(2, f"demo_guard: {error}\n")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    setup = Setup(config, out, args)
    grader, measured = Grade(), {}

    def guarded(case, action, default=None):
        before = len(grader.results)
        try:
            return action()
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
            return default
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")

    def passed(case):
        return any(item["case"] == case for item in grader.results) \
            and all(item["passed"] for item in grader.results if item["case"] == case)

    def blocked(cases, reason):
        for case in cases:
            grader.check(case, "control", False, reason)

    measured["lock"] = guarded("lock", lambda: run_lock(setup, grader), {})
    if not passed("lock"):
        blocked(CASES[1:], "this host is not free: nothing is deployed beside a deployment, a client of the MPS daemon or "
                           "a run of the study")
    else:
        measured["write"] = guarded("write", lambda: run_write(setup, grader), {})
        if not passed("write") or setup.record is None:
            blocked(CASES[2:], "no baseline is in force: the tree did not deploy the demonstration, or its record could "
                               "not be written")
        else:
            measured["static"] = guarded("static", lambda: run_static(setup, grader), {})
            measured["built"] = guarded("built", lambda: run_built(setup, grader), {})
            measured["deployed"] = guarded("deployed", lambda: run_deployed(setup, grader), {})
            if not passed("deployed"):
                # The unchanged tree is the control of the guard: a guard that fails it has shown nothing of a fault.
                blocked(CASES[5:], "the unchanged tree did not pass the check deployed: the guard has no control, and no "
                                   "fault is seeded")
            else:
                measured["faults"] = guarded("faults", lambda: run_faults(setup, grader), {})
                measured["again"] = guarded("again", lambda: run_deployed(setup, grader, "again"), {})
                measured["records"] = guarded("records", lambda: run_records(setup, grader, measured), {})

    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in CASES if passed(case)]
    whole = not failed and len(passed_cases) == len(CASES)
    gate = "closed" if whole and not args.rehearsal else \
        "open: a rehearsal runs no receiver, no kernel on a device and no MPS daemon" if args.rehearsal else "open"
    grade = {"schema": GRADE_SCHEMA, "selector": "demo_guard", "run_id": out.name, "cases": len(CASES),
             "cases_passed": len(passed_cases), "cases_failed": len(CASES) - len(passed_cases),
             "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
             "judgment": "pass" if whole else "fail", "hardware_gate": gate, "rehearsal": args.rehearsal,
             "reason": "every check of every case passed" if not failed else
                       f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
             "baseline": None if setup.record is None else {"version": setup.record["version"], "sha256": setup.sha256,
                                                            "written_by_this_gate": setup.written},
             "faults_caught": {item["fault"]: item["caught_by"] for item in setup.faults},
             "graded_latency": "none: the service levels are proposed until stage T8 of the study calibrates them",
             "open": list(OPEN), "results": grader.results}
    write_json(out / "grade.json", grade)
    write_json(out / "comparison.json", measured)
    (out / "grade.txt").write_text("\n".join(grader.lines) + "\n", encoding="ascii")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/demo_guard/v1", "run_id": out.name, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": shlex.join([sys.executable, *sys.argv]), "config": config, "config_sha256": digest(args.config),
        "rehearsal": args.rehearsal, "host": platform.node(), "machine": platform.machine(),
        "python": platform.python_version(), "commit": guard.commit_of(ROOT), "driver_sha256": digest(__file__),
        "guard_sha256": digest(ROOT / "scripts/demo_guard.py"),
        "record_sha256": digest(ROOT / "src/ocudu_cuda_isac/evaluation/baseline.py"),
        "runner_sha256": digest(ROOT / "scripts/run_demo.py"),
        "profile_sha256": digest(setup.profile_path) if setup.profile_path.is_file() else None,
        "baseline": None if setup.path is None else str(setup.path),
        "axes": {"split": "staged_harness", "receiver_stage": "o3_native_estimate, with o2_pilot_ls beside it",
                 "ue_realization": "replayed channel, no UE", "host_stack": "DeepSig-OCUDU", "placement": "one_spark",
                 "gpu_sharing": "mps_default, with time_slicing as a labeled control", "runtime": "native",
                 "memory_path": "pinned_host_ring", "model": "cusense_cnn", "operation": "continuous"},
        "files": [name for name in (RECORD_FILE, CANDIDATE_FILE, "grade.json", "grade.txt", "comparison.json")
                  if (out / name).is_file()]})
    print(f"demo_guard: {grade['cases_passed']} of {grade['cases']} cases, {grade['checks_passed']} of "
          f"{grade['checks']} checks, judgment {grade['judgment']}, hardware gate {gate.split(':')[0]} "
          f"({out / 'grade.json'})")
    return 0 if whole else 1


if __name__ == "__main__":
    sys.exit(main())
