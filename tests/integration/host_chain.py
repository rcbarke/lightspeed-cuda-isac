#!/usr/bin/env python3
"""Implementation index I-12 integration driver (selector host_chain). A command of the gate, not part of unit discovery.

It launches nothing. The chain of a further host is a job that runs outside any gate, through
scripts/host_chain.py, which stops at the first gate that fails and resumes there. This driver
reads what that tool left, as the gates of I-03 and of I-06 read their jobs. Two modes:

  chain      on the further host, the gate of the step: host_chain.json of this host. Cases:
    inputs     every profile under configs/hosts verifies, the list verifies, the profile of the
               reference host changes no key of a frozen configuration, and every script and every
               frozen configuration that a gate names is in this tree
    record     the record verifies against the state that the chain kept and against the list as
               this tree holds it: a list that changed since a gate passed leaves that gate open
    gates      one line for each gate of the list: passed, in which attempt, at which commit
    copied     the carry by its record, the artifacts by the hashes of the protocol draft, the
               scores of every copied artifact beside those of the reference host, and the engines
               of this host in the protocol draft
    differences  every difference from the reference host, the overlays with every key they
               changed, and each line that the chain wrote for a gate script. Recorded, not graded
  reference  on the reference host, the quick check of the step: the case inputs, and the case
    carry      the newest carry that this host staged verifies against its own record, file by
               file, with the command that sends it. A host that staged none is told how

    python tests/integration/host_chain.py --config configs/integration/host_chain.json \\
        --output-dir results/runs/i12-station-001/host_chain
    python tests/integration/host_chain.py --config configs/integration/host_chain.json --plan

The output directory must be new. --plan resolves the configuration, the profiles, the list and
every overlay, launches nothing and writes nothing: the quick check of the step runs it first.
The exit status is 0 only when every check of every case passed. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import hashlib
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
from ocudu_cuda_isac.evaluation import host_chain as hc  # noqa: E402
from ocudu_cuda_isac.evaluation.host_chain import HostChainError  # noqa: E402
import host_chain as tool  # noqa: E402

CONFIG_SCHEMA = "integration-config/host_chain/v1"
GRADE_SCHEMA = "integration-grade/v1"
SELECTOR, INDEX = "host_chain", "I-12"
MODES = {"chain": ("inputs", "record", "gates", "copied", "differences"), "reference": ("inputs", "carry")}
CONFIG_FIELDS = ("schema", "selector", "index", "mode", "list", "profiles", "runs", "expect")


class DriverError(ValueError):
    """The configuration of the driver cannot be used. The message says why."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self._line(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self._line(f"NOTE  {INDEX} {case} {detail}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]

    def _line(self, line):
        # A line of a grade is one line of printable text, whatever a record held.
        line = "".join(char if " " <= char <= "~" else " " for char in line)
        self.lines.append(line)
        print(line, flush=True)


def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DriverError(f"cannot read {path}: {error}") from None
    if not isinstance(config, dict) or config.get("schema") != CONFIG_SCHEMA or config.get("selector") != SELECTOR \
            or config.get("index") != INDEX or set(config) != set(CONFIG_FIELDS):
        raise DriverError(f"{path} is no {CONFIG_SCHEMA} object of {INDEX} with exactly " + ", ".join(CONFIG_FIELDS))
    if config["mode"] not in MODES:
        raise DriverError(f"the mode is one of {', '.join(MODES)}")
    for name in ("list", "profiles", "runs"):
        hc.check_relative(config[name], name)
    if not isinstance(config["expect"], dict) or type(config["expect"].get("gates")) is not int:
        raise DriverError("expect names the count of the gates of the list")
    return config


def resolve(config, root=ROOT):
    """The inputs of a run that need no host: the profiles, the list and every overlay of every profile."""
    root = Path(root)
    profiles = {}
    for path in sorted((root / config["profiles"]).glob("*.json")):
        profile = hc.check_profile(hc.load_json(path, "the profile"))
        if profile["host"] != path.stem:
            raise DriverError(f"{path.name} holds the profile of the host {profile['host']}: a profile is named by its host")
        profiles[profile["host"]] = profile
    references = [name for name, profile in profiles.items() if profile["role"] == "reference"]
    if len(references) != 1:
        raise DriverError(f"{config['profiles']} holds {len(references)} profiles of the role reference, and a study has "
                          "one reference host")
    listing = hc.check_list(hc.load_json(root / config["list"], "the list of the chain"))
    overlays, named = [], []
    for gate in listing["gates"]:
        for step in gate["steps"]:
            for word in step.get("command", []):
                if word.startswith(("scripts/", "tests/", "configs/", "experiments/")) and "{" not in word:
                    named.append(word)
            if "overlay" in step:
                item = step["overlay"]
                named.append(item["of"])
                frozen = hc.load_json(root / item["of"], "the frozen configuration")
                for host, profile in profiles.items():
                    _, changes = hc.overlay(frozen, item["set"], profile, lambda word: word)
                    overlays.append({"gate": gate["id"], "name": item["name"], "of": item["of"], "host": host,
                                     "role": profile["role"],
                                     "changes": [change for change in changes if "{" not in str(change["host"])],
                                     "paths": [change["key"] for change in changes if "{" in str(change["host"])]})
    missing = sorted({name for name in named if not (root / name).is_file()})
    return {"profiles": profiles, "reference": references[0], "listing": listing, "overlays": overlays,
            "named": sorted(set(named)), "missing": missing}


def run_inputs(setup, grader):
    case, config = "inputs", setup["config"]
    found = setup["found"] = resolve(config, setup["root"])
    profiles, listing = found["profiles"], found["listing"]
    grader.check(case, "profiles", True,
                 f"{len(profiles)} profiles verify under {config['profiles']}: "
                 + "; ".join(f"{name} ({profile['role']}, {profile['cpus']['online']} CPUs, PHY {profile['cpus']['phy']}, "
                             f"sensor {profile['cpus']['sensor']}, CUDA architecture {profile['gpu']['cuda_architecture']})"
                             for name, profile in sorted(profiles.items()))
                 + ". No PHY CPU set holds the core of its sensor, of its second consumer or a CPU of its tools")
    gates = [gate["id"] for gate in listing["gates"]]
    grader.check(case, "list", len(gates) == config["expect"]["gates"],
                 f"the list {config['list']} verifies with {len(gates)} gates (expected {config['expect']['gates']}), "
                 f"{hc.sha256_of(listing)[:16]}: {', '.join(gates)}")
    moved = [item for item in found["overlays"] if item["role"] == "reference" and item["changes"]]
    grader.check(case, "reference", not moved,
                 f"the profile of the reference host, {found['reference']}, states the frozen configurations: its "
                 f"overlays of {', '.join(sorted({item['of'] for item in found['overlays']}))} change no key"
                 if not moved else
                 f"the profile of the reference host changes {moved[0]['changes'][0]['key']} of {moved[0]['of']}: it "
                 "states what the frozen configurations hold")
    for item in found["overlays"]:
        if item["role"] != "reference":
            grader.note(case, f"overlay of {item['of']} for {item['host']} in the gate {item['gate']}: "
                              + (", ".join(f"{change['key']} {json.dumps(change['frozen'])} -> {json.dumps(change['host'])}"
                                           for change in item["changes"]) or "no value differs")
                              + (f"; {', '.join(item['paths'])} take a path of the run" if item["paths"] else ""))
    grader.check(case, "tree", not found["missing"],
                 f"the {len(found['named'])} scripts, drivers and frozen configurations that the gates name are in this tree"
                 if not found["missing"] else f"the list names {found['missing'][0]}, which this tree does not hold")
    return found


def run_carry(setup, grader):
    case, root, runs = "carry", setup["root"], setup["root"] / setup["config"]["runs"]
    here = platform.node()
    profile = setup["found"]["profiles"].get(here)
    if profile is None or profile["role"] != "reference":
        grader.check(case, "host", profile is not None,
                     f"this host, {here}, has the profile of the role {profile['role']}: a carry is staged on the reference "
                     f"host, {setup['found']['reference']}, and this case verifies nothing here" if profile else
                     f"this host, {here}, has no profile under {setup['config']['profiles']}")
        return None
    found = sorted(runs.glob(f"{tool.CARRY_PREFIX}*/{tool.CARRY_FILE}"), key=lambda path: path.stat().st_mtime)
    if not found:
        grader.check(case, "staged", True, "this host is the reference host and has staged no carry yet: nothing is "
                                           "verified")
        grader.note(case, "stage it, on the committed tree: python scripts/host_chain.py carry --dry-run, then without "
                          "--dry-run")
        return None
    out = found[-1].parent
    manifest = hc.check_carry(hc.load_json(found[-1], "the record of the carry"))
    problems = hc.verify_files(out / "tree", manifest["files"])
    grader.check(case, "staged", not problems,
                 f"the carry {out.name} verifies against its record {manifest['sha256'][:16]}: {len(manifest['files'])} "
                 f"files and {manifest['bytes'] / 1e9:.2f} GB, staged at commit {str(manifest['commit'])[:7]}"
                 if not problems else f"{len(problems)} file(s) of the carry {out.name} are refused: {problems[0]}")
    keys = manifest["keys"]
    wanted = ("s35_run", "matrix_reference", "controls_reference", "matrix_job", "host_facts")
    cells = manifest["reference"]["cells"]
    grader.check(case, "holds", all(name in keys for name in wanted)
                 and all(f"reference_entry.{cell}" in keys for cell in cells),
                 f"it holds the Sprint 3.5 run {manifest['reference']['s35_run']}, the fits and the scores of the job of "
                 f"I-06 of the plan {manifest['reference']['matrix_plan_16']}, the heads, the templates and the scores of "
                 f"{manifest['reference']['controls_job']}, and a reference entry for each of {', '.join(cells)}")
    grader.note(case, f"the records name this checkout as {', '.join(manifest['recorded_roots']) or 'no absolute path'}, "
                      f"and read {len(manifest['reference']['data_sets'])} episode set(s) under data/episodes, which are "
                      "copied apart; " + str(len(manifest["reference"]["absent"])) + " named path(s) are absent here and "
                      "not copied; " + str(len(manifest["reference"].get("left_out", []))) + " receipt(s) of the builds of "
                      "this host are left out")
    grader.note(case, f"send it: rsync -aH --info=progress2 {out.relative_to(root)}/tree/ USER@HOST:PATH-OF-ITS-CHECKOUT/")
    return {"carry": out.name, "sha256": manifest["sha256"], "files": len(manifest["files"]), "bytes": manifest["bytes"]}


def run_record(setup, grader):
    case, root = "record", setup["root"]
    here = platform.node()
    profile = setup["found"]["profiles"].get(here)
    if profile is None or profile["role"] == "reference":
        grader.check(case, "host", False,
                     f"this host, {here}, is the reference host: the chain is run and accepted on a further host" if profile
                     else f"this host, {here}, has no profile under {setup['config']['profiles']}")
        return None
    directory = tool.chain_directory(root, here)
    path = directory / tool.RECORD_FILE
    if not path.is_file():
        grader.check(case, "present", False, f"{path.relative_to(root)} does not exist: run the chain first, python "
                                             "scripts/host_chain.py run")
        return None
    record = hc.load_json(path, "the record of the chain")
    counts = hc.check_record(record)
    state = hc.load_json(directory / tool.STATE_FILE, "the state of the chain")
    listing = setup["found"]["listing"]
    now = hc.verdicts(listing["gates"], state)
    same = [(line["id"], line["verdict"]) for line in now] == [(line["id"], line["verdict"]) for line in record["gates"]]
    grader.check(case, "present", True, f"{path.relative_to(root)} is a host-chain/v1 record of {record['host']} with "
                                        f"{counts['gates']} gates, written {record['created_utc']}")
    grader.check(case, "current", same and record["list"]["sha256"] == hc.sha256_of(listing),
                 "the record is that of the list as this tree holds it and of the state that the chain kept"
                 if same and record["list"]["sha256"] == hc.sha256_of(listing) else
                 "the list changed since the record was written, or the record is not that of the kept state: run the "
                 "chain again, which runs only the gates that have not passed")
    grader.check(case, "passed", record["passed"], record["evidence"])
    shutil.copyfile(path, setup["out"] / tool.RECORD_FILE)
    setup["record"], setup["directory"] = record, directory
    return {"gates": counts["gates"], "passed": counts["passed"]}


def run_gates(setup, grader):
    case, record = "gates", setup.get("record")
    if record is None:
        grader.check(case, "record", False, "no record of the chain was read")
        return None
    for line in record["gates"]:
        grader.check(case, line["id"], line["verdict"] == "passed",
                     f"{line['ticket']}: {line['verdict']}"
                     + (f" in attempt {line['attempt']} of {line['attempts']}, at commit {str(line['commit'])[:7]}, in "
                        f"{line['seconds']:.0f} s ({line['directory']})" if line["verdict"] == "passed" else
                        f": {line['reason']}" if line["reason"] else ""))
    commits = sorted({str(line["commit"])[:7] for line in record["gates"] if line["verdict"] == "passed"})
    grader.note(case, f"rebuilt on this host: {'; '.join(record['rebuilt']) or 'nothing'}")
    grader.note(case, f"copied and verified by hash: {'; '.join(record['copied']) or 'nothing'}")
    if len(commits) > 1 or record["trial"]:
        grader.note(case, f"the gates passed at the commits {', '.join(commits)}"
                          + (f"; on a tree with uncommitted changes: {', '.join(record['trial'])}" if record["trial"] else ""))
    return {"commits": commits, "trial": record["trial"]}


def run_copied(setup, grader):
    case, record = "copied", setup.get("record")
    if record is None:
        grader.check(case, "record", False, "no record of the chain was read")
        return None
    carried = record.get("carried") or {}
    grader.check(case, "carry", bool(carried),
                 f"the carry {carried.get('name')} of {carried.get('host')} verified by its record "
                 f"{str(carried.get('sha256'))[:16]}, and {carried.get('artifacts_by_protocol')} artifacts by the hashes of "
                 "the protocol draft; staged at commit " + str(carried.get("commit"))[:7]
                 + (", the commit of this chain" if carried.get("same_commit") else
                    f", and the chain verified it at {str(carried.get('commit_here'))[:7]}") if carried else
                 "the record names no carry")
    scores = record.get("scores") or {}
    for name in ("matrix", "controls", "templates"):
        found = scores.get(name)
        grader.check(case, f"scores {name}", bool(found) and found["rows"] >= 1 and found["passed"] == found["rows"],
                     f"{found['rows']} rows, {found['windows']} windows joined; {found['equal_input']} rows on equal bytes "
                     f"within {found['tolerance']['equal_input']:g} and {found['other_input']} on windows of this host's "
                     f"receiver within {found['tolerance']['other_input']:g}; the largest difference "
                     f"{found['largest'] if found['largest'] is None else format(found['largest'], '.3e')}, "
                     f"{found['beyond']} beyond the tolerance, {found['flips']} flip(s) listed and none a failure "
                     f"({found['file']})" if found else "the chain compared no score of this job")
    engines = record.get("engines") or []
    grader.check(case, "engines", bool(engines),
                 f"the protocol draft holds the {len(engines)} engines that this host built: "
                 + "; ".join(f"{item['cell_profile']} {item['sha256'][:16]} of the artifact {item['artifact_sha256'][:16]}, "
                             f"{item['library']} on {item['device']}" for item in engines)
                 if engines else "the record names no engine of this host")
    return {"scores": {name: scores[name]["rows"] for name in scores}, "engines": len(engines)}


def run_differences(setup, grader):
    case, record = "differences", setup.get("record")
    if record is None:
        grader.check(case, "record", False, "no record of the chain was read")
        return None
    found = record["differences"]
    listed = {name: len(found.get(name) or []) for name in ("preflight", "builds", "cpu_map")}
    grader.check(case, "listed", found.get("builds") is not None,
                 f"against the reference host {record['reference_host']}: {listed['preflight']} difference(s) of the host, "
                 f"{listed['builds']} of the builds and {listed['cpu_map']} of the CPU map are listed in host_chain.json. A "
                 "difference is no failure: a host builds what belongs to it")
    for item in (found.get("preflight") or []) + (found.get("builds") or []) + (found.get("cpu_map") or []):
        grader.note(case, f"{item['fact']}: here {json.dumps(item['here'])}, reference {json.dumps(item['reference'])}")
    packages = found.get("packages") or {}
    if packages:
        grader.note(case, f"packages: {len(packages.get('differ', []))} differ in version"
                          + "".join(f"; {item['package']} {item['here']} here, {item['reference']} there"
                                    for item in packages.get("differ", [])[:6])
                          + f"; {len(packages.get('here_alone', []))} here alone, "
                            f"{len(packages.get('reference_alone', []))} there alone")
    for item in record["overlays"]:
        grader.note(case, f"overlay {item['name']} of {item['of']} in the gate {item['gate']}: "
                          + (", ".join(f"{change['key']} {json.dumps(change['frozen'])} -> {json.dumps(change['host'])}"
                                       for change in item["changes"]) or "no value differs"))
    for item in record["verdict_lines"]:
        grader.note(case, f"the verdict line of Sprint {item['sprint']} in {item['file']} was written by "
                          f"{item['written_by']} and by no gate script: {item['reason']} Read by: {item['reads']}")
    return listed


RUNNERS = {"inputs": run_inputs, "carry": run_carry, "record": run_record, "gates": run_gates, "copied": run_copied,
           "differences": run_differences}


def plan(config, root=ROOT):
    found = resolve(config, root)
    print(f"host_chain: the mode {config['mode']}, cases {', '.join(MODES[config['mode']])}")
    print(f"  profiles: {', '.join(sorted(found['profiles']))}; reference host {found['reference']}")
    print(f"  list: {len(found['listing']['gates'])} gates, {hc.sha256_of(found['listing'])[:16]}")
    for item in found["overlays"]:
        print(f"  overlay {item['name']} for {item['host']}: {len(item['changes'])} value(s) differ, "
              f"{len(item['paths'])} path(s) of the run")
    if found["missing"]:
        print(f"host_chain: the list names {found['missing'][0]}, which this tree does not hold", file=sys.stderr)
        return 1
    if len(found["listing"]["gates"]) != config["expect"]["gates"]:
        print(f"host_chain: the list holds {len(found['listing']['gates'])} gates, and the configuration expects "
              f"{config['expect']['gates']}", file=sys.stderr)
        return 1
    print("host_chain: the plan resolves; nothing was launched or written")
    return 0


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the records of this run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan(config, root)
    except (DriverError, HostChainError) as error:
        parser.exit(2, f"host_chain: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "host_chain: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"host_chain: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, cases = Grader(), MODES[config["mode"]]
    setup = {"config": config, "out": out, "root": Path(root), "found": None}
    measured = {}
    for case in cases:
        before = len(grader.results)
        try:
            if case != "inputs" and setup["found"] is None:
                grader.check(case, "inputs", False, "the inputs did not resolve")
                continue
            measured[case] = RUNNERS[case](setup, grader)
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")
    failed = grader.failed()
    cases_passed = [case for case in cases if not grader.failed(case)]
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "mode": config["mode"],
        "cases": len(cases), "cases_passed": len(cases_passed), "cases_failed": len(cases) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: a check failed",
        "acceptance": "the chain of a host is a build acceptance: it grades no latency and no detection",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "measured": measured, "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(cases)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (Path(root) / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": digest(args.config)},
        "launched": "nothing: the chain is run by scripts/host_chain.py, and this driver reads what it left",
        "files": {path.name: digest(path) for path in files}})
    print(f"host_chain: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
