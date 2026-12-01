#!/usr/bin/env python3
"""Sprint 4.3 integration driver (selector advisor_demo). Hardware command, not part of unit discovery.

It deploys the demonstration twice with scripts/run_demo.py, on the ordered list of scenarios of
the experiment profile: once in the operation test, which runs every scenario exactly once and
says of each whether it functions, and then, only when that pass functions, in the operation
continuous, which loops through the list and wraps from the last scenario to the first. Both are
the same runner, the same loop and the same visit. The controls are the run that Sprint 4.2
accepted, the Sprint 4.1 run it reduced, and the Sprint 3.6 and 3.5 runs that one names: the
deployment replays the entries of the accepted scorecard with the engine and the artifact of
those runs. Eight cases, each graded on its own:

  control      the Sprint 4.2 run is ACCEPTED with a closed hardware gate and names the Sprint 4.1
               run and the runs behind it; the profile holds a list that the rules accept, the
               default operation continuous, proposed bounds and the levels of that scorecard
  test         one pass: every scenario launched exactly once, in list order; each functions on
               every check of a verdict, the comparison of its KPI stream with its scorecard
               among them since Sprint 4.4; every released block decoded to its original bytes;
               every label as the entry names it; the counts that the schedule fixes are those
               of the accepted scorecard; and every tool has the bytes of the accepted Sprint 4.1
               run
  continuous   the loops of the configuration after the pass: every scenario in list order in
               every loop, the first loop a warm-up, two wraps at least; every visit reduced and
               reconciled, none interrupted; every transition measured against its bound; the
               graded loops span the declared time and keep every raw record
  one_path     both operations ran one code path: they froze the same list, levels, tools, model
               and schedule, and the launch specification of every scenario is the same in the
               pass and in every loop, apart from the directory of its visit
  replay       each finished deployment is replayed without hardware: every visit counted again
               from its raw files and reduced again to the scorecard it archived
  gates        the three count gates on the concurrent visit of every graded loop, beside its
               controls: not graded while the service levels are proposed, with their counts
  faults       the two diagnostics: the sensor is ended while the receiver runs, every released
               block decodes, what was lost is counted, and the live file keeps what was published
  records      advisor_demo.json: both deployments with their visits, verdicts, transitions and
               retention, the pooled scorecard of every scenario over the graded loops, and what
               is open; nothing of it is graded

    python tests/integration/advisor_demo.py --config configs/integration/advisor_demo.json \\
        --s42-run results/runs/s42-spark-001 --output-dir results/runs/s43-spark-001/advisor_demo

The output directory must be new. The exit status is 0 only when every check of every case
passed. No latency and no detection rate is graded: the service levels are proposed until Sprint
4.6 calibrates them, and no held-out episode is read. The page of a deployment is built since
Sprint 4.5 and is attached by the gate of that sprint, not by this one: the gate says so and
never counts it as passed. The KPI check of a visit is built since Sprint 4.4
and decides like the others; the feed of a deployment is graded by the gate of that sprint.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shlex
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_demo  # noqa: E402
import show_demo  # noqa: E402
from ocudu_cuda_isac.evaluation import demo  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402
from ocudu_cuda_isac.evaluation.deployment import DeploymentError  # noqa: E402

CONFIG_SCHEMA = "integration-config/advisor_demo/v1"
GRADE_SCHEMA = "integration-grade/advisor_demo/v1"
RECORD_SCHEMA = "advisor-demo/v1"
RECORD_FILE = "advisor_demo.json"
CASES = ("control", "test", "continuous", "one_path", "replay", "gates", "faults", "records")
CONFIG_FIELDS = {"schema", "selector", "profile", "control", "continuous", "known_answers", "expect"}
EXPECT_FIELDS = {"min_loops_after_warmup", "min_wraps"}
# A manifest names a run by its directory or by the output directory of its driver, which carries the selector.
DRIVER_DIRS = ("demo_scorecard", "mps_pacing", "sense_core", "cusense_frontend", "presence_head")
# The counts of a scorecard that the offered schedule and the entries fix before a run.
FIXED = ("radio.releases.offered", "radio.lead_in.decodes")
FIXED_ENDS = (".scheduled", ".offered_bits", ".windows.eligible", ".target_present.eligible", ".target_absent.eligible")
OPEN = ("the page attached to a deployment: Sprint 4.5 built it, and the gate of that sprint attaches it",
        "calibrated service levels and bounds: Sprint 4.6 calibrates on this deployment",
        "the graded showing on the held-out episodes, which closes the ticket: after Sprint 4.6")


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
        self._line(("PASS" if passed else "FAIL") + f"  S4.3 {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, told):
        self._line(f"NOTE  S4.3 {case} {told}")

    def _line(self, line):
        self.lines.append(line)
        print(line, flush=True)


def load_config(path):
    try:
        config = read_json(path)
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != "advisor_demo":
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object with exactly: "
                          + ", ".join(sorted(CONFIG_FIELDS)))
    try:
        expect, loops = config["expect"], config["continuous"]["loops"]
        if set(config["control"]) != {"demo_scorecard", "mps_pacing"} or set(config["continuous"]) != {"loops"} \
                or set(expect) != EXPECT_FIELDS:
            raise ConfigError("control names the directories of the two drivers inside their runs, continuous the loops "
                              "of the second deployment, and expect: " + ", ".join(sorted(EXPECT_FIELDS)))
        numbers = [loops, expect["min_loops_after_warmup"], expect["min_wraps"]]
        if any(type(value) is not int or value < 0 for value in numbers) or loops < 2:
            raise ConfigError("a count of the configuration is no integer that is not negative, or the continuous "
                              "deployment has no loop after its warm-up")
        if not isinstance(config["known_answers"], dict) or any(not isinstance(value, str)
                                                                for value in config["known_answers"].values()):
            raise ConfigError("known_answers maps a scenario to the launch of the accepted scorecard that ran its arm")
        if not isinstance(config["profile"], str):
            raise ConfigError("profile names the experiment profile, relative to the checkout")
    except (KeyError, TypeError) as error:
        raise ConfigError(f"the configuration is incomplete or unusable: {error!r}") from None
    return config


class Setup:
    """What every case shares: the configuration, the controls, the profile and the two deployments."""

    def __init__(self, config, out, args):
        self.config, self.out, self.args, self.rehearsal = config, out, args, args.rehearsal
        self.profile_path = Path(config["profile"]) if Path(config["profile"]).is_absolute() else ROOT / config["profile"]
        self.profile = self.operation = self.scenarios = self.bounds = self.gates = None
        self.s42_out = self.s41_out = self.s36_run = self.s35_run = self.record42 = self.record41 = None
        self.loops = args.loops or config["continuous"]["loops"]
        self.bundles, self.statuses = {}, {}

    def names(self):
        return [entry["name"] for entry in self.scenarios["list"]]

    def deploy(self, name, extra):
        """One deployment by the runner, in this process. Returns its exit status."""
        where = self.out / name
        arguments = ["--output-dir", str(where), "--profile", str(self.profile_path), *extra]
        if self.s36_run is not None:
            arguments += ["--s36-run", str(self.s36_run)]
        if self.s35_run is not None:
            arguments += ["--s35-run", str(self.s35_run)]
        if self.args.adapter_build:
            arguments += ["--adapter-build", str(self.args.adapter_build)]
        if self.args.core_build:
            arguments += ["--core-build", str(self.args.core_build)]
        if self.rehearsal:
            arguments.append("--rehearsal")
        print(f"advisor_demo: python scripts/run_demo.py {shlex.join(arguments)}", flush=True)
        try:
            status = run_demo.main(arguments)
        except SystemExit as stop:
            status = stop.code
        self.statuses[name] = status
        if (where / dep.START_FILE).is_file():
            self.bundles[name] = dep.open_bundle(where, run_demo.KNOWN_MODELS, strict=False)
        return status


def run_name(path):
    """The name of a run from its directory or from the output directory of its driver inside it."""
    path = Path(str(path))
    return path.parent.name if path.name in DRIVER_DIRS else path.name


def visit_file(bundle, visit, name):
    return bundle.directory / visit["directory"] / name


def of_scenario(bundle, name):
    return [item for item in bundle.ended() if item["scenario"] == name]


# ---------------------------------------------------------------- cases
def run_control(setup, grader):
    name, config, args = "control", setup.config, setup.args
    s42_run = args.s42_run.resolve()
    out = s42_run / config["control"]["demo_scorecard"]
    out = out if (out / "grade.json").is_file() else s42_run
    setup.s42_out = out
    grade, manifest = read_json(out / "grade.json"), read_json(out / "manifest.json")
    record = setup.record42 = read_json(out / demo.RECORD_FILE) if (out / demo.RECORD_FILE).is_file() else None
    summary = (s42_run / "summary.txt").read_text(errors="replace") if (s42_run / "summary.txt").is_file() else None
    passed = grade.get("selector") == "demo_scorecard" and grade.get("judgment") == "pass" and record is not None \
        and record.get("schema") == demo.SCHEMA and record.get("graded") is False
    closed = grade.get("hardware_gate") == "closed" and grade.get("rehearsal") is False
    accepted = summary is None or ("Sprint 4.2: ACCEPTED on this DGX Spark" in summary and "\nFAIL  " not in summary)
    chain = None
    if passed:
        s41_out = Path(manifest["s41_driver_output"])
        manifest41 = read_json(s41_out / "manifest.json")
        setup.s41_out, setup.record41 = s41_out, read_json(s41_out / "mps_pacing.json")
        setup.s36_run = None if manifest41.get("s36_run") is None else Path(manifest41["s36_run"])
        setup.s35_run = None if manifest41.get("s35_run") is None else Path(manifest41["s35_run"])
        chain = {"s42_run": str(s42_run), "s41_run": manifest.get("s41_run"), "s36_run": manifest41.get("s36_run"),
                 "s35_run": manifest41.get("s35_run")}
    whole = passed and ((closed and accepted) or setup.rehearsal) and setup.s35_run is not None \
        and (setup.s36_run is not None or setup.rehearsal)
    grader.check(name, "run", whole,
                 f"the Sprint 4.2 driver graded {s42_run.name} as {grade.get('judgment')}, {grade.get('cases_passed')} of "
                 f"{grade.get('cases')} cases and {grade.get('checks_passed')} of {grade.get('checks')} checks, with its "
                 f"hardware gate {str(grade.get('hardware_gate')).split(':')[0]}"
                 + ("" if summary is None else "; its gate ended ACCEPTED on this DGX Spark" if accepted
                    else "; its gate did not end ACCEPTED on this DGX Spark")
                 + f"; it reduced the Sprint 4.1 run {run_name((chain or {}).get('s41_run'))}, which ran on the "
                 f"engine of {run_name((chain or {}).get('s36_run'))} and the artifact of "
                 f"{run_name((chain or {}).get('s35_run'))}: the deployments of this gate replay the entries of "
                 f"that scorecard, {len((record or {}).get('launches', {}))} launches under "
                 f"{(record or {}).get('levels', {}).get('status')} levels"
                 + ("; rehearsal: a rehearsed run stands in for an accepted one" if setup.rehearsal and not closed else "")
                 if whole else f"{out} holds no Sprint 4.2 run that is graded pass with a closed gate, or it names no "
                               "Sprint 4.1 run with the runs behind it")
    if not whole:
        return {}
    # ---- The profile: the list, the operation, the bounds, and what the levels allow to be read.
    try:
        setup.profile = read_json(setup.profile_path)
        setup.operation, setup.scenarios, setup.bounds, setup.gates = dep.of_profile(setup.profile)
        levels = read_json(ROOT / setup.bounds["levels_config"])["service_levels"]
        dep.check_readable(setup.scenarios, levels["status"])
        problem = None
    except (DeploymentError, OSError, ValueError, KeyError) as error:
        problem, levels = f"{type(error).__name__}: {error}", {}
    listed = (setup.scenarios or {}).get("list", [])
    same = levels == record["levels"]
    after = setup.loops - (setup.bounds or {}).get("warmup_loops", 0)
    enough = after >= config["expect"]["min_loops_after_warmup"] and setup.loops - 1 >= config["expect"]["min_wraps"]
    grader.check(name, "profile", problem is None and setup.operation == dep.DEFAULT_OPERATION and same and enough,
                 f"{setup.profile_path.name} holds an ordered list of {len(listed)} scenarios with the status "
                 f"{(setup.scenarios or {}).get('status')}, {dep.sha256_of(setup.scenarios)[:16]}: "
                 + ", ".join(f"{entry['name']} ({entry['role']})" for entry in listed)
                 + f"; two entries with equal arm, axes and episodes would be refused; the operation of a deployment "
                 f"that names none is {setup.operation}; every scenario replays "
                 f"{listed[0]['episodes']['pairs']} {listed[0]['episodes']['group']} pairs; the bounds of a deployment "
                 f"are {setup.bounds['status']}: {setup.bounds['warmup_loops']} warm-up loop(s), "
                 f"{setup.bounds['graded_loops']} graded loops, transitions of {setup.bounds['transition_max_ms']} ms and "
                 f"visits of {setup.bounds['visit_max_s']} s at most; the service levels are those of the accepted "
                 f"scorecard, {levels.get('status')}, so no held-out episode is read; the continuous deployment of this "
                 f"gate runs {setup.loops} loops, {after} after the warm-up" if problem is None and same and enough else
                 problem or ("the service levels of the profile are not those the accepted scorecard was reduced with"
                             if not same else
                             f"{setup.loops} loops give {after} loop(s) after the warm-up and {setup.loops - 1} wrap(s): "
                             f"the gate needs {config['expect']['min_loops_after_warmup']} and "
                             f"{config['expect']['min_wraps']}"))
    return {"chain": chain, "scenarios_sha256": None if setup.scenarios is None else dep.sha256_of(setup.scenarios),
            "levels_sha256": None if not levels else demo.levels_sha256(levels), "loops": setup.loops}


def tools_check(setup, grader, name, bundle):
    """Every tool of a deployment has the bytes of the accepted Sprint 4.1 run: this sprint changes no native source."""
    mine = bundle.start["prepared"]["tools"]
    theirs = (setup.record41.get("frozen") or {}).get("tools") or {}
    changed = sorted(tool for tool in mine if tool in theirs and mine[tool] != theirs[tool])
    if setup.rehearsal:
        grader.note(name, "rehearsal: the tools are doubles and a host twin, and their bytes are not compared with a run "
                          "of a GB10")
        return
    grader.check(name, "tools", bool(mine) and not changed and set(mine) <= set(theirs),
                 "the deployment launches " + ", ".join(f"{tool} {mine[tool][:12]}" for tool in sorted(mine))
                 + f": the bytes that the accepted Sprint 4.1 run {setup.s41_out.parent.name} froze. No native source "
                 "changed since" if mine and not changed else
                 f"{', '.join(changed) or 'a tool'} differs from the accepted Sprint 4.1 run: this sprint changes no "
                 "native source. Rebuild: make adapter-build-o3, make core-build")


def run_test(setup, grader):
    name, measured = "test", {}
    status = setup.deploy("test", ["--operation", "test"])
    bundle = setup.bundles.get(name)
    if bundle is None or bundle.manifest is None:
        grader.check(name, "pass", False, f"the runner ended with status {status} and left no deployment: see the lines "
                                          f"of its preparation above ({setup.out / 'test' / run_demo.PREPARE_FILE})")
        return measured
    manifest, visits, names = bundle.manifest, bundle.ended(), setup.names()
    order = [item["scenario"] for item in bundle.visits]
    once = order == names and manifest["ended"] == "test" and manifest["operation"] == "test" \
        and manifest["loops"]["complete"] == 1 and manifest["loops"]["warmup"] == 0 and not bundle.problems
    grader.check(name, "pass", once,
                 f"python scripts/run_demo.py --operation test launched {len(order)} visits, every scenario of the list "
                 f"exactly once and in list order: {', '.join(order)}; it ended because {manifest['ended_because']}, "
                 f"with one loop that is no warm-up and no graded loop, each visit in a directory of its own under "
                 f"{dep.LOOPS_DIR}/0000" if once else
                 f"the pass launched {', '.join(order) or 'nothing'} and ended as {manifest['ended']}"
                 + "".join(f"; {problem}" for problem in bundle.problems[:2]))
    failed = [item for item in visits if item["verdict"] != "functions"]
    not_built = sorted({check for item in visits for check in item["not_built"]})
    built = [check for check in dep.CHECKS if check not in dep.BUILT_LATER]
    wanted = ["passed" if check in built else "not_built" for check in dep.CHECKS]
    exact = all([check["state"] for check in item["checks"]] == wanted for item in visits)
    grader.check(name, "verdicts", not failed and status == 0 and manifest["exit_status"] == 0 and exact
                 and len(visits) == len(names),
                 f"every scenario functions: {len(visits)} of {len(names)} passed the checks {', '.join(built)}, in that "
                 "order, and the runner ended with status 0. "
                 + ("No check is reported as not built: since Sprint 4.4 the check kpi compares the counts that the KPI "
                    "stream holds of a visit with its scorecard, and decides like the others" if not not_built else
                    f"The check {', '.join(not_built)} is not built "
                    f"({', '.join(dep.BUILT_LATER[check] for check in not_built)}): it is reported as not_built for "
                    "every scenario and never as passed, and it is required when the ticket closes")
                 if not failed and exact else
                 f"{len(failed)} scenario(s) do not function, first {failed[0]['scenario']} at {failed[0]['first_failed']}: "
                 f"{str(failed[0]['detail'])[:500]}" if failed else
                 f"the runner ended with status {status}, or a scenario reports another set of checks than "
                 f"{', '.join(dep.CHECKS)}")
    # ---- True native decode: every released block of every scenario with a receiver, by the evaluator's bytes.
    wrong, released, decoded, checked = [], 0, 0, 0
    for item in visits:
        counts = item["counts"] or {}
        if "radio.releases.released" not in counts:
            continue
        mine = (counts["radio.releases.released"], counts["radio.tb.cuda.decoded"], counts["radio.tb.cuda.resident"])
        released, decoded, checked = released + mine[0], decoded + mine[1], checked + counts["radio.tb.cuda.bytes_matched"]
        if mine[0] != mine[1] or counts["radio.tb.cuda.payload_mismatch"] or (mine[2] != mine[1] and not setup.rehearsal):
            wrong.append(f"{item['scenario']}: {mine[1]} of {mine[0]} released blocks decoded, {mine[2]} on the resident "
                         f"path, {counts['radio.tb.cuda.payload_mismatch']} with other bytes")
    grader.check(name, "decodes", released > 0 and not wrong,
                 f"{decoded} of {released} released blocks of the scenarios with a receiver decoded to their original "
                 f"bytes on the resident CUDA path, by the evaluator's own comparison of {checked} bytes, and none "
                 "passed its CRC with other bytes; a release that was skipped stays in the denominator of its jobs"
                 if released and not wrong else "; ".join(wrong[:3]) or "no scenario released a block")
    # ---- The labels of the entries: MPS on a proof, time slicing as itself, the runtime of each sensor.
    facts = {item["scenario"]: item["facts"] or {} for item in visits}
    by_name = {entry["name"]: entry for entry in setup.scenarios["list"]}
    lines, wrong = [], []
    for scenario, found in facts.items():
        if "sharing" not in found:
            continue  # a visit that was not launched carries no label: its verdict says why
        entry = by_name[scenario]
        label, wanted = found.get("sharing"), dep.expected_label(entry)
        roles = sorted(found.get("proof") or {})
        runtime = (found.get("runtime") or {}).get("entry")
        if label != wanted or (wanted == "mps" and not (found.get("verified") or setup.rehearsal)):
            wrong.append(f"{scenario} carries the label {label} without a proof, and its entry names {wanted}")
        if runtime is not None and runtime != entry["axes"]["runtime"]["cusense_like"]:
            wrong.append(f"the sensor of {scenario} ran the runtime {runtime}")
        lines.append(f"{scenario} {label}" + (f" ({' and '.join(roles)})" if roles else "")
                     + ("" if runtime is None else f", {runtime} on {found['runtime'].get('engine') or 'torch'}"))
    grader.check(name, "labels", bool(lines) and not wrong,
                 "every scenario carries the label its entry names, MPS only on one reading of the client list that "
                 "names every CUDA process of the visit: " + "; ".join(lines) if lines and not wrong else
                 "; ".join(wrong[:3]) or "no scenario was launched")
    # ---- What the schedule fixes has a known answer: the accepted scorecard of the same arm.
    measured["known"] = known_answers(setup, grader, name, bundle)
    tools_check(setup, grader, name, bundle)
    return dict(measured, status=status, order=order, verdicts={item["scenario"]: item["verdict"] for item in visits})


def known_answers(setup, grader, name, bundle):
    theirs, record = setup.record42["launches"], setup.record41
    prepared = bundle.start["prepared"]
    schedule, accepted = prepared.get("schedule") or {}, record.get("schedule") or {}
    if schedule.get("offered_sha256") != accepted.get("offered_sha256") \
            or schedule.get("opportunities") != accepted.get("opportunities"):
        grader.note(name, f"the deployment offers another schedule than the accepted Sprint 4.1 run "
                          f"({schedule.get('opportunities')} releases, {str(schedule.get('offered_sha256'))[:16]}, "
                          f"against {accepted.get('opportunities')}, {str(accepted.get('offered_sha256'))[:16]}): the "
                          "accepted scorecard holds no known answer for it")
        return None
    compared, wrong, names = [], [], 0
    for item in bundle.ended():
        label = setup.config["known_answers"].get(item["scenario"])
        if label is None or label not in theirs or item["counts"] is None:
            continue
        mine, other = item["counts"], theirs[label]["counts"]
        fixed = sorted(key for key in set(mine) | set(other) if key in FIXED or key.endswith(FIXED_ENDS))
        differing = [f"{key}: {mine.get(key)} against {other.get(key)}" for key in fixed if mine.get(key) != other.get(key)]
        if set(mine) != set(other):
            differing.append(f"{len(set(mine) ^ set(other))} count(s) are named by one scorecard only, first "
                             f"{sorted(set(mine) ^ set(other))[0]}")
        compared.append(item["scenario"])
        names += len(fixed)
        wrong += [f"{item['scenario']} against {label}: {problem}" for problem in differing[:2]]
    first = next((item for item in bundle.ended() if (item["counts"] or {}).get("radio.releases.offered")), None)
    grader.check(name, "known answers", bool(compared) and not wrong,
                 f"the deployment offers the schedule of the accepted Sprint 4.1 run, {schedule['opportunities']} releases, "
                 f"{schedule['offered_sha256'][:16]}. For {len(compared)} scenarios the scorecard of the visit names the "
                 f"counts that the accepted scorecard names for the launch of the same arm, and the {names} counts that "
                 "the schedule and the entries fix are equal: the offered releases, the scheduled blocks and bits, the "
                 "decodes of the lead-in, and the declared windows with and without a target, "
                 f"{first['counts']['radio.releases.offered']} releases per visit"
                 if compared and not wrong else "; ".join(wrong[:3]) or "no scenario has a launch of the accepted scorecard")
    return {"compared": compared, "names": names, "differences": wrong}


def run_continuous(setup, grader):
    name, expect = "continuous", setup.config["expect"]
    status = setup.deploy(name, ["--loops", str(setup.loops)])
    bundle = setup.bundles.get(name)
    if bundle is None or bundle.manifest is None:
        grader.check(name, "loops", False, f"the runner ended with status {status} and left no deployment: see the lines "
                                           f"of its preparation above ({setup.out / name / run_demo.PREPARE_FILE})")
        return {}
    manifest, names, visits = bundle.manifest, setup.names(), bundle.ended()
    loops, moved = manifest["loops"], manifest["transitions"]
    order = [(item["loop"], item["scenario"]) for item in bundle.visits]
    wanted = [(loop, scenario) for loop in range(setup.loops) for scenario in names]
    warm = [item["loop"] for item in bundle.visits if item["warmup"]]
    after = loops["complete"] - loops["warmup"]
    whole = order == wanted and manifest["operation"] == "continuous" and manifest["ended"] == "loops" \
        and after >= expect["min_loops_after_warmup"] and loops["wraps"] >= expect["min_wraps"] \
        and set(warm) == set(range(loops["warmup"])) and not bundle.problems
    grader.check(name, "loops", whole,
                 f"python scripts/run_demo.py --loops {setup.loops}, which names no operation and so runs continuous, "
                 f"launched {len(order)} visits: every scenario in list order in each of {loops['complete']} loops, and "
                 f"after the last scenario the first again, {loops['wraps']} wrap(s). Loop "
                 f"{', '.join(str(loop) for loop in sorted(set(warm))) or 'none'} warms the host and is labeled so; "
                 f"{after} loop(s) follow it, the graded loops {', '.join(str(loop) for loop in loops['graded'])}. No two "
                 f"visits share a directory: {dep.LOOPS_DIR}/<loop>/<scenario>" if whole else
                 f"the deployment launched {len(order)} visits in {loops['complete']} complete loop(s) with "
                 f"{loops['wraps']} wrap(s) and ended as {manifest['ended']}: {setup.loops} loops of {len(names)} "
                 "scenarios in list order were asked for" + "".join(f"; {problem}" for problem in bundle.problems[:2]))
    failed = [item for item in visits if item["verdict"] != "functions"]
    stopped = [item for item in bundle.visits if item["state"] != "ended"]
    grader.check(name, "visits", not failed and not stopped and status == 0 and len(visits) == len(wanted),
                 f"{len(visits)} of {len(wanted)} visits were reduced by the scorecard, counted again by the second "
                 "reduction and reconcile every declared opportunity once; none was interrupted, none failed, and the "
                 "runner ended with status 0" if not failed and not stopped and status == 0 else
                 f"{len(failed)} visit(s) do not function and {len(stopped)} were interrupted"
                 + ("" if not failed else f", first {failed[0]['visit']} at {failed[0]['first_failed']}: "
                    f"{str(failed[0]['detail'])[:500]}"))
    # ---- Transitions: from the last release of a visit to the first release of the next, wraps apart.
    measured = moved["count"] == len(visits) - 1 and all(item["ms"] >= 0 for item in moved["list"])
    kept = measured and (moved["beyond_the_bound"] == 0 or moved["status"] == "proposed")
    wraps = [item["ms"] for item in moved["list"] if item["wrap"]]
    shares = sorted((item["phases"] or {}).get("reduce_s") or 0.0 for item in visits)
    grader.check(name, "transitions", kept,
                 f"{moved['count']} transitions between {len(visits)} visits were measured on the host clock, "
                 f"{sum(item['basis'] == 'release' for item in moved['list'])} of them from release to release: "
                 f"{min(item['ms'] for item in moved['list']) / 1000.0:.1f} s at least and "
                 f"{moved['largest_ms'] / 1000.0:.1f} s at most, {max(wraps) / 1000.0:.1f} s at most across the "
                 f"{len(wraps)} wraps, against a bound of {moved['bound_ms'] / 1000.0:.0f} s ({moved['status']}): "
                 f"{moved['beyond_the_bound']} beyond it"
                 + (", which a proposed bound records and does not fail" if moved["beyond_the_bound"] else "")
                 + f". The reduction of a visit runs between two visits and is a part of its transition: "
                 f"{shares[len(shares) // 2]:.1f} s in the median and {shares[-1]:.1f} s at most. "
                 f"{manifest['durations']['beyond_the_bound']} visit(s) took longer than the "
                 f"{manifest['durations']['bound_s']:g} s declared ({manifest['durations']['status']}), "
                 f"{manifest['durations']['largest_s']:.1f} s at most. Sprint 4.6 calibrates both bounds"
                 if kept and wraps else
                 f"{moved['count']} transitions were measured for {len(visits)} visits, a transition is negative, or "
                 f"{moved['beyond_the_bound']} lie beyond a calibrated bound")
    # ---- The graded loops: the declared span, and every raw record kept.
    span, least = loops["graded_span_s"], loops["graded_span_min_s"]
    graded = [item for item in visits if item["graded_loop"]]
    pruned = [item["visit"] for item in graded if item.get("retention") or visit_file(bundle, item, dep.REMOVED_FILE).is_file()]
    raw = [item["visit"] for item in graded if (item["counts"] or {}).get("radio.tb.cuda.decoded")
           and not any((bundle.directory / item["directory"] / "native" / "radio").glob("*.bin"))]
    grader.check(name, "graded loops", span is not None and span >= least and not pruned and not raw and graded,
                 f"the {len(loops['graded'])} graded loops hold {len(graded)} visits and span {span:.1f} s from the first "
                 f"release of the first to the last release of the last, {least:g} s at least: a repetition is one loop, "
                 f"and the span that a launch of seconds cannot give is asked of the deployment. They keep every raw "
                 f"record; the declared retention removed the decoded blocks and the record archives of "
                 f"{len(manifest['retention']['removals'])} visit(s) of older loops" if span is not None and span >= least
                 and not pruned and not raw and graded else
                 f"the graded loops span {span} s of {least:g} s, or a visit of a graded loop lost a raw record: "
                 f"{', '.join((pruned + raw)[:3])}")
    tools_check(setup, grader, name, bundle)
    grader.note(name, "not attached by this gate: the page of a deployment is built since Sprint 4.5, and the gate of "
                      "that sprint attaches it from a second machine; it is required when this ticket closes. "
                      "Whether the feed showed measurements at every tick after the first visit is graded by "
                      "the gate of Sprint 4.4, on the KPI stream of a deployment, and not by this one")
    return {"status": status, "loops": loops["complete"], "wraps": loops["wraps"], "visits": len(visits),
            "transitions": {key: moved[key] for key in ("count", "wraps", "largest_ms", "largest_wrap_ms", "bound_ms",
                                                         "status", "beyond_the_bound")},
            "graded_span_s": span}


def normal_spec(bundle, visit):
    """The launch specification of one visit with its own directory and loop taken out: what two visits share."""
    where = bundle.directory / visit["directory"]
    text = (where / "spec.json").read_text(encoding="ascii")
    text = text.replace(str(where.parent), "<loop>").replace(str(bundle.directory), "<deployment>")
    spec = json.loads(text)
    spec["label"] = visit["scenario"]
    return spec


def run_one_path(setup, grader):
    name = "one_path"
    once, loop = setup.bundles["test"], setup.bundles["continuous"]
    first, second = once.start, loop.start
    keys = ("levels_sha256", "tools", "model", "code", "live_decisions", "runtime")
    same = first["scenarios_sha256"] == second["scenarios_sha256"] and first["checks"] == second["checks"] \
        and all(first["prepared"][key] == second["prepared"][key] for key in keys) \
        and first["prepared"]["schedule"]["offered_sha256"] == second["prepared"]["schedule"]["offered_sha256"]
    code = first["prepared"]["code"]
    grader.check(name, "frozen", same,
                 f"both deployments froze the list {first['scenarios_sha256'][:16]}, the service levels "
                 f"{first['prepared']['levels_sha256'][:16]}, the offered schedule "
                 f"{first['prepared']['schedule']['offered_sha256'][:16]}, the artifact "
                 f"{first['prepared']['model']['artifact_sha256'][:16]}, the same tools and the same code: the runner "
                 f"{code['runner'][:12]}, the loop {code['deployment'][:12]}, the launcher {code['launcher'][:12]}, the "
                 f"gate that builds a launch {code['launch_gate'][:12]} and the gate that reduces one "
                 f"{code['reduction_gate'][:12]}. An operation is a row of rules of one loop: "
                 f"{json.dumps({key: first['operation_rule'][key] for key in ('loops', 'warmup', 'failure_limit')})} "
                 f"against {json.dumps({key: second['operation_rule'][key] for key in ('loops', 'warmup', 'failure_limit')})}"
                 if same else "the two deployments froze another list, other levels, tools, code or another schedule")
    compared, wrong = 0, []
    for entry in setup.scenarios["list"]:
        mine = of_scenario(once, entry["name"])
        if not mine or not visit_file(once, mine[0], "spec.json").is_file():
            wrong.append(f"{entry['name']}: the pass holds no launch specification")
            continue
        wanted = normal_spec(once, mine[0])
        for visit in of_scenario(loop, entry["name"]):
            compared += 1
            if not visit_file(loop, visit, "spec.json").is_file() or normal_spec(loop, visit) != wanted:
                wrong.append(f"{visit['visit']}: its launch specification is not the one of the pass")
    grader.check(name, "specifications", compared > 0 and not wrong,
                 f"the launch specification of each of {len(setup.scenarios['list'])} scenarios in the pass is the "
                 f"specification of each of its {compared} visits of the continuous deployment, process by process and "
                 "argument by argument, once the directory of the visit is taken out: what the pass showed to function "
                 "is what the loop runs" if compared and not wrong else "; ".join(wrong[:3]))
    # ---- What the schedule fixes is counted alike in the pass and in every loop.
    differing, names = [], 0
    for entry in setup.scenarios["list"]:
        mine = of_scenario(once, entry["name"])
        if not mine or mine[0]["counts"] is None:
            continue
        fixed = sorted(key for key in mine[0]["counts"] if key in FIXED or key.endswith(FIXED_ENDS))
        names += len(fixed)
        for visit in of_scenario(loop, entry["name"]):
            other = visit["counts"] or {}
            if set(other) != set(mine[0]["counts"]) or any(other.get(key) != mine[0]["counts"][key] for key in fixed):
                differing.append(visit["visit"])
    grader.check(name, "counts", names > 0 and not differing,
                 f"every visit of the continuous deployment names the counts that the pass names for its scenario, and "
                 f"the {names} counts that the schedule fixes are equal in every loop: a realization is replayed once "
                 "per visit, so the keys of the scorecard stay unique inside a visit" if names and not differing else
                 f"{len(differing)} visit(s) count otherwise than the pass, first {differing[0]}" if differing else
                 "the pass reduced no scenario")
    return {"specifications_compared": compared, "fixed_counts": names}


def run_replay(setup, grader):
    name, measured = "replay", {}
    for key, bundle in setup.bundles.items():
        counted = show_demo.verify_counts(bundle)
        reduced = dep.replay_problems(bundle, replay_reducer(bundle))
        expected = len([item for item in bundle.ended() if item["scorecard_sha256"] is not None])
        whole = not counted["problems"] and not reduced["problems"] and len(reduced["replayed"]) == expected \
            and len(counted["replayed"]) == expected
        grader.check(name, key, whole,
                     f"the deployment in the operation {bundle.start['operation']} was replayed without hardware: "
                     f"{len(counted['replayed'])} visits were counted again from their raw files by "
                     "evaluation/recount.py, with every integer count that of the archived scorecard, and "
                     f"{len(reduced['replayed'])} were reduced again by the call that reduced them when they ended, "
                     "each to a scorecard with the hash its visit archived; no process of a visit was started"
                     if whole else "; ".join((counted["problems"] + reduced["problems"])[:3]) or
                     f"{len(reduced['replayed'])} of {expected} visits were replayed")
        measured[key] = {"counted": len(counted["replayed"]), "reduced": len(reduced["replayed"]),
                         "pruned": reduced["pruned"], "problems": counted["problems"] + reduced["problems"]}
    return measured


def replay_reducer(bundle):
    reducer = run_demo.Reducer.of(bundle.directory)

    def reduce(found, item):
        asked = dep.launch_arguments(found.entry(item["scenario"]))
        return reducer.card_of(found.directory / item["directory"], item["visit"], asked)

    return reduce


def run_gates(setup, grader):
    name, bundle = "gates", setup.bundles["continuous"]
    status = bundle.start["levels_status"]
    graded = [item for item in bundle.ended() if item["role"] == "graded" and item["graded_loop"]]
    by_loop = {gate["visit"]: gate for record in bundle.loops for gate in record["gates"]}
    truth = (bundle.start["prepared"].get("evaluation") or {}).get("groups") or {}
    lines, wrong = [], []
    for item in graded:
        gates, final = item["gates"], by_loop.get(item["visit"])
        if gates is None or final is None or len(gates["gates"]) != len(dep.GATE_NAMES):
            wrong.append(f"{item['visit']}: its three gates were not read")
            continue
        if final["verdict"] == "refused":
            wrong.append(f"{item['visit']}: {final['reason']}")
        elif status != "calibrated" and (gates["verdict"] != "not_graded" or gates["graded"]):
            wrong.append(f"{item['visit']}: a gate was graded under {status} levels")
        elif status == "calibrated" and gates["verdict"] != "pass":
            wrong.append(f"{item['visit']}: the gates are {gates['verdict']}")
        lines.append(f"{item['visit']} " + ", ".join(f"{gate['numerator']} of {gate['denominator']}"
                                                     for gate in gates["gates"]))
    held = truth.get("held_out", 0)
    whole = bool(graded) and not wrong and (held == 0 or status == "calibrated")
    grader.check(name, "count gates", whole,
                 f"the three gates read the scorecard of the concurrent visit of each of {len(graded)} graded loops, "
                 f"never of a pool, beside its controls {', '.join(by_loop[graded[0]['visit']]['controls'])} in the same "
                 f"loop. The service levels are {status}: "
                 + ("no gate is graded, and the counts are recorded" if status != "calibrated" else "every gate passed")
                 + ", timely presence, false alerts and jobs within the allowance: " + "; ".join(lines)
                 + f". The entries are {', '.join(f'{count} {group}' for group, count in sorted(truth.items()))} "
                 "realizations: no held-out episode was read" if whole else
                 "; ".join(wrong[:3]) or f"no graded loop holds a concurrent visit, or {held} held-out realization(s) "
                                         f"were read under {status} levels")
    return {"levels_status": status, "graded_visits": len(graded), "gates": {item["visit"]: item["gates"] for item in graded}}


def run_faults(setup, grader):
    name, measured = "faults", {}
    for entry in [entry for entry in setup.scenarios["list"] if entry["axes"]["fault"] != "none"]:
        visits = [item for bundle in setup.bundles.values() for item in of_scenario(bundle, entry["name"])]
        wrong, lost, kept = [], [], []
        for item in visits:
            counts, facts = item["counts"] or {}, item["facts"] or {}
            note = facts.get("fault") or {}
            released, decoded = counts.get("radio.releases.released"), counts.get("radio.tb.cuda.decoded")
            missing, eligible = (counts.get(f"sensing.cusense_like.windows.{key}") for key in ("missing", "eligible"))
            if item["verdict"] != "functions" or not note.get("producer_alive_after") or released != decoded \
                    or missing != eligible or note.get("kind") != entry["axes"]["fault"]:
                wrong.append(item["visit"])
            lost.append(counts.get("observations.o3.dropped", 0))
            kept.append(facts.get("live_lines"))
        live = [count for count in kept if count is not None]
        grader.check(name, entry["name"], bool(visits) and not wrong,
                     f"in each of {len(visits)} visits the sensor was ended while the receiver ran, at the time after "
                     "the start of the offered schedule that the launch configuration names: the receiver was never "
                     "signalled and decoded every released block to its "
                     f"original bytes; {min(lost)} to {max(lost)} estimates found no credit and were dropped and counted; "
                     "the sensor that was ended wrote no decision file, so every declared window of its branch is "
                     "missing in the scorecard"
                     + (f", and its live file keeps the {min(live)} to {max(live)} decisions it had published"
                        if live else "")
                     + ". A diagnostic: no gate reads it" if visits and not wrong else
                     f"{len(wrong)} visit(s) of the diagnostic did not run as planned, first {wrong[0]}" if wrong else
                     "the diagnostic was not visited")
        measured[entry["name"]] = {"visits": len(visits), "dropped": lost, "live_lines": kept}
    return measured


def pooled(setup, bundle):
    """The scorecard of every scenario over the graded loops of a deployment, pooled from the rows of its visits."""
    made = {}
    for entry in setup.scenarios["list"]:
        rows = [read_json(visit_file(bundle, item, dep.ROWS_FILE)) for item in of_scenario(bundle, entry["name"])
                if item["graded_loop"] and visit_file(bundle, item, dep.ROWS_FILE).is_file()]
        if rows:
            made[entry["name"]] = demo.scorecard(rows, bundle.start["prepared"]["cold_start_without_lead_in"])
    return made


def summary_of(bundle, status):
    manifest = bundle.manifest
    return {"directory": bundle.directory.name, "run_id": bundle.start["run_id"], "operation": bundle.start["operation"],
            "exit_status": status, "ended": manifest["ended"], "loops": {key: manifest["loops"][key] for key in (
                "complete", "warmup", "graded", "graded_span_s", "wraps")},
            "visits": manifest["visits"]["list"], "scenarios": manifest["scenarios"],
            "transitions": manifest["transitions"], "durations": manifest["durations"],
            "retention": manifest["retention"], "not_built": manifest["not_built"], "bench": manifest["bench"],
            "prepared": {key: bundle.start["prepared"][key] for key in (
                "model", "engine", "runtime", "tools", "plans", "schedule", "episodes", "levels", "levels_sha256",
                "live_decisions", "controls", "code")}}


def run_records(setup, grader, measured):
    name = "records"
    loop = setup.bundles["continuous"]
    arms = pooled(setup, loop)
    record = {
        "schema": RECORD_SCHEMA, "graded": False, "run_id": setup.out.name, "rehearsal": setup.rehearsal,
        "meaning": "two deployments of the demonstration by one runner on one ordered list of scenarios: a pass in the "
                   "operation test and the loops of the operation continuous. Counts carry their denominators. The "
                   "service levels and the bounds of a deployment carry their status and grade nothing while they are "
                   "proposed. Latencies are valid for the host state of the visit they were measured in",
        "control": measured.get("control"), "profile": {"path": str(setup.profile_path), "sha256": digest(setup.profile_path)},
        "operations": {key: dep.OPERATION_RULES[key] for key in dep.OPERATIONS}, "default_operation": dep.DEFAULT_OPERATION,
        "scenarios": setup.scenarios, "scenarios_sha256": dep.sha256_of(setup.scenarios), "bounds": setup.bounds,
        "gates": setup.gates, "levels_status": loop.start["levels_status"],
        "deployments": {key: summary_of(bundle, setup.statuses.get(key)) for key, bundle in setup.bundles.items()},
        "graded_loops": {"pooled_by_scenario": arms,
                         "gates_by_visit": (measured.get("gates") or {}).get("gates"),
                         "rule": "a gate reads the scorecard of one concurrent visit, never this pool"},
        "known_answers": (measured.get("test") or {}).get("known"), "one_path": measured.get("one_path"),
        "replay": measured.get("replay"), "faults": measured.get("faults"),
        "open": list(OPEN), "closes_ticket": False,
        "load": {"scripted": True, "core_network": "none: no UE, no 5GC and no PRACH procedure is attached"}}
    write_json(setup.out / RECORD_FILE, record)
    lacking = [entry["name"] for entry in setup.scenarios["list"] if entry["name"] not in arms]
    grader.check(name, "record", not lacking and record["graded"] is False,
                 f"{RECORD_FILE} holds both deployments with their visits, their verdicts, their transitions with the "
                 f"wraps apart and their retention, and the pooled scorecard of each of {len(arms)} scenarios over the "
                 f"graded loops with the service levels ({record['levels_status']}); nothing of it is graded, and it "
                 "says that the ticket is not closed: " + "; ".join(OPEN) if not lacking else
                 f"{RECORD_FILE} lacks the pooled scorecard of {', '.join(lacking)}")
    return {"scenarios": sorted(arms), "open": list(OPEN)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for the run")
    parser.add_argument("--s42-run", required=True, type=Path, help="run directory of the accepted Sprint 4.2 gate")
    parser.add_argument("--loops", type=int, help="loops of the continuous deployment (default: the configuration)")
    parser.add_argument("--adapter-build", type=Path, help="adapter build against the patched receiver")
    parser.add_argument("--core-build", type=Path, help="build of the sensing core")
    parser.add_argument("--rehearsal", action="store_true",
                        help="development host: doubles of the launcher and the host twin of the core; the hardware "
                             "gate stays open")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.exit(2, f"advisor_demo: {args.output_dir} already exists. Evidence is never overwritten.\n")
    try:
        config = load_config(args.config)
        nested = args.s42_run / config["control"]["demo_scorecard"]
        if not (args.s42_run / "grade.json").is_file() and not (nested / "grade.json").is_file():
            raise ConfigError(f"{args.s42_run} holds no grade of the Sprint 4.2 driver: name the run directory of "
                              "'make accept-s4.2'")
        if args.loops is not None and args.loops < 2:
            raise ConfigError("--loops names the warm-up loop and one loop after it at least")
        run_demo.readers()
    except (ConfigError, DeploymentError) as error:
        parser.exit(2, f"advisor_demo: {error}\n")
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

    measured["control"] = guarded("control", lambda: run_control(setup, grader), {})
    if not passed("control"):
        blocked(CASES[1:], "the Sprint 4.2 run, the runs behind it or the profile do not hold what this case builds on")
    else:
        measured["test"] = guarded("test", lambda: run_test(setup, grader), {})
        if not passed("test"):
            # The pass comes first: a list of which one scenario does not function is not looped.
            blocked(CASES[2:], "the pass in the operation test did not show every scenario to function: the continuous "
                               "deployment is not started")
        else:
            measured["continuous"] = guarded("continuous", lambda: run_continuous(setup, grader), {})
            if "continuous" not in setup.bundles or setup.bundles["continuous"].manifest is None:
                blocked(CASES[3:], "the continuous deployment left no manifest: nothing is compared")
            else:
                measured["one_path"] = guarded("one_path", lambda: run_one_path(setup, grader), {})
                measured["replay"] = guarded("replay", lambda: run_replay(setup, grader), {})
                measured["gates"] = guarded("gates", lambda: run_gates(setup, grader), {})
                measured["faults"] = guarded("faults", lambda: run_faults(setup, grader), {})
                measured["records"] = guarded("records", lambda: run_records(setup, grader, measured), {})

    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in CASES if passed(case)]
    whole = not failed and len(passed_cases) == len(CASES)
    gate = "closed" if whole and not args.rehearsal else \
        "open: a rehearsal runs no receiver, no kernel on a device and no MPS daemon" if args.rehearsal else "open"
    levels = None if setup.bounds is None else read_json(ROOT / setup.bounds["levels_config"])["service_levels"]["status"]
    grade = {"schema": GRADE_SCHEMA, "selector": "advisor_demo", "run_id": out.name, "cases": len(CASES),
             "cases_passed": len(passed_cases), "cases_failed": len(CASES) - len(passed_cases),
             "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
             "judgment": "pass" if whole else "fail", "hardware_gate": gate, "rehearsal": args.rehearsal,
             "reason": "every check of every case passed" if not failed else
                       f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
             "s42_run": args.s42_run.resolve().name, "operations": list(setup.statuses),
             "exit_statuses": setup.statuses, "loops": setup.loops, "levels_status": levels,
             "scenarios_sha256": None if setup.scenarios is None else dep.sha256_of(setup.scenarios),
             "graded_latency": "none: the service levels and the bounds of a deployment are proposed until Sprint 4.6 "
                               "calibrates them",
             "not_built": dict(dep.BUILT_LATER), "closes_ticket": False, "open": list(OPEN),
             "results": grader.results}
    write_json(out / "grade.json", grade)
    write_json(out / "comparison.json", measured)
    (out / "grade.txt").write_text("\n".join(grader.lines) + "\n", encoding="ascii")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/advisor_demo/v1", "run_id": out.name, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": shlex.join([sys.executable, *sys.argv]), "config": config, "config_sha256": digest(args.config),
        "s42_run": str(args.s42_run.resolve()), "s42_driver_output": None if setup.s42_out is None else str(setup.s42_out),
        "s41_driver_output": None if setup.s41_out is None else str(setup.s41_out),
        "s36_run": None if setup.s36_run is None else str(setup.s36_run),
        "s35_run": None if setup.s35_run is None else str(setup.s35_run), "rehearsal": args.rehearsal,
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "driver_sha256": digest(__file__), "runner_sha256": digest(ROOT / "scripts/run_demo.py"),
        "deployment_sha256": digest(ROOT / "src/ocudu_cuda_isac/evaluation/deployment.py"),
        "profile_sha256": digest(setup.profile_path) if setup.profile_path.is_file() else None,
        "deployments": {key: str(bundle.directory.relative_to(out)) for key, bundle in setup.bundles.items()},
        "axes": {"split": "staged_harness", "receiver_stage": "o3_native_estimate, with o2_pilot_ls beside it",
                 "ue_realization": "replayed channel, no UE", "host_stack": "DeepSig-OCUDU", "placement": "one_spark",
                 "gpu_sharing": "mps_default, with time_slicing as a labeled control", "runtime": "native",
                 "memory_path": "pinned_host_ring", "model": "cusense_cnn", "operation": "test, then continuous"},
        "files": [name for name in (RECORD_FILE, "grade.json", "grade.txt", "comparison.json") if (out / name).is_file()]})
    print(f"advisor_demo: {grade['cases_passed']} of {grade['cases']} cases, {grade['checks_passed']} of "
          f"{grade['checks']} checks, judgment {grade['judgment']}, hardware gate {gate.split(':')[0]} "
          f"({out / 'grade.json'})")
    return 0 if whole else 1


if __name__ == "__main__":
    sys.exit(main())
