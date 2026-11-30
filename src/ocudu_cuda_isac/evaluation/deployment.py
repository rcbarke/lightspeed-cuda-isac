"""Deployment of the demonstration: scenarios, two operations, visits and their verdicts (Sprint 4.3, selector advisor_demo).

The demonstration is deployed on one ordered list of scenarios, by one runner, in one of two
operations:

  continuous   the default, and what is shown: every scenario in list order, and after the last
               one the first again, until a signal, a number of loops or a duration ends it
  test         every scenario exactly once, in list order: does each configuration function?

Both operations are one loop of this module. An operation is a row of OPERATION_RULES, and
nothing else of the code asks which one runs: the visit of a scenario is launched, reduced,
counted again and judged by the same calls in both. What "test" shows to function is therefore
what "continuous" runs.

  Scenario     one replayable cell: an arm of Sprint 4.1 with the registry entries that label it
               (GPU sharing, the release of the sensor, a fault or none, the runtime and the
               input stage of each branch), the episode entries it replays, the streams it
               produces and those it does not, and its role: graded, control or diagnostic. Two
               entries with equal arm, axes and episodes are one scenario, and such a list is
               refused.
  Visit        one scenario in one loop: one launch in a directory of its own,
               loops/<loop>/<scenario>, reduced by the scorecard of Sprint 4.2 and counted again
               by its second reduction. A deployment directory that exists is refused, so a wrap
               overwrites nothing.
  Verdict      a scenario functions when it launched with the processes and the labels its entry
               names, produced each stream it declares and none it turns off, reconciles every
               declared opportunity once, is counted alike by the second reduction, and its KPI
               stream holds the counts of its scorecard (Sprint 4.4). A check that a later sprint
               builds is reported as not_built and never as passed: none is left.
  Levels       a bound of a deployment carries the status of its object. A proposed bound is
               measured against and reported, and grades nothing: Sprint 4.6 calibrates it.
  Gates        the three count gates of the showing read one visit of the graded scenario, never
               a pool, and only under calibrated service levels. Under proposed levels they are
               not graded, and no held-out realization is read.
  Retention    the graded loops keep every raw record. Of an older loop the decoded blocks and
               the record archives may be removed once its rows, its scorecard and the hashes of
               what is removed are written. A removal is recorded and is no overwrite.

This module launches nothing and reduces nothing. Everything a deployment asks of the machine
goes through one object, the bench, with prepare(), visit() and close(): scripts/run_demo.py
holds the one that starts processes, and a unit case passes a double with a fake clock. It reads
no clock of its own. Standard library only.
"""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

SCHEMA = "demo-deployment/v1"
MANIFEST_SCHEMA = "demo-deployment-manifest/v1"
VISIT_SCHEMA = "demo-visit/v1"
LOOP_SCHEMA = "demo-loop/v1"
SCENARIOS_SCHEMA = "demo-scenarios/v1"
BOUNDS_SCHEMA = "demo-deployment-bounds/v1"
GATES_SCHEMA = "demo-gates/v1"
REMOVAL_SCHEMA = "demo-removal/v1"
START_FILE, VISITS_FILE, LOOPS_FILE, MANIFEST_FILE = "deployment.json", "visits.jsonl", "loops.jsonl", "manifest.json"
VISIT_FILE, REMOVED_FILE, ROWS_FILE, CARD_FILE = "visit.json", "removed.json", "rows.json", "scorecard.json"
LOOPS_DIR = "loops"

OPERATIONS = ("continuous", "test")
DEFAULT_OPERATION = "continuous"
# What an operation is. The loop below reads these rows and never compares the name of an operation: a
# deployment in "test" and one in "continuous" run the same statements, with other values in these fields.
#   loops          how many loops it runs when the caller names none: one, or until it is ended
#   warmup         whether its first loops warm the host and its next ones are the graded loops
#   failure_limit  whether a declared number of consecutive failed visits ends it
#   end            how it ends when its loops are done
#   clean_ends     the ends after which its exit status can be zero
#   every_scenario whether an exit status of zero needs a counted visit of every scenario of the list in effect
OPERATION_RULES = {
    "continuous": {"loops": None, "warmup": True, "failure_limit": True, "end": "loops",
                   "clean_ends": ["loops", "duration", "stop"], "every_scenario": False,
                   "exit": "0 when it ended by its bound or by a stop and no counted visit failed",
                   "meaning": "every scenario in list order, and after the last one the first again, until a signal, "
                              "--loops or --duration ends it: what is shown"},
    "test": {"loops": 1, "warmup": False, "failure_limit": False, "end": "test", "clean_ends": ["test"],
             "every_scenario": True, "exit": "0 only when every scenario of the pass functions",
             "meaning": "every scenario exactly once, in list order, each with a verdict: for debugging"},
}
STATUSES = ("proposed", "calibrated")
ROLES = ("graded", "control", "diagnostic")
# The arms of Sprint 4.1, and the entries a scenario may name on each axis.
ARMS = ("dsp_only", "capture_only", "ai_only", "concurrent", "concurrent_reference")
GPU_SHARING = ("mps_default", "mps_priority", "mps_thread_pct", "time_slicing")
SENSOR_RELEASE = ("immediate", "after_radio")
FAULTS = ("none", "consumer_exit", "consumer_restart")
BRANCHES = ("cusense_like", "delay_doppler")
RUNTIMES = {"cusense_like": ("native", "reference", "off"), "delay_doppler": ("reference", "off")}
STAGES = {"cusense_like": ("o3_executed", "off"), "delay_doppler": ("o2_pilot_ls", "off")}
STREAMS = ("radio", "o2", "o3", "feed", "decisions.cusense_like", "decisions.delay_doppler")
GROUPS = ("training", "validation", "held_out")
SCENARIO_FIELDS = ("name", "arm", "role", "axes", "episodes", "streams", "replays", "controls")
AXES_FIELDS = ("gpu_sharing", "sensor_release", "fault", "runtime", "input_stage")
BOUNDS_FIELDS = ("schema", "status", "warmup_loops", "graded_loops", "graded_span_min_s", "transition_max_ms",
                 "visit_max_s", "max_consecutive_failed_visits", "retention", "live_decisions", "launch_config",
                 "levels_config")
RETENTION_FIELDS = ("raw_loops", "removes")
GATE_FIELDS = ("schema", "status", "branch", "scope", "present_episodes", "absent_episodes", "min_timely_positives",
               "max_false_alerts", "min_jobs_within_allowance", "absent_missing", "band")
GATE_NAMES = ("timely_presence", "false_alert", "jobs_within_allowance")
ABSENT_RULES = ("inconclusive_if_unobserved_could_change_the_verdict",)
BAND_RULES = ("inconclusive_if_the_bounds_straddle_the_limit", "as_published")
NAME = re.compile(r"^[a-z0-9][a-z0-9_]{0,47}$")
# What retention may remove from the directory of a visit, as patterns below it. Everything else stays.
REMOVABLE = {"decoded_blocks": ("native/radio/*.bin",), "record_archives": ("tail-*/**/*.obs",)}
# The checks of a verdict, in the order they are made. The first one that failed is named.
CHECKS = ("launch", "streams", "reconciled", "recount", "kpi")
CHECK_STATES = ("passed", "failed", "not_built", "not_run")
# A check that a later sprint builds may be reported as not built. No other check may. Sprint 4.4 built the
# last one, kpi: every check of a verdict now passes or fails, and none may be reported as not built.
BUILT_LATER = {}
VERDICTS = ("functions", "fails")
ENDS = {"loops": "the declared number of loops ran", "duration": "the declared duration passed",
        "stop": "a stop was requested, and the visit in flight ended", "interrupt": "the visit in flight was "
        "interrupted", "failure_limit": "the declared number of consecutive visits failed", "test": "every scenario "
        "of the pass ran once"}


class DeploymentError(ValueError):
    """A deployment cannot be started or read as documented. Nothing of it runs."""


class Interrupted(Exception):
    """The visit in flight was stopped before it ended. It is in no count."""


# ---------------------------------------------------------------- numbers and files
def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha256(path):
    made = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            made.update(chunk)
    return made.hexdigest()


def _count(value, name, low=0):
    if type(value) is not int or value < low:
        raise DeploymentError(f"{name} is an integer of at least {low}")
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise DeploymentError(f"{name} is a positive number")
    return value


def write_new(path, value):
    """Write a JSON object to a file that must not exist. Evidence is never overwritten."""
    try:
        with open(path, "x", encoding="ascii") as stream:
            stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
    except FileExistsError:
        raise DeploymentError(f"{path} already exists. Evidence is never overwritten.") from None


def append_line(path, value):
    with open(path, "a", encoding="ascii") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")


def lines_of(path):
    """The complete lines of a file with one JSON object per line. A last line without its newline is not parsed."""
    try:
        text = Path(path).read_text(encoding="ascii")
    except OSError as error:
        raise DeploymentError(f"{path}: {error}") from None
    whole = text if text.endswith("\n") else text[:text.rfind("\n") + 1]
    try:
        return [json.loads(line) for line in whole.splitlines() if line.strip()]
    except ValueError as error:
        raise DeploymentError(f"{path} holds a line that is no JSON object: {error}") from None


# ---------------------------------------------------------------- operation
def check_operation(operation):
    if operation not in OPERATIONS:
        raise DeploymentError(f"unknown operation {operation!r}: an operation is " + " or ".join(OPERATIONS))
    return operation


# ---------------------------------------------------------------- scenarios
def arm_streams(arm, axes):
    """The streams that an arm of Sprint 4.1 produces under the entries of a scenario, in the order of STREAMS."""
    if arm == "dsp_only":
        made = {"radio"}
    elif arm == "capture_only":
        made = {"radio", "o2", "o3"}
    elif arm == "ai_only":
        made = {"feed", "decisions.cusense_like"}
    else:
        made = {"radio", "o2", "o3"}
        # A sensor that is ended by a fault writes no decision file: its windows are missing, not scored.
        if axes["fault"] == "none":
            made.add("decisions.cusense_like")
        if axes["runtime"]["delay_doppler"] == "reference":
            made.add("decisions.delay_doppler")
    return [stream for stream in STREAMS if stream in made]


def _arm_problem(arm, axes):
    """Why the entries of a scenario are not those its arm runs, or None."""
    runtime, stage, fault = axes["runtime"], axes["input_stage"], axes["fault"]
    wanted = {"dsp_only": (("off",), ("off",)), "capture_only": (("off",), ("off",)), "ai_only": (("native",), ("off",)),
              "concurrent": (("native",), ("reference", "off")), "concurrent_reference": (("reference",), ("off",))}[arm]
    if runtime["cusense_like"] not in wanted[0] or runtime["delay_doppler"] not in wanted[1]:
        return (f"the arm {arm} runs the cuSense-like branch as {' or '.join(wanted[0])} and the delay-Doppler branch "
                f"as {' or '.join(wanted[1])}")
    for branch, on in (("cusense_like", "o3_executed"), ("delay_doppler", "o2_pilot_ls")):
        if stage[branch] != ("off" if runtime[branch] == "off" else on):
            return f"the input stage of {branch} is {on} where the branch runs and off where it does not"
    if fault != "none" and (arm != "concurrent" or axes["gpu_sharing"] == "time_slicing"):
        return "a fault ends the sensor of the arm concurrent under MPS, and of no other arm"
    if axes["gpu_sharing"] == "time_slicing" and arm not in ("concurrent", "concurrent_reference"):
        return "time slicing is the labeled control of an arm with a receiver and a sensor"
    if axes["sensor_release"] == "after_radio" and (axes["gpu_sharing"] != "mps_default" or runtime["cusense_like"] != "native"):
        return "the release after_radio is applied to the native sensor under mps_default: one control at a time"
    return None


def check_scenario(entry, position=0):
    """Apply every rule of one scenario entry. Raises DeploymentError."""
    where = f"scenario {position}"
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"]:
        raise DeploymentError(f"{where} has no name: a scenario is named, and a visit lies in a directory of that name")
    name = entry["name"]
    where = f"the scenario {name}"
    if not NAME.match(name):
        raise DeploymentError(f"{where} is named by lower-case letters, digits and underscores: its name is a directory")
    if set(entry) != set(SCENARIO_FIELDS):
        raise DeploymentError(f"{where} names exactly: " + ", ".join(SCENARIO_FIELDS))
    if entry["arm"] not in ARMS:
        raise DeploymentError(f"{where} names the unknown arm {entry['arm']!r}: an arm of Sprint 4.1 is one of "
                              + ", ".join(ARMS))
    if entry["role"] not in ROLES:
        raise DeploymentError(f"{where} is {' or '.join(ROLES)}: a gate reads it, it is the control of one that a gate "
                              "reads, or it is a diagnostic that no gate reads")
    axes = entry["axes"]
    if not isinstance(axes, dict) or set(axes) != set(AXES_FIELDS):
        raise DeploymentError(f"the axes of {where} name exactly: " + ", ".join(AXES_FIELDS))
    for key, known in (("gpu_sharing", GPU_SHARING), ("sensor_release", SENSOR_RELEASE), ("fault", FAULTS)):
        if axes[key] not in known:
            raise DeploymentError(f"{where} names the unknown entry {axes[key]!r} on the axis {key}: " + ", ".join(known))
    for key, known in (("runtime", RUNTIMES), ("input_stage", STAGES)):
        if not isinstance(axes[key], dict) or set(axes[key]) != set(BRANCHES) \
                or any(axes[key][branch] not in known[branch] for branch in BRANCHES):
            raise DeploymentError(f"{where} names its {key} per branch, " + " and ".join(BRANCHES) + ", each one of "
                                  + "; ".join(f"{branch}: {', '.join(known[branch])}" for branch in BRANCHES))
    problem = _arm_problem(entry["arm"], axes)
    if problem:
        raise DeploymentError(f"{where}: {problem}")
    episodes = entry["episodes"]
    if not isinstance(episodes, dict) or set(episodes) != {"group", "pairs"} or episodes["group"] not in GROUPS:
        raise DeploymentError(f"{where} names its episodes by group, " + ", ".join(GROUPS) + ", and pairs")
    _count(episodes["pairs"], f"episodes.pairs of {where}", 1)
    streams = entry["streams"]
    if not isinstance(streams, dict) or set(streams) != {"produces", "off"} \
            or not all(isinstance(streams[key], list) for key in streams):
        raise DeploymentError(f"{where} lists the streams it produces and those that are off")
    wanted = arm_streams(entry["arm"], axes)
    if streams["produces"] != wanted or streams["off"] != [stream for stream in STREAMS if stream not in wanted]:
        raise DeploymentError(f"{where} runs the arm {entry['arm']}, which produces {', '.join(wanted)} and nothing "
                              f"else of {', '.join(STREAMS)}: the entry lists both, each in that order")
    if (entry["arm"] == "ai_only") != isinstance(entry["replays"], str):
        raise DeploymentError(f"{where}: the arm ai_only names the scenario whose buffered records it replays, and no "
                              "other arm replays")
    if not isinstance(entry["controls"], list) or any(not isinstance(item, str) for item in entry["controls"]) \
            or (entry["role"] == "graded") != bool(entry["controls"]):
        raise DeploymentError(f"{where}: a graded scenario names its controls, and no other scenario names one")
    return entry


def identity(entry):
    """What makes a scenario the scenario it is: its arm, its entries per axis and the episodes it replays."""
    return sha256_of([entry["arm"], entry["axes"], entry["episodes"]])


def check_scenarios(scenarios):
    """Apply every rule of an ordered list of scenarios. Raises DeploymentError before a process exists."""
    if not isinstance(scenarios, dict) or set(scenarios) != {"schema", "status", "list"} \
            or scenarios["schema"] != SCENARIOS_SCHEMA or scenarios["status"] not in STATUSES:
        raise DeploymentError(f"scenarios are a {SCENARIOS_SCHEMA} object with a status, " + " or ".join(STATUSES)
                              + ", and an ordered list")
    listed = scenarios["list"]
    if not isinstance(listed, list) or not listed:
        raise DeploymentError("a deployment runs one scenario at least")
    names, seen = {}, {}
    for position, entry in enumerate(listed):
        check_scenario(entry, position)
        if entry["name"] in names:
            raise DeploymentError(f"two scenarios are named {entry['name']}: a name is unique in its list")
        same = seen.get(identity(entry))
        if same is not None:
            raise DeploymentError(f"the scenarios {same} and {entry['name']} have equal arm, axes and episodes: they are "
                                  "one scenario, and a list names a scenario once")
        seen[identity(entry)] = entry["name"]
        names[entry["name"]] = position
    first = listed[0]["episodes"]
    for entry in listed:
        if entry["episodes"] != first:
            raise DeploymentError(f"the scenario {entry['name']} replays other episodes than {listed[0]['name']}: the "
                                  "scenarios of one list replay the same entries on one offered schedule")
        source = entry["replays"]
        if source is not None:
            if source not in names or names[source] >= names[entry["name"]] or listed[names[source]]["arm"] != "capture_only":
                raise DeploymentError(f"the scenario {entry['name']} replays the records of {source!r}, which is no "
                                      "scenario of the arm capture_only before it in the list")
        for control in entry["controls"]:
            if control not in names or listed[names[control]]["role"] != "control":
                raise DeploymentError(f"missing control: the graded scenario {entry['name']} names the control "
                                      f"{control!r}, which is no scenario of the list with the role control")
    return scenarios


def scenarios_sha256(scenarios):
    return sha256_of(check_scenarios(scenarios))


def select(scenarios, names=None):
    """The scenarios a deployment visits, in list order: all of them, or the named part of the list."""
    listed = check_scenarios(scenarios)["list"]
    if not names:
        return list(listed)
    known = {entry["name"] for entry in listed}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise DeploymentError(f"unknown scenario {unknown[0]!r}: the list holds " + ", ".join(entry["name"] for entry in listed))
    if len(set(names)) != len(names):
        raise DeploymentError("a scenario is selected once")
    chosen = [entry for entry in listed if entry["name"] in names]
    for entry in chosen:
        if entry["replays"] is not None and entry["replays"] not in names:
            raise DeploymentError(f"the scenario {entry['name']} replays the records that {entry['replays']} keeps in "
                                  f"the same loop: select both")
    return chosen


def check_readable(scenarios, levels_status):
    """No held-out realization is read under proposed service levels."""
    if levels_status not in STATUSES:
        raise DeploymentError('the status of service levels is "proposed" or "calibrated"')
    held = [entry["name"] for entry in scenarios["list"] if entry["episodes"]["group"] == "held_out"]
    if held and levels_status != "calibrated":
        raise DeploymentError(f"the scenario {held[0]} replays held-out episodes, and the service levels are proposed: "
                              "no held-out realization is read before Sprint 4.6 has calibrated them")
    return scenarios


def launch_arguments(entry):
    """What a scenario asks of the launcher of Sprint 4.1: its arm, the sharing, the contention control and the fault."""
    axes = entry["axes"]
    sliced = axes["gpu_sharing"] == "time_slicing"
    control = "release_after_radio" if axes["sensor_release"] == "after_radio" else \
        "mps_default" if sliced else axes["gpu_sharing"]
    return {"arm": entry["arm"], "sharing": "time_slicing" if sliced else "mps", "control": control,
            "fault": None if axes["fault"] == "none" else axes["fault"]}


def expected_processes(entry):
    """The processes a scenario launches, by role: {role: kind}. What its launch record has to name."""
    arm, axes = entry["arm"], entry["axes"]
    made = {"producer": "sense_feed" if arm == "ai_only" else "pilot_ls"}
    sensor = {"native": "sense_host", "reference": "cusense"}.get(axes["runtime"]["cusense_like"])
    if arm == "capture_only":
        made.update(o3="obs_tail", o2="obs_tail")
    elif sensor is not None:
        made["sensor"] = sensor
        if arm != "ai_only":
            made["o2"] = "presence" if axes["runtime"]["delay_doppler"] == "reference" else "obs_tail"
    if axes["fault"] == "consumer_restart":
        made["takeover"] = "obs_tail"
    return made


def expected_label(entry):
    """The sharing label a launch of a scenario has to carry."""
    return "time_slicing" if entry["axes"]["gpu_sharing"] == "time_slicing" else "mps"


# ---------------------------------------------------------------- bounds of a deployment
def check_bounds(bounds):
    """The bounds of a deployment: its loops, its transition, the duration of a visit, its failure limit, its retention."""
    if not isinstance(bounds, dict) or set(bounds) != set(BOUNDS_FIELDS) or bounds["schema"] != BOUNDS_SCHEMA:
        raise DeploymentError(f"the bounds of a deployment are a {BOUNDS_SCHEMA} object with exactly: "
                              + ", ".join(BOUNDS_FIELDS))
    if bounds["status"] not in STATUSES:
        raise DeploymentError('the status of the bounds of a deployment is "proposed" or "calibrated"')
    _count(bounds["warmup_loops"], "warmup_loops")
    _count(bounds["graded_loops"], "graded_loops", 1)
    _count(bounds["max_consecutive_failed_visits"], "max_consecutive_failed_visits", 1)
    for key in ("graded_span_min_s", "transition_max_ms", "visit_max_s"):
        _number(bounds[key], key)
    retention = bounds["retention"]
    if not isinstance(retention, dict) or set(retention) != set(RETENTION_FIELDS) \
            or not isinstance(retention["removes"], list) or any(kind not in REMOVABLE for kind in retention["removes"]) \
            or len(set(retention["removes"])) != len(retention["removes"]):
        raise DeploymentError("retention names raw_loops and removes, a list of: " + ", ".join(REMOVABLE))
    _count(retention["raw_loops"], "retention.raw_loops", 1)
    if type(bounds["live_decisions"]) is not bool:
        raise DeploymentError("live_decisions is true or false")
    for key in ("launch_config", "levels_config"):
        if not isinstance(bounds[key], str) or not bounds[key]:
            raise DeploymentError(f"{key} names a file of this checkout")
    return bounds


# ---------------------------------------------------------------- gates
def check_gates(gates):
    """The three count gates of the showing, declared before a run."""
    if not isinstance(gates, dict) or not set(GATE_FIELDS) <= set(gates) or gates["schema"] != GATES_SCHEMA:
        raise DeploymentError(f"the gates are a {GATES_SCHEMA} object that names: " + ", ".join(GATE_FIELDS))
    if gates["status"] not in STATUSES or gates["branch"] not in BRANCHES or gates["scope"] != "episodes":
        raise DeploymentError("the gates carry a status, grade one branch of " + ", ".join(BRANCHES) + " and count by "
                              "episodes: one prospectively selected window per realization")
    for key in ("present_episodes", "absent_episodes"):
        _count(gates[key], key, 1)
    _count(gates["min_timely_positives"], "min_timely_positives")
    _count(gates["max_false_alerts"], "max_false_alerts")
    if gates["min_timely_positives"] > gates["present_episodes"] or gates["max_false_alerts"] > gates["absent_episodes"]:
        raise DeploymentError("a count gate lies inside its denominator")
    share = gates["min_jobs_within_allowance"]
    if not isinstance(share, dict) or set(share) != {"numerator", "denominator"}:
        raise DeploymentError("min_jobs_within_allowance is a share of two integers, numerator and denominator")
    _count(share["denominator"], "min_jobs_within_allowance.denominator", 1)
    _count(share["numerator"], "min_jobs_within_allowance.numerator")
    if share["numerator"] > share["denominator"]:
        raise DeploymentError("min_jobs_within_allowance is a share of one at most")
    if gates["absent_missing"] not in ABSENT_RULES or gates["band"] not in BAND_RULES:
        raise DeploymentError("the gates declare how a missing absent decision and a window in the band of the "
                              "threshold are treated: " + ", ".join(ABSENT_RULES + BAND_RULES))
    return gates


def _gate(name, verdict, numerator, denominator, limit, reason, **more):
    return dict({"gate": name, "verdict": verdict, "numerator": numerator, "denominator": denominator, "limit": limit,
                 "reason": reason}, **more)


def count_gates(card, gates, graded=True):
    """The three count gates on the scorecard of one visit: {"graded", "status", "gates": [...], "verdict"}.

    card is a demo-scorecard-arm/v1 object of one launch, never of a pool. The gates read
    jobs.within_allowance of its radio side and timely_presence and false_alert of the selected
    window of every episode of the graded branch. Under proposed service levels, or with graded
    false, every gate is "not_graded": its counts are stated and decide nothing. Otherwise a gate
    is "pass", "fail" or "inconclusive". A gate is inconclusive when the absent decisions that
    are missing could change its verdict, and, by the declared rule, when the bounds of a count
    with windows in the band of the threshold lie on both sides of its limit. A card with other
    denominators than the gates declare is refused.
    """
    check_gates(gates)
    if not isinstance(card, dict) or card.get("pooled") != 1:
        raise DeploymentError("a gate reads the scorecard of one visit, never of a pool")
    branch, levels = gates["branch"], card["levels"]["status"]
    live = graded and levels == "calibrated" and gates["status"] == "calibrated"
    why = None if live else ("the visit is of no graded loop" if not graded else
                             f"the service levels are {levels} and the gates {gates['status']}: a proposed level grades "
                             "nothing")
    sensing = (card.get("sensing") or {}).get(branch)
    radio = card.get("radio")
    if sensing is None or radio is None:
        raise DeploymentError(f"the scorecard holds no receiver or no decision of the branch {branch}: no gate reads it")
    if not sensing["labeled"]:
        raise DeploymentError("the scorecard was reduced without truth: no presence count follows from it")
    sides = sensing["presence"]["episodes"]
    present, absent, band = sides["target_present"], sides["target_absent"], sides["band"]
    made = []
    if live and (present["eligible"] != gates["present_episodes"] or absent["eligible"] != gates["absent_episodes"]):
        raise DeploymentError(f"the gates are declared on {gates['present_episodes']} target-present and "
                              f"{gates['absent_episodes']} target-absent episodes, and the scorecard holds "
                              f"{present['eligible']} and {absent['eligible']}")
    straddle = gates["band"] == "inconclusive_if_the_bounds_straddle_the_limit"
    # ---- Timely presence: only a timely positive of a target-present episode is a success.
    low, high = gates["min_timely_positives"], band["target_present"]["timely_positive"]
    count = present["timely_positive"]
    if not live:
        verdict, reason = "not_graded", why
    elif straddle and high["at_least"] < low <= high["at_most"]:
        verdict, reason = "inconclusive", (f"between {high['at_least']} and {high['at_most']} with the windows in the "
                                           f"band of the threshold, on both sides of {low}")
    else:
        verdict = "pass" if count >= low else "fail"
        reason = f"{count} timely positives of {present['eligible']} target-present episodes, {low} needed"
    made.append(_gate("timely_presence", verdict, count, present["eligible"], {"at_least": low}, reason,
                      bounds=high, late_positive=present["late_positive"], dropped=present["dropped"],
                      invalid=present["invalid"], missing=present["missing"]))
    # ---- False alerts: a positive of a target-absent episode counts whenever it was published.
    most, bounds = gates["max_false_alerts"], band["target_absent"]["positive"]
    alerts, unobserved = absent["positive"], absent["eligible"] - absent["positive"] - absent["negative"]
    if not live:
        verdict, reason = "not_graded", why
    elif alerts > most and not (straddle and bounds["at_least"] <= most):
        verdict, reason = "fail", f"{alerts} false alerts of {absent['eligible']} target-absent episodes, {most} allowed"
    elif straddle and bounds["at_least"] <= most < bounds["at_most"]:
        verdict, reason = "inconclusive", (f"between {bounds['at_least']} and {bounds['at_most']} with the windows in "
                                           f"the band of the threshold, on both sides of {most}")
    elif (bounds["at_most"] if straddle else alerts) + unobserved > most:
        verdict, reason = "inconclusive", (f"{alerts} false alerts and {unobserved} absent decisions that are missing: "
                                           f"an unobserved alert could pass {most}")
    else:
        verdict, reason = "pass", (f"{alerts} false alerts of {absent['eligible']} target-absent episodes, {most} "
                                   f"allowed; {unobserved} absent decisions are missing")
    made.append(_gate("false_alert", verdict, alerts, absent["eligible"], {"at_most": most}, reason, bounds=bounds,
                      valid_absent_decisions=absent["positive"] + absent["negative"], unobserved=unobserved))
    # ---- Radio: offered jobs done within their release plus the configured allowance, in whole numbers.
    within, share = radio["jobs"]["within_allowance"], gates["min_jobs_within_allowance"]
    needed = Fraction(share["numerator"], share["denominator"])
    if not live:
        verdict, reason = "not_graded", why
    elif within["denominator"] == 0:
        verdict, reason = "inconclusive", "no job was offered: the share is undefined"
    else:
        verdict = "pass" if Fraction(within["numerator"], within["denominator"]) >= needed else "fail"
        reason = (f"{within['numerator']} of {within['denominator']} offered jobs within their release plus "
                  f"{radio['allowance_us']} us, {share['numerator']} of {share['denominator']} needed")
    made.append(_gate("jobs_within_allowance", verdict, within["numerator"], within["denominator"],
                      {"at_least": dict(share)}, reason, allowance_us=radio["allowance_us"]))
    verdicts = [item["verdict"] for item in made]
    whole = "not_graded" if not live else "fail" if "fail" in verdicts else \
        "inconclusive" if "inconclusive" in verdicts else "pass"
    return {"schema": GATES_SCHEMA, "graded": live, "status": gates["status"], "levels_status": levels,
            "branch": branch, "run": card["runs"][0], "gates": made, "verdict": whole, "reason": why}


def episode_outcomes(rows, branch):
    """The selected window of every episode of one branch, as rows of a demo-rows/v1 object: what a showing lists."""
    found = (rows.get("sensing") or {}).get(branch)
    if found is None:
        return []
    return [{"episode": row["episode"], "pair": row["pair"], "label": row["label"], "window": row["index"],
             "state": row["state"], "present": row["present"], "in_band": row["in_band"], "margin": row["margin"],
             "latency_us": None if row["latency_ns"] is None else row["latency_ns"] / 1000.0}
            for row in found["rows"] if row["selected"]]


# ---------------------------------------------------------------- verdict of a visit
def check_result(state, check, detail):
    """One check of a verdict."""
    if check not in CHECKS or state not in CHECK_STATES:
        raise DeploymentError(f"a check is one of {', '.join(CHECKS)} in one of the states {', '.join(CHECK_STATES)}")
    if state == "not_built" and check not in BUILT_LATER:
        raise DeploymentError(f"the check {check} is built: it passes or it fails")
    return {"check": check, "state": state, "detail": str(detail)}


def verdict_of(checks):
    """Does a scenario function? {"verdict", "first_failed", "not_built", "checks"} from the checks of one visit.

    Every check of CHECKS is required, in that order. A scenario functions when none of them
    failed. A check that a later sprint builds, an entry of BUILT_LATER, may be reported as
    not_built: it is listed, it is never counted as passed, and the ticket does not close before
    it exists. A check that was not reported, or not run, fails.
    """
    by_name = {}
    for item in checks or []:
        check_result(item["state"], item["check"], item["detail"])
        if item["check"] in by_name:
            raise DeploymentError(f"the check {item['check']} is reported twice")
        by_name[item["check"]] = item
    ordered, first, missing = [], None, []
    for name in CHECKS:
        item = by_name.get(name) or {"check": name, "state": "not_run", "detail": "the check was not reported"}
        ordered.append(item)
        if item["state"] == "not_built":
            missing.append(name)
        elif item["state"] != "passed" and first is None:
            first = name
    return {"verdict": "functions" if first is None else "fails", "first_failed": first, "not_built": missing,
            "checks": ordered}


# ---------------------------------------------------------------- retention
def removable(directory, kinds):
    """The files of one visit that the declared retention may remove, as sorted relative paths."""
    directory, found = Path(directory), set()
    for kind in kinds:
        for pattern in REMOVABLE[kind]:
            found.update(path.relative_to(directory).as_posix() for path in directory.glob(pattern) if path.is_file())
    return sorted(found)


def prune_visit(directory, kinds, kept=(ROWS_FILE, CARD_FILE)):
    """Remove the decoded blocks and the record archives of one visit, and record what was removed.

    The rows and the scorecard of the visit must exist. The hash and the size of every file are
    written to removed.json, a new file, before the first one is removed. Returns the record, or
    None when the visit holds nothing to remove. A visit is pruned once.
    """
    directory = Path(directory)
    lacking = [name for name in kept if not (directory / name).is_file()]
    if lacking:
        raise DeploymentError(f"{directory} holds no {lacking[0]}: nothing of a visit is removed before its rows and "
                              "its scorecard are written")
    if (directory / REMOVED_FILE).exists():
        raise DeploymentError(f"{directory} was pruned already: a removal is recorded once and is no overwrite")
    names = removable(directory, kinds)
    if not names:
        return None
    files = [{"path": name, "bytes": (directory / name).stat().st_size, "sha256": file_sha256(directory / name)}
             for name in names]
    record = {"schema": REMOVAL_SCHEMA, "kinds": list(kinds), "files": len(files),
              "bytes": sum(item["bytes"] for item in files), "sha256": sha256_of(files),
              "kept": {name: file_sha256(directory / name) for name in kept}, "removed": files}
    write_new(directory / REMOVED_FILE, record)
    for name in names:
        (directory / name).unlink()
    return {key: record[key] for key in ("kinds", "files", "bytes", "sha256")}


# ---------------------------------------------------------------- the deployment
class Deployment:
    """One deployment of an ordered list of scenarios in one operation.

    bench is the object that does the work: prepare(directory) once before the first visit,
    which returns what it froze; visit(ticket) per visit, which returns its checks, its times
    and its scorecard; and close() at the end. clock returns nanoseconds of a monotonic clock.
    Nothing here starts a process or reads a record of one.
    """

    def __init__(self, directory, operation, scenarios, bounds, bench, clock, levels_status="proposed", gates=None,
                 selected=None, loops=None, duration_s=None, announce=None, context=None):
        self.directory, self.bench, self.clock = Path(directory), bench, clock
        self.operation, self.rules = check_operation(operation), OPERATION_RULES[operation]
        self.scenarios = check_readable(check_scenarios(scenarios), levels_status)
        self.bounds, self.levels_status = check_bounds(bounds), levels_status
        self.gates = None if gates is None else check_gates(gates)
        self.listed = select(scenarios, selected)
        self.selected = None if not selected else [entry["name"] for entry in self.listed]
        if self.rules["loops"] is not None and (loops is not None or duration_s is not None):
            raise DeploymentError(f"the operation {operation} runs every scenario exactly once: it takes no --loops and "
                                  "no --duration")
        self.loops = self.rules["loops"] if self.rules["loops"] is not None else \
            None if loops is None else _count(loops, "--loops", 1)
        self.duration_s = None if duration_s is None else _number(duration_s, "--duration")
        self.announce = announce or (lambda line: None)
        self.context = dict(context or {})
        self.run_id = self.directory.name
        self.warmup_loops = self.bounds["warmup_loops"] if self.rules["warmup"] else 0
        self.graded = range(self.warmup_loops, self.warmup_loops + self.bounds["graded_loops"]) \
            if self.rules["warmup"] else range(0)
        self.stop_reason, self.visits, self.loop_records, self.removals = None, [], [], []
        self.prepared, self.pruned = None, set()

    # ---- what a caller may do while it runs
    def request_stop(self, reason="a stop was requested"):
        """Let the visit in flight end, and start no other one."""
        if self.stop_reason is None:
            self.stop_reason = reason

    # ---- the loop
    def run(self):
        """Run the deployment and return its manifest. Raises DeploymentError when it cannot start."""
        if self.directory.exists():
            raise DeploymentError(f"{self.directory} already exists. Evidence is never overwritten.")
        self.directory.mkdir(parents=True)
        began = self.clock()
        self.prepared = self.bench.prepare(self.directory)
        start = {"schema": SCHEMA, "run_id": self.run_id, "operation": self.operation,
                 "operation_rule": self.rules, "default_operation": DEFAULT_OPERATION,
                 "scenarios": self.scenarios, "scenarios_sha256": sha256_of(self.scenarios),
                 "visited": [entry["name"] for entry in self.listed], "selection": self.selected,
                 "bounds": self.bounds, "bounds_sha256": sha256_of(self.bounds),
                 "levels_status": self.levels_status, "gates": self.gates,
                 "loops": self.loops, "duration_s": self.duration_s, "warmup_loops": self.warmup_loops,
                 "graded_loops": list(self.graded), "layout": f"{LOOPS_DIR}/<loop>/<scenario>, one directory per visit",
                 "checks": list(CHECKS), "not_built": dict(BUILT_LATER), "prepared": self.prepared,
                 "t_start_ns": began, "context": self.context}
        write_new(self.directory / START_FILE, start)
        (self.directory / LOOPS_DIR).mkdir()
        self.announce(f"deployment {self.run_id}: operation {self.operation}, {len(self.listed)} scenario(s) per loop "
                      f"({', '.join(entry['name'] for entry in self.listed)}), "
                      + ("one pass" if self.rules["loops"] == 1 else
                         f"{self.loops} loop(s)" if self.loops is not None else "loops until it is stopped")
                      + ("" if self.duration_s is None else f", at most {self.duration_s:g} s"))
        ended, failed_in_a_row, loop, first = None, 0, 0, self.clock()
        try:
            while ended is None:
                if self.loops is not None and loop >= self.loops:
                    ended = self.rules["end"]
                    break
                for position, entry in enumerate(self.listed):
                    if self.stop_reason is not None:
                        ended = "stop"
                        break
                    if self.duration_s is not None and self.clock() - first >= self.duration_s * 1e9:
                        ended = "duration"
                        break
                    visit = self._visit(loop, position, entry)
                    if visit["state"] == "interrupted":
                        ended = "interrupt"
                        break
                    failed_in_a_row = failed_in_a_row + 1 if visit["verdict"] == "fails" else 0
                    if self.rules["failure_limit"] and failed_in_a_row >= self.bounds["max_consecutive_failed_visits"]:
                        ended = "failure_limit"
                        break
                else:
                    self._end_loop(loop, complete=True)
                    loop += 1
                    continue
                self._end_loop(loop, complete=False)
        except KeyboardInterrupt:
            # An interrupt between two visits: no visit was in flight, and what ended is in its counts.
            ended = "interrupt"
        finally:
            closed = self._close()
        return self._manifest(ended, began, closed)

    def _visit(self, loop, position, entry):
        name = entry["name"]
        directory = self.directory / LOOPS_DIR / f"{loop:04d}" / name
        if directory.exists():
            raise DeploymentError(f"{directory} already exists: no two visits share a directory")
        directory.mkdir(parents=True)
        previous = next((item for item in reversed(self.visits) if item["state"] == "ended"), None)
        ticket = {"deployment": self.run_id, "operation": self.operation, "loop": loop, "position": position,
                  "of": len(self.listed), "scenario": entry, "visit": f"{loop:04d}/{name}", "directory": directory,
                  "warmup": loop < self.warmup_loops, "graded_loop": loop in self.graded,
                  "next": self.listed[(position + 1) % len(self.listed)]["name"]}
        record = {"schema": VISIT_SCHEMA, "deployment": self.run_id, "operation": self.operation, "loop": loop,
                  "position": position, "of": len(self.listed), "scenario": name, "visit": ticket["visit"],
                  "role": entry["role"], "directory": directory.relative_to(self.directory).as_posix(),
                  "warmup": ticket["warmup"], "graded_loop": ticket["graded_loop"], "state": "ended", "verdict": None,
                  "first_failed": None, "detail": None, "not_built": [], "checks": [], "said": None, "counts": None,
                  "figures": None,
                  "facts": None, "run_id": None, "artifact_sha256": None, "scorecard_sha256": None, "gates": None,
                  "episodes": None, "phases": None, "times": None, "transition": None, "duration": None,
                  "retention": None, "problem": None, "t_started_ns": self.clock(), "t_ended_ns": None}
        try:
            result = self.bench.visit(ticket)
        except (Interrupted, KeyboardInterrupt) as stop:
            record.update(state="interrupted", t_ended_ns=self.clock(),
                          problem=f"interrupted: {stop}" if str(stop) else "interrupted")
            self._keep(directory, record)
            self.announce(f"{ticket['visit']}  {position + 1} of {len(self.listed)}  interrupted: it is in no count")
            return record
        record["t_ended_ns"] = self.clock()
        judged = verdict_of(result.get("checks"))
        card, rows = result.get("card"), result.get("rows")
        record.update(verdict=judged["verdict"], first_failed=judged["first_failed"], not_built=judged["not_built"],
                      checks=judged["checks"], said=result.get("said"),
                      detail=None if judged["first_failed"] is None else next(
                          item["detail"] for item in judged["checks"] if item["check"] == judged["first_failed"]),
                      counts=None if card is None else card["counts"], figures=result.get("figures"),
                      facts=result.get("facts"), run_id=result.get("run_id"),
                      artifact_sha256=result.get("artifact_sha256"), scorecard_sha256=result.get("scorecard_sha256"),
                      phases=result.get("phases"), times=result.get("times"))
        if self.gates is not None and entry["role"] == "graded" and card is not None \
                and (card.get("sensing") or {}).get(self.gates["branch"]) is not None and card.get("radio") is not None:
            try:
                record["gates"] = count_gates(card, self.gates, graded=ticket["graded_loop"])
            except DeploymentError as error:
                record["gates"] = {"schema": GATES_SCHEMA, "graded": False, "verdict": "refused", "reason": str(error),
                                   "gates": []}
            if rows is not None:
                record["episodes"] = episode_outcomes(rows, self.gates["branch"])
        record["transition"] = self._transition(previous, record, loop)
        seconds = (record["t_ended_ns"] - record["t_started_ns"]) / 1e9
        record["duration"] = {"s": seconds, "bound_s": self.bounds["visit_max_s"], "status": self.bounds["status"],
                              "within": seconds <= self.bounds["visit_max_s"]}
        self._keep(directory, record)
        mark = " [warm-up]" if record["warmup"] else ""
        self.announce(f"{ticket['visit']}{mark}  {position + 1} of {len(self.listed)}  {record['verdict']}"
                      + ("" if judged["first_failed"] is None else f": {judged['first_failed']}: {record['detail'][:300]}")
                      + ("" if not record["said"] or judged["first_failed"] is not None else f": {record['said']}")
                      + ("" if record["transition"] is None else f"; transition {record['transition']['ms'] / 1000.0:.1f} s"))
        return record

    def _transition(self, previous, record, loop):
        """The time from the last release of the visit before to the first release of this one."""
        times = record["times"] or {}
        before = None if previous is None else (previous["times"] or {})
        if not before or times.get("t_first_ns") is None or before.get("t_last_ns") is None:
            return None
        gap = (times["t_first_ns"] - before["t_last_ns"]) / 1e6
        both = times.get("basis") == "release" and before.get("basis") == "release"
        return {"from": previous["visit"], "ms": gap, "basis": "release" if both else "process",
                "wrap": previous["loop"] != loop, "bound_ms": self.bounds["transition_max_ms"],
                "status": self.bounds["status"], "within": 0 <= gap <= self.bounds["transition_max_ms"]}

    def _keep(self, directory, record):
        self.visits.append(record)
        write_new(directory / VISIT_FILE, record)
        append_line(self.directory / VISITS_FILE, record)

    def _end_loop(self, loop, complete):
        mine = [item for item in self.visits if item["loop"] == loop]
        if not mine:
            return
        counted = [item for item in mine if item["state"] == "ended"]
        record = {"schema": LOOP_SCHEMA, "deployment": self.run_id, "loop": loop, "complete": complete,
                  "warmup": loop < self.warmup_loops, "graded": loop in self.graded,
                  "visits": len(counted), "functions": sum(item["verdict"] == "functions" for item in counted),
                  "fails": sum(item["verdict"] == "fails" for item in counted),
                  "interrupted": sum(item["state"] == "interrupted" for item in mine),
                  "gates": loop_gates(counted, self.listed), "removed": []}
        if complete:
            record["removed"] = self._retain(loop)
        self.loop_records.append(record)
        append_line(self.directory / LOOPS_FILE, record)
        # What a visit holds beyond its line of the manifest is in its own files: a deployment that loops for
        # hours keeps the light fields of an older loop only.
        for item in self.visits:
            if item["loop"] < loop:
                item.update(counts=None, checks=None, episodes=None, figures=None, facts=None)

    def _retain(self, newest):
        """Remove what the declared retention allows of the loops that lie behind the newest complete one."""
        retention, done = self.bounds["retention"], []
        if not self.rules["warmup"] or not retention["removes"]:
            return done
        for loop in range(0, newest - retention["raw_loops"] + 1):
            if loop in self.graded or loop in self.pruned:
                continue
            self.pruned.add(loop)
            for visit in [item for item in self.visits if item["loop"] == loop and item["state"] == "ended"]:
                try:
                    found = prune_visit(self.directory / visit["directory"], retention["removes"])
                except DeploymentError as error:
                    found = {"refused": str(error)}
                if found is None:
                    continue
                visit["retention"] = found
                entry = dict(found, visit=visit["visit"], loop=loop, after_loop=newest)
                self.removals.append(entry)
                done.append(entry)
        return done

    def _close(self):
        try:
            return self.bench.close()
        except Exception as error:  # what a bench could not release is recorded and decides nothing
            return {"problem": f"{type(error).__name__}: {error}"}

    def _manifest(self, ended, began, closed):
        counted = [item for item in self.visits if item["state"] == "ended"]
        failed = [item for item in counted if item["verdict"] == "fails"]
        interrupted = [item for item in self.visits if item["state"] == "interrupted"]
        transitions = [dict(item["transition"], to=item["visit"]) for item in counted if item["transition"] is not None]
        complete = [record["loop"] for record in self.loop_records if record["complete"]]
        table = []
        for entry in self.listed:
            mine = [item for item in counted if item["scenario"] == entry["name"]]
            last = mine[-1] if mine else None
            table.append({"scenario": entry["name"], "role": entry["role"], "visits": len(mine),
                          "functions": sum(item["verdict"] == "functions" for item in mine),
                          "fails": sum(item["verdict"] == "fails" for item in mine),
                          "verdict": None if last is None else last["verdict"],
                          "first_failed": None if last is None else last["first_failed"],
                          "detail": None if last is None else last["detail"]})
        unvisited = [row["scenario"] for row in table if row["visits"] == 0]
        graded = [item for item in counted if item["graded_loop"]]
        span = None
        if graded and (graded[0]["times"] or {}).get("t_first_ns") is not None \
                and (graded[-1]["times"] or {}).get("t_last_ns") is not None:
            span = (graded[-1]["times"]["t_last_ns"] - graded[0]["times"]["t_first_ns"]) / 1e9
        # What an exit status of zero means is a row of the operation. No counted visit failed and none was
        # interrupted in both: a pass also needs a visit of every scenario, and a loop an end that it planned.
        clean = not failed and not interrupted and bool(counted) and ended in self.rules["clean_ends"] \
            and not (self.rules["every_scenario"] and unvisited)
        not_built = sorted({name for item in counted for name in item["not_built"]})
        manifest = {
            "schema": MANIFEST_SCHEMA, "run_id": self.run_id, "operation": self.operation, "ended": ended,
            "ended_because": ENDS.get(ended), "stop_reason": self.stop_reason,
            "exit_status": 0 if clean else 1, "exit_rule": self.rules["exit"],
            "scenarios_sha256": sha256_of(self.scenarios), "bounds_sha256": sha256_of(self.bounds),
            "visited": [entry["name"] for entry in self.listed], "levels_status": self.levels_status,
            "loops": {"started": len(self.loop_records), "complete": len(complete), "warmup": self.warmup_loops,
                      "graded": [loop for loop in self.graded if loop in complete],
                      "graded_declared": list(self.graded), "graded_span_s": span,
                      "graded_span_min_s": self.bounds["graded_span_min_s"],
                      "wraps": sum(item["wrap"] for item in transitions), "records": self.loop_records},
            "visits": {"launched": len(self.visits), "counted": len(counted), "functions": len(counted) - len(failed),
                       "fails": len(failed), "interrupted": len(interrupted),
                       "list": [{key: item[key] for key in ("visit", "loop", "position", "scenario", "role", "directory",
                                                            "warmup", "graded_loop", "state", "verdict", "first_failed",
                                                            "detail", "not_built", "said", "scorecard_sha256", "gates",
                                                            "transition", "duration", "phases", "retention", "problem")}
                                for item in self.visits]},
            "scenarios": table, "unvisited": unvisited,
            "transitions": {"count": len(transitions), "wraps": sum(item["wrap"] for item in transitions),
                            "bound_ms": self.bounds["transition_max_ms"], "status": self.bounds["status"],
                            "beyond_the_bound": sum(not item["within"] for item in transitions),
                            "largest_ms": max((item["ms"] for item in transitions), default=None),
                            "largest_wrap_ms": max((item["ms"] for item in transitions if item["wrap"]), default=None),
                            "list": transitions},
            "durations": {"bound_s": self.bounds["visit_max_s"], "status": self.bounds["status"],
                          "beyond_the_bound": sum(not item["duration"]["within"] for item in counted),
                          "largest_s": max((item["duration"]["s"] for item in counted), default=None)},
            "retention": dict(self.bounds["retention"], graded_loops_keep_every_raw_record=True,
                              removals=self.removals, pruned_loops=sorted(self.pruned)),
            "not_built": {name: BUILT_LATER[name] for name in not_built},
            "closes_ticket": False,
            "open": [f"the check {name} is not built ({BUILT_LATER[name]}): it is reported as not built, never as passed"
                     for name in not_built]
                    + ([f"the service levels are {self.levels_status}: no gate is graded and no held-out episode is read"]
                       if self.levels_status != "calibrated" else []),
            "bench": closed, "t_start_ns": began, "t_end_ns": self.clock()}
        write_new(self.directory / MANIFEST_FILE, manifest)
        self.announce(f"deployment {self.run_id} ended: {ENDS.get(ended)}; {len(counted)} visit(s) counted, "
                      f"{len(counted) - len(failed)} function, {len(failed)} fail, {len(interrupted)} interrupted; "
                      f"exit status {manifest['exit_status']}")
        return manifest


def loop_gates(visits, listed):
    """The gates of the graded visits of one loop, with the rule of the controls applied.

    A gate reads a graded visit only beside its controls: each control the entry names has a
    visit in the same loop that functions. A graded visit without one is refused, with the
    control named, whatever its own gates say.
    """
    by_name = {entry["name"]: entry for entry in listed}
    ended = {item["scenario"]: item for item in visits}
    made = []
    for item in visits:
        entry = by_name.get(item["scenario"])
        if entry is None or entry["role"] != "graded" or item["gates"] is None:
            continue
        lacking = [name for name in entry["controls"] if name not in ended]
        broken = [name for name in entry["controls"] if name in ended and ended[name]["verdict"] != "functions"]
        found = {"visit": item["visit"], "controls": list(entry["controls"]), "verdict": item["gates"]["verdict"],
                 "graded": item["gates"]["graded"], "reason": item["gates"].get("reason")}
        if lacking or broken:
            found.update(verdict="refused", reason=(
                f"missing control: the loop holds no visit of {', '.join(lacking)}" if lacking else
                f"missing control: {', '.join(broken)} does not function in this loop"))
        elif item["verdict"] != "functions":
            found.update(verdict="refused", reason="the graded visit does not function: no gate reads it")
        made.append(found)
    return made


# ---------------------------------------------------------------- a finished deployment
class Bundle:
    """A finished deployment as its files give it: what it froze, its visits, its loops and its manifest."""

    def __init__(self, directory, start, visits, loops, manifest):
        self.directory, self.start, self.visits, self.loops, self.manifest = Path(directory), start, visits, loops, manifest
        self.problems = []

    def ended(self):
        """The visits that are in a count: every one that was not interrupted."""
        return [item for item in self.visits if item["state"] == "ended"]

    def entry(self, name):
        return next(entry for entry in self.start["scenarios"]["list"] if entry["name"] == name)


def bundle_problems(bundle, known_models=None):
    """Why the files of a deployment are not one bundle that a gate may read. An empty list: nothing.

    Inconsistent run IDs: a manifest or a visit that names another deployment, or a visit whose
    records name another run than the deployment. Unknown model: a model entry that is not
    registered, or a visit that was scored by another artifact than the deployment froze.
    Missing control: a graded visit whose gates were graded without a functioning visit of each
    of its controls in the same loop. Two visits in one directory, and a visit of a scenario
    the list does not hold.
    """
    start, found = bundle.start, []
    if bundle.manifest is not None and (bundle.manifest.get("schema") != MANIFEST_SCHEMA
                                        or bundle.manifest.get("run_id") != start["run_id"]):
        found.append(f"inconsistent run IDs: the manifest names the deployment {bundle.manifest.get('run_id')!r} and "
                     f"the directory holds {start['run_id']!r}")
    names = {entry["name"]: entry for entry in start["scenarios"]["list"]}
    model = (start.get("prepared") or {}).get("model") or {}
    if known_models is not None and model.get("entry") not in known_models:
        found.append(f"unknown model: the deployment names the model {model.get('entry')!r}, and the registry holds "
                     + ", ".join(sorted(known_models)))
    places = set()
    for item in bundle.visits:
        if item.get("schema") != VISIT_SCHEMA or item.get("deployment") != start["run_id"]:
            found.append(f"inconsistent run IDs: the visit {item.get('visit')!r} names the deployment "
                         f"{item.get('deployment')!r} and the directory holds {start['run_id']!r}")
            continue
        if item["scenario"] not in names:
            found.append(f"the visit {item['visit']} is of a scenario the list does not hold")
        if item["directory"] in places:
            found.append(f"two visits share the directory {item['directory']}")
        places.add(item["directory"])
        if item["state"] != "ended":
            continue
        if item.get("run_id") is not None and item["run_id"] != start["run_id"]:
            found.append(f"inconsistent run IDs: the records of the visit {item['visit']} name the run "
                         f"{item['run_id']!r} and the deployment is {start['run_id']!r}")
        if item.get("artifact_sha256") is not None and item["artifact_sha256"] != model.get("artifact_sha256"):
            found.append(f"unknown model: the visit {item['visit']} was scored by the artifact "
                         f"{str(item['artifact_sha256'])[:16]}, and the deployment froze "
                         f"{str(model.get('artifact_sha256'))[:16]}")
    listed = [entry for entry in start["scenarios"]["list"] if entry["name"] in names]
    for loop in sorted({item["loop"] for item in bundle.visits if "loop" in item}):
        mine = [item for item in bundle.visits if item.get("loop") == loop and item.get("state") == "ended"
                and item.get("scenario") in names]
        for gate in loop_gates(mine, listed):
            if gate["graded"] and gate["verdict"] == "refused" and str(gate["reason"]).startswith("missing control"):
                found.append(f"{gate['reason']}: the gates of {gate['visit']} are read beside "
                             + ", ".join(gate["controls"]))
    return found


def open_bundle(directory, known_models=None, strict=True):
    """Read a deployment directory as one bundle. Raises DeploymentError for a directory that holds none.

    With strict, the first problem of bundle_problems() is raised as well: a missing control, an
    unknown model and inconsistent run IDs are refused. Without it the problems are listed in
    the bundle, so that a report can show a deployment that went wrong. A deployment that did
    not end by itself has no manifest and is read without one.
    """
    directory = Path(directory)
    try:
        start = json.loads((directory / START_FILE).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DeploymentError(f"{directory} holds no deployment: {error}") from None
    if not isinstance(start, dict) or start.get("schema") != SCHEMA:
        raise DeploymentError(f"{directory / START_FILE} is no {SCHEMA} object")
    check_scenarios(start["scenarios"])
    check_operation(start["operation"])
    if sha256_of(start["scenarios"]) != start["scenarios_sha256"]:
        raise DeploymentError("the list of scenarios does not have the hash the deployment froze")
    visits = lines_of(directory / VISITS_FILE) if (directory / VISITS_FILE).is_file() else []
    loops = lines_of(directory / LOOPS_FILE) if (directory / LOOPS_FILE).is_file() else []
    manifest = None
    if (directory / MANIFEST_FILE).is_file():
        try:
            manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="ascii"))
        except ValueError as error:
            raise DeploymentError(f"{directory / MANIFEST_FILE} is no JSON object: {error}") from None
    bundle = Bundle(directory, start, visits, loops, manifest)
    bundle.problems = bundle_problems(bundle, known_models)
    if strict and bundle.problems:
        raise DeploymentError(bundle.problems[0])
    return bundle


def replay_problems(bundle, reduce, visits=None):
    """Reduce the visits of a finished deployment again and say what differs from what it archived.

    reduce(bundle, visit) returns the scorecard of one visit from its raw files, without
    hardware. The scorecard of a replay must have the hash and the flat counts of the archived
    one. A visit whose raw records were removed by the declared retention keeps its scorecard
    and is not reduced again. Returns {"replayed", "pruned", "problems"}.
    """
    replayed, pruned, problems = [], [], []
    for item in bundle.ended():
        if visits and item["visit"] not in visits:
            continue
        if item["scorecard_sha256"] is None:
            continue
        place = bundle.directory / item["directory"]
        if item.get("retention") or (place / REMOVED_FILE).is_file():
            pruned.append(item["visit"])
            continue
        try:
            card = reduce(bundle, item)
        except Exception as error:  # a reader, a reduction or a missing file: each is a problem of the visit
            problems.append(f"{item['visit']}: {type(error).__name__}: {error}")
            continue
        replayed.append(item["visit"])
        if card.get("counts") != item["counts"]:
            names = sorted(name for name in set(card.get("counts") or {}) | set(item["counts"] or {})
                           if (card.get("counts") or {}).get(name) != (item["counts"] or {}).get(name))
            problems.append(f"{item['visit']}: the replay counts {names[0]} otherwise: "
                            f"{(card.get('counts') or {}).get(names[0])} against {(item['counts'] or {}).get(names[0])}")
        elif sha256_of(card) != item["scorecard_sha256"]:
            problems.append(f"{item['visit']}: the scorecard of the replay has the hash {sha256_of(card)[:16]}, and the "
                            f"deployment archived {item['scorecard_sha256'][:16]}")
    return {"replayed": replayed, "pruned": pruned, "problems": problems}


# ---------------------------------------------------------------- what a report shows
def figures_of(card):
    """The figures of one scorecard that a report shows, as plain numbers: nothing here is a grade."""
    made = {"arm": card["arm"], "acquisition": card["acquisition"], "levels_status": card["levels"]["status"],
            "jobs": None, "blocks": None, "service_us": None, "cold_start_us": None, "observations": {}, "sensing": {}}
    radio = card["radio"]
    if radio is not None:
        jobs = radio["jobs"]
        made["jobs"] = dict(jobs["states"], offered=jobs["offered"], released=jobs["released"],
                            allowance_us=radio["allowance_us"])
        backend = radio["backends"].get("cuda") or next(iter(radio["backends"].values()))
        made["blocks"] = dict(backend["outcomes"], scheduled=backend["scheduled"], resident=backend["resident"],
                              bytes_checked=backend["bytes_checked"], bytes_matched=backend["bytes_matched"],
                              correctness_failures=backend["correctness_failures"])
        service = backend["service"]
        made["service_us"] = {key: service[f"{key}_us"] for key in ("p50", "p95", "p99", "max")}
        made["service_us"]["count"] = service["count"]
        cold = (card["cold_start"] or {}).get("by_decode") or {}
        first = next(iter(cold.values()), None)
        made["cold_start_us"] = None if not first else first[0]["p50_us"]
    for stream, account in card["observations"].items():
        made["observations"][stream] = {"eligible": account["eligible"], "published": account["ended"].get("published"),
                                        "dropped": account["ended"].get("dropped"), "balanced": account["balanced"]}
    for branch, sensing in card["sensing"].items():
        whole, edge = sensing["latency"]["first_sample_to_decision"], sensing["latency"]["sensor_boundary"]
        found = {"windows": sensing["windows"]["eligible"], "states": dict(sensing["windows"]["states"]),
                 "in_band": sensing["band"]["in_band"], "deadline_us": sensing["deadline"]["us"],
                 "latency_us": {"count": whole["count"], "p50": whole["p50_us"], "p99": whole["p99_us"],
                                "max": whole["max_us"]},
                 "boundary_us": {"count": edge["count"], "p50": edge["p50_us"], "p99": edge["p99_us"]},
                 "presence": None, "position_mean_m": sensing["position"]["raw"]["mean_m"]}
        if sensing["labeled"]:
            found["presence"] = {}
            for scope in ("windows", "episodes"):
                sides = sensing["presence"][scope]
                found["presence"][scope] = {
                    "timely_presence": [sides["target_present"]["timely_presence"]["numerator"],
                                        sides["target_present"]["timely_presence"]["denominator"]],
                    "false_alert": [sides["target_absent"]["false_alert"]["numerator"],
                                    sides["target_absent"]["false_alert"]["denominator"]],
                    "false_alert_bounds": [sides["band"]["target_absent"]["positive"]["at_least"],
                                           sides["band"]["target_absent"]["positive"]["at_most"]]}
        made["sensing"][branch] = found
    return made


def _us(value):
    return "none" if value is None else f"{value:.1f}"


def said_of(figures):
    """One line for one visit, from its figures: counts with their denominators, and medians that are recorded."""
    parts = []
    jobs, blocks = figures["jobs"], figures["blocks"]
    if jobs is not None:
        parts.append(f"{jobs['within_allowance']} of {jobs['offered']} jobs within {jobs['allowance_us']} us "
                     f"({figures['levels_status']}), {jobs['skipped']} skipped")
        parts.append(f"{blocks['decoded']} of {blocks['scheduled']} blocks decoded to their original bytes, PUSCH "
                     f"service {_us(figures['service_us']['p50'])} / {_us(figures['service_us']['p99'])} us")
    for stream, account in figures["observations"].items():
        parts.append(f"{stream} {account['published']} of {account['eligible']} published, {account['dropped']} dropped")
    for branch, sensing in figures["sensing"].items():
        states = sensing["states"]
        text = (f"{branch}: {sensing['windows']} windows, {states['timely']} timely, {states['late']} late, "
                f"{states['dropped']} dropped, {states['invalid']} invalid, {states['missing']} missing")
        if sensing["latency_us"]["count"]:
            text += (f", first sample to decision {_us(sensing['latency_us']['p50'])} / "
                     f"{_us(sensing['latency_us']['p99'])} us")
        if sensing["presence"] is not None:
            by = sensing["presence"]["windows"]
            text += (f", timely presence {by['timely_presence'][0]} of {by['timely_presence'][1]}, false alerts "
                     f"{by['false_alert'][0]} of {by['false_alert'][1]}")
        parts.append(text)
    return "; ".join(parts) or "nothing was reduced"


def report_lines(bundle):
    """The terminal report of a deployment, from its files alone: what ran, what each visit was, and what is open."""
    start, manifest = bundle.start, bundle.manifest
    prepared = start.get("prepared") or {}
    ended, lines = bundle.ended(), []
    lines.append(f"Deployment {start['run_id']}: operation {start['operation']}, {len(start['visited'])} scenario(s) per "
                 f"loop ({', '.join(start['visited'])}), list {start['scenarios_sha256'][:16]} "
                 f"({start['scenarios']['status']}), service levels {start['levels_status']}"
                 + (", a rehearsal on doubles" if prepared.get("rehearsal") else ""))
    if manifest is None:
        lines.append(f"No manifest: the deployment did not end by itself. {len(ended)} visit(s) ended and are listed.")
    else:
        loops, moved = manifest["loops"], manifest["transitions"]
        lines.append(f"Ended: {manifest['ended_because']}. {loops['complete']} complete loop(s), {loops['warmup']} of "
                     f"them warm-up, {len(loops['graded'])} graded, {loops['wraps']} wrap(s) from the last scenario to "
                     f"the first. {manifest['visits']['counted']} visit(s) counted: {manifest['visits']['functions']} "
                     f"function, {manifest['visits']['fails']} fail; {manifest['visits']['interrupted']} interrupted and "
                     f"in no count. Exit status {manifest['exit_status']}.")
        if moved["count"]:
            lines.append(f"Transitions, last release of a visit to the first release of the next: {moved['count']}, "
                         f"largest {moved['largest_ms'] / 1000.0:.1f} s"
                         + ("" if moved["largest_wrap_ms"] is None else
                            f", largest across a wrap {moved['largest_wrap_ms'] / 1000.0:.1f} s")
                         + f", against {moved['bound_ms'] / 1000.0:.0f} s ({moved['status']}): "
                         f"{moved['beyond_the_bound']} beyond it. Visits beyond {manifest['durations']['bound_s']:g} s "
                         f"({manifest['durations']['status']}): {manifest['durations']['beyond_the_bound']}.")
        removals = manifest["retention"]["removals"]
        if removals:
            lines.append(f"Retention: the raw records of {len(removals)} visit(s) of the loops "
                         f"{', '.join(str(loop) for loop in manifest['retention']['pruned_loops'])} were removed, "
                         f"{sum(item.get('bytes', 0) for item in removals)} bytes; each keeps its rows, its scorecard and "
                         "the hashes of what was removed.")
    lines.append("")
    lines.append("Visits")
    for item in bundle.visits:
        mark = " [warm-up]" if item["warmup"] else " [graded loop]" if item["graded_loop"] else ""
        if item["state"] != "ended":
            lines.append(f"  {item['visit']}{mark}: interrupted, in no count")
            continue
        lines.append(f"  {item['visit']}{mark}: {item['verdict']}"
                     + ("" if item["first_failed"] is None else f", first failed check {item['first_failed']}: "
                        f"{str(item.get('detail'))[:400]}")
                     + ("" if not item.get("said") else f". {item['said']}")
                     + ("" if item.get("transition") is None else
                        f". Transition {item['transition']['ms'] / 1000.0:.1f} s"
                        + (" across a wrap" if item["transition"]["wrap"] else ""))
                     + ("" if not item.get("retention") else ". Raw records removed by the declared retention"))
        gates = item.get("gates")
        if gates:
            lines.append(f"      gates {gates['verdict']}"
                         + ("" if not gates.get("reason") else f" ({gates['reason']})") + ": "
                         + "; ".join(f"{gate['gate']} {gate['numerator']} of {gate['denominator']}"
                                     + ("" if gate["verdict"] == "not_graded" else f" {gate['verdict']}")
                                     for gate in gates["gates"]))
    lines.append("")
    lines.append("Scenarios")
    for entry in [entry for entry in start["scenarios"]["list"] if entry["name"] in start["visited"]]:
        mine = [item for item in ended if item["scenario"] == entry["name"]]
        last = mine[-1] if mine else None
        lines.append(f"  {entry['name']} ({entry['role']}, arm {entry['arm']}): "
                     + ("not visited" if last is None else
                        f"{sum(item['verdict'] == 'functions' for item in mine)} of {len(mine)} visit(s) function"
                        + ("" if last["first_failed"] is None else f"; the last one fails at {last['first_failed']}: "
                           f"{str(last.get('detail'))[:300]}")))
    not_built = sorted({name for item in ended for name in item["not_built"]})
    lines.append("")
    lines.append("Open")
    for name in not_built:
        # The deployment names the sprint that builds the check: a check that is built today was not when an
        # earlier deployment ran, and its report says what that deployment recorded.
        later = (start.get("not_built") or {}).get(name) or BUILT_LATER.get(name) or "a later sprint"
        lines.append(f"  The check {name} is not built ({later}): it is reported as not built and never as "
                     "passed, and it is required when the ticket closes.")
    if start["levels_status"] != "calibrated":
        lines.append(f"  The service levels are {start['levels_status']}: no latency, no detection rate and no gate is "
                     "graded, and no held-out episode was read. Sprint 4.6 calibrates them.")
    for problem in bundle.problems:
        lines.append(f"  Problem of the bundle: {problem}")
    if lines[-1] == "Open":
        lines.append("  Nothing.")
    return lines


# ---------------------------------------------------------------- the profile
def of_profile(profile):
    """What a deployment reads of the experiment profile: (operation, scenarios, bounds, gates), each checked."""
    try:
        operation, scenarios, bounds = profile["operation"], profile["scenarios"], profile["deployment"]
        gates, runs = profile["illustrative_demo_gates"], profile["paired_runs"]
    except (KeyError, TypeError) as error:
        raise DeploymentError(f"the profile names no {error}: a deployment reads operation, scenarios, deployment, "
                              "illustrative_demo_gates and paired_runs of it") from None
    check_operation(operation)
    check_scenarios(scenarios)
    check_bounds(bounds)
    check_gates(gates)
    if runs.get("repetitions") != bounds["graded_loops"]:
        raise DeploymentError("paired_runs.repetitions is the number of graded loops of a deployment: a repetition is "
                              "one loop")
    if scenarios["status"] == "calibrated" and bounds["status"] != "calibrated":
        raise DeploymentError("a calibrated list of scenarios is deployed under calibrated bounds")
    return operation, scenarios, bounds, gates
