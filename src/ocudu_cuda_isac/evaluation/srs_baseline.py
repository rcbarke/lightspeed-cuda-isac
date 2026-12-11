"""The released SRS chain as the baseline, and its checker (implementation index I-08, selector srs_sdk_baseline).

A lean pass of Sprints 6.15 and 6.7. The released chain is the detection of the pinned NVIDIA
Aerial ISAC SDK, run as it was released: in an environment of its own, from its own command,
on a trace that its own writer wrote. Nothing of it is fitted here and no sensing is done in
the adapter. What this module holds is what stands between that chain and a row of family F4:

  ws-srs-baseline/v1      the declared study of the step: the job of I-07 that it reads, the
                          two arms, the settings that the arm at_point may change, the search
                          of its operating point, the search region, the floor of this
                          project's chain and the quick job
  baseline-verify/v1      what proves the environment: the pin, every installed file against
                          it by SHA-256, the versions against the SDK's own pins, its own tests
  baseline-run/v1         one arm at one cell: every command line in full, the effective
                          configuration, the settings that differ from the shipped ones, and
                          for at_point the search with the value it froze
  baseline-decision/v1    one interval of one member: eligible or skipped, and where eligible
                          the alert with its strongest observation inside the search region
  baseline-row/v1         a row of F4: an arm of the baseline or the chain of this project, on
                          the same occasions, interval and search region
  srs-baseline/v1         srs_baseline.json, the record of the step

The order of the step is held here as well: the record of at_point has a hash, the artifact of
this project's chain names it, and the pair checker refuses a chain that names another.

A row grades nothing. The entries are validation entries, the threshold of each arm was frozen
on their negatives, and a detection count of them describes a build and is no result.

Standard library only.
"""

import hashlib
import json
import math
import re

from . import domain_matrix as dm
from . import stage_controls as sc
from . import workshop as ws

INDEX, SELECTOR, TICKETS, FAMILY = "I-08", "srs_sdk_baseline", ("S6.15", "S6.7"), "F4"
SOURCE_INDEX = "I-07"
STUDY_SCHEMA = "ws-srs-baseline/v1"
VERIFY_SCHEMA = "baseline-verify/v1"
RUN_SCHEMA = "baseline-run/v1"
DECISION_SCHEMA = "baseline-decision/v1"
ROW_SCHEMA = "baseline-row/v1"
RECORD_SCHEMA = "srs-baseline/v1"
EXPORT_SCHEMA = "srs-baseline-export/v1"
TRACE_SCHEMA = "srs-baseline-trace/v1"
SDK_RESULTS_SCHEMA = "aerial-isac-detection-results/4"
SDK_NAME = "aerial-isac-sdk"
CHAIN_SDK, CHAIN_PROJECT = ws.EXTERNAL_CHAIN, "project"
ARMS = ("as_shipped", "at_point")
CELL_SHORT = dm.CELL_SHORT
STAGE = "o1_grid"
GROUP = dm.THRESHOLD_GROUP
SPEED_OF_LIGHT_M_S = 299792458.0
HALF_PRECISION = 4.9e-4  # the rounding of half precision for a sample of magnitude 1: 2 ** -11, rounded up
# The settings that the arm at_point may change, by the card of the step: the interval and cfar.pfa.
ALLOWED_CHANGES = ("--cpi-slots", "--snapshot-interval-s", "--pfa")
CONFIG_OF_FLAG = {"--pfa": "cfar.pfa"}
# What names a file of one run. It is no setting of the chain and is never compared.
LOCAL_FLAGS = ("--capture", "--out-dir")
ALIASES = {"-c": "--config", "-o": "--out-dir", "-n": "--network"}
SWITCHES = ("--no-plot", "--print-config", "--no-neural-mti", "--fft-size-power-of-two", "--no-fft-size-power-of-two",
            "--paced")
TWO_VALUES = ("--guard-width", "--guard-extent", "--training-extent", "--grouping-extent")
TOA_SOURCES = ("pin", "zero")
TA_MODES = ("per_slot", "window_median", "none")
STATES = ("decided", "blocked")
ROLES = ("F4", "F3", "oracle", "control", "point")
FAMILIES = ("F4", "F3")
STUDY_FIELDS = ("schema", "index", "selector", "family", "tickets", "records", "job_of", "sdk", "cells", "stated_cell",
                "group", "interval", "windows", "trace", "run", "arms", "points", "controls", "search_region", "chain", "floor",
                "oracle_stage", "probe", "cost", "readings", "note")
ROW_FIELDS = ("schema", "id", "role", "family", "cells", "cell", "set", "group", "chain", "arm", "stage", "reads", "state",
              "reason", "interval", "search_region", "antennas", "occasions", "operating_point", "detection",
              "by_condition", "acquisition", "baseline_record_sha256", "made_of", "label", "graded")
LABEL = "staged, build acceptance on validation entries: nothing is graded"
HEX = dm.HEX
NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
PER_CPI = re.compile(r"per CPI: median ([0-9.]+) ms, p99 ([0-9.]+) ms, max ([0-9.]+) ms, against the shortest snapshot "
                     r"interval, ([0-9.]+) ms")
PYTEST_COUNT = re.compile(r"(\d+) (passed|failed|skipped|error|errors|xfailed|xpassed|deselected|warnings?)")


class BaselineError(ValueError):
    """A record of the baseline is refused, or an arm, a row or a pair of it."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value) and value.isascii()


def _count(value, low=0):
    return type(value) is int and value >= low


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _fields(value, fields, name):
    if not isinstance(value, dict) or sorted(value) != sorted(fields):
        found = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise BaselineError(f"{name} holds the fields {', '.join(sorted(fields))}; found {found}")
    return value


# ---------------------------------------------------------------- the study
def check_study(study):
    """Check a ws-srs-baseline/v1 study and return it. Every refusal is made before anything is launched."""
    _fields(study, STUDY_FIELDS, "the study of the baseline")
    if study["schema"] != STUDY_SCHEMA or study["index"] != INDEX or study["selector"] != SELECTOR \
            or study["family"] != FAMILY or list(study["tickets"]) != list(TICKETS):
        raise BaselineError(f"the study is no {STUDY_SCHEMA} record of {INDEX}, selector {SELECTOR}, family {FAMILY}")
    job_of = _fields(study["job_of"], ("index", "study", "study_sha256", "plan_sha256_16"), "job_of")
    if job_of["index"] != SOURCE_INDEX or not HEX.match(str(job_of["study_sha256"])) \
            or not re.fullmatch("[0-9a-f]{16}", str(job_of["plan_sha256_16"])):
        raise BaselineError(f"job_of names the accepted job of {SOURCE_INDEX} by the hash of its study and the first 16 "
                            "digits of the hash of its plan")
    sdk = _fields(study["sdk"], ("name", "lock", "environment", "export_root", "extra", "constraints", "adapter",
                                 "command", "detect", "realtime", "detection_file", "tests", "tests_expected_to_fail",
                                 "timeout_s", "tests_timeout_s"), "sdk")
    expected = sdk["tests_expected_to_fail"]
    if not isinstance(expected, list) or any(sorted(item) != ["test", "why"] or not _text(item["test"])
                                             or not _text(item["why"]) for item in expected):
        raise BaselineError("sdk.tests_expected_to_fail lists tests of the SDK that the owner declared to fail before a "
                            "run, each with its reason")
    if sdk["name"] != SDK_NAME or any(not _text(sdk[key]) for key in sdk
                                      if key not in ("tests", "tests_expected_to_fail", "timeout_s", "tests_timeout_s")) \
            or not isinstance(sdk["tests"], list) or any(not _text(word) for word in sdk["tests"]) \
            or not _count(sdk["timeout_s"], 1) or not _count(sdk["tests_timeout_s"], 1):
        raise BaselineError(f"sdk names the locked source {SDK_NAME}, its environment, its command and its own tests")
    cells = study["cells"]
    if not isinstance(cells, dict) or not cells or any(name not in CELL_SHORT or sorted(item) != ["set"]
                                                       or not _text(item["set"]) for name, item in cells.items()):
        raise BaselineError("cells maps a cell of the study to its SRS set")
    if study["stated_cell"] not in cells:
        raise BaselineError("the cell whose pair the paper states is one of the cells of the study")
    if study["group"] != GROUP:
        raise BaselineError(f"the baseline is run on the {GROUP} entries: no held-out entry is read before the freeze "
                            "of the protocol (rule 1 of the study)")
    if sorted(study["interval"]) != ["occasions"] or not _count(study["interval"]["occasions"], 2):
        raise BaselineError("interval.occasions is the number of occasions of one interval, at least two")
    windows = study["windows"]
    if not isinstance(windows, list) or not windows:
        raise BaselineError("windows lists the windows of this project's chain")
    for window in windows:
        _fields(window, ("tag", "occasions", "role", "common"), "a window")
        common = window["common"]
        if not NAME.match(str(window["tag"])) or not _count(window["occasions"], 2) or window["role"] not in FAMILIES \
                or study["interval"]["occasions"] % window["occasions"] \
                or (common is not None and (sorted(common) != ["alerts", "of"] or not _count(common["alerts"], 1)
                                            or not _count(common["of"], common["alerts"]))):
            raise BaselineError("a window has a tag, occasions that divide the interval, the family of its row and the "
                                "common target of that family, or none")
    paired = [window for window in windows if window["role"] == FAMILY]
    if len({window["tag"] for window in windows}) != len(windows) or len(paired) != 1 \
            or paired[0]["occasions"] != study["interval"]["occasions"] or paired[0]["common"] is not None:
        raise BaselineError(f"one window is that of {FAMILY}: the interval of the pair, at the target its negatives "
                            "resolve")
    trace = _fields(study["trace"], ("time_of_arrival", "gap_intervals", "rms", "rms_band", "imsi", "rnti", "first_ns",
                                     "round_trip_records"), "trace")
    if trace["time_of_arrival"] not in TOA_SOURCES or not _count(trace["gap_intervals"], 1) \
            or not _number(trace["rms"]) or not trace["rms"] > 0 or not isinstance(trace["rms_band"], list) \
            or len(trace["rms_band"]) != 2 or not trace["rms_band"][0] < trace["rms"] < trace["rms_band"][1] \
            or not re.fullmatch("[0-9]{15}", str(trace["imsi"])) or not _count(trace["rnti"], 1) \
            or trace["rnti"] > 0xFFFF or not _count(trace["first_ns"], 1) or not _count(trace["round_trip_records"], 1):
        raise BaselineError("trace declares the source of the time of arrival (pin or zero), the gap between two "
                            "members in intervals, the root mean square of a sample with its band, the UE of the "
                            "trace and the records of the round trip")
    if sorted(study["run"]) != ["device"] or not _text(study["run"]["device"]):
        raise BaselineError("run.device names the device that the SDK processes on")
    arms = _fields(study["arms"], ARMS, "arms")
    shipped = _fields(arms["as_shipped"], ("flags", "from"), "arms.as_shipped")
    point = _fields(arms["at_point"], ("changes", "search"), "arms.at_point")
    if not isinstance(shipped["flags"], list) or any(not _text(word) for word in shipped["flags"]) \
            or not _text(shipped["from"]):
        raise BaselineError("arms.as_shipped holds the flags of the SDK's own walkthrough and says where they stand")
    settings_of(shipped["flags"])
    changes = point["changes"]
    if not isinstance(changes, list) or not changes or len(set(changes)) != len(changes):
        raise BaselineError("arms.at_point.changes lists the settings that the arm changes")
    for name in changes:
        if name not in ALLOWED_CHANGES:
            raise BaselineError(f"the arm at_point may change {', '.join(ALLOWED_CHANGES)} and no other setting; the "
                                f"study lists {name!r}")
    search = _fields(point["search"], ("log10_low", "log10_high", "bisections", "digits"), "arms.at_point.search")
    if not _number(search["log10_low"]) or not _number(search["log10_high"]) \
            or not search["log10_low"] < search["log10_high"] < 0 or not _count(search["bisections"], 1) \
            or search["bisections"] > 40 or not _count(search["digits"], 2) or search["digits"] > 6:
        raise BaselineError("the search of cfar.pfa declares its bounds as powers of ten below one, its bisections and "
                            "the digits of a value")
    if not isinstance(study["points"], dict) or any(not _text(value) for value in study["points"].values()) \
            or sorted(study["points"]) != ["shipped_file"]:
        raise BaselineError("points holds the described point shipped_file")
    seen = set()
    if not isinstance(study["controls"], list):
        raise BaselineError("controls is a list")
    for control in study["controls"]:
        _fields(control, ("id", "flags", "what"), "a control")
        flags = control["flags"]
        if not NAME.match(str(control["id"])) or control["id"] in seen or control["id"] in ARMS \
                or not isinstance(flags, list) or not flags or any(not _text(word) for word in flags) \
                or not _text(control["what"]):
            raise BaselineError("a control has a name of its own, the flags it adds and what it shows")
        named = settings_of(flags)
        clash = [name for name in named if name in ALLOWED_CHANGES or name in LOCAL_FLAGS or name == "--config"]
        if clash:
            raise BaselineError(f"the control {control['id']} sets {clash[0]}, which an arm or a run sets")
        seen.add(control["id"])
    if sorted(study["search_region"]) != ["delay_bound_ns"] or not _number(study["search_region"]["delay_bound_ns"]) \
            or not study["search_region"]["delay_bound_ns"] > 0:
        raise BaselineError("search_region.delay_bound_ns is a positive path time")
    chain = _fields(study["chain"], ("static", "delay", "doppler", "floor_db", "min_valid_fraction", "budget_of"), "chain")
    if (chain["static"], chain["delay"], chain["doppler"]) != ("window_mean", "ifft", "fft"):
        raise BaselineError("the chain of this project is the delay-Doppler chain in the form that I-06.5 restores: the "
                            "window mean removed, the steps ifft and fft on the occasions of one interval")
    _fields(chain["budget_of"], ("study", "chain"), "chain.budget_of")
    floor = _fields(study["floor"], ("statistic", "group", "value"), "floor")
    if floor["statistic"] != "area_under_curve" or floor["group"] != GROUP or not _number(floor["value"]) \
            or not 0.5 < floor["value"] < 1:
        raise BaselineError("the floor of rule 14 is an area under the curve on the validation entries, above one half")
    if study["oracle_stage"] != ws.TRUTH_STAGE:
        raise BaselineError(f"the oracle row reads {ws.TRUTH_STAGE}, the stored channel")
    probe = _fields(study["probe"], ("entries", "sizes", "min_per_class", "bisections"), "probe")
    if sorted(probe["entries"]) != sorted(ws.OPEN_GROUPS) or any(not _count(value, 2) for value in probe["entries"].values()) \
            or not isinstance(probe["sizes"], list) or len(probe["sizes"]) != 2 \
            or any(not _count(size, 1) for size in probe["sizes"]) or not probe["sizes"][0] < probe["sizes"][1] \
            or probe["sizes"][1] != probe["entries"][GROUP] or not _count(probe["min_per_class"], 1) \
            or not _count(probe["bisections"], 1) or probe["bisections"] > search["bisections"]:
        raise BaselineError("probe declares the entries of the quick job by group, two sizes of a run, the larger of "
                            "which is its validation entries (rule 23 of the testing page), and the bisections of its "
                            "search, at most those of the job")
    bound = _fields(study["cost"], ("approval_above",), "cost")["approval_above"]
    if sorted(bound) != ["bytes", "hours"] or not _number(bound["hours"]) or not _number(bound["bytes"]):
        raise BaselineError("cost.approval_above holds the hours and the bytes above which a job waits for an approval")
    if not isinstance(study["readings"], list) or not study["readings"] or any(not _text(item) for item in study["readings"]):
        raise BaselineError("the study lists the readings of its card that the owner confirms, as text")
    return study


# ---------------------------------------------------------------- physical mapping
def path_time_ns(length_m):
    """The bistatic path time of a path length: 30 m is 100.07 ns."""
    return 1e9 * float(length_m) / SPEED_OF_LIGHT_M_S


def doppler_hz(range_rate_mps, carrier_hz):
    """The Doppler shift of a range rate, which the SDK counts positive for a path that lengthens.

    A lengthening path lowers the received frequency: -1 m/s at 3.5 GHz is +11.67 Hz.
    """
    return -float(range_rate_mps) * float(carrier_hz) / SPEED_OF_LIGHT_M_S


def search_region(pilots, comb_size, scs_hz, bound_ns, occasion_period_s):
    """The search region that both arms of a pair are held to, from the comb of a cell and the declared bound.

    Delay is the bistatic path time from the transmission, as the stored grid holds it: no
    timing reference is removed. The region is the delay bins that this project's view keeps,
    bin 0 to the last bin at or below the bound, each with half a resolution cell on either
    side. Doppler is the unambiguous span of the occasions. Both chains remove zero Doppler.
    """
    resolution_ns = 1e9 / (pilots * comb_size * scs_hz)
    bins = int(math.floor(bound_ns / resolution_ns)) + 1
    half_hz = 0.5 / occasion_period_s
    return {"delay_bins": bins, "delay_resolution_ns": resolution_ns, "delay_bound_ns": float(bound_ns),
            "delay_ns": [-0.5 * resolution_ns, (bins - 0.5) * resolution_ns], "doppler_hz": [-half_hz, half_hz],
            "delay_reference": "the bistatic path time from the transmission, as the stored grid holds it",
            "zero_doppler": "removed by both chains: the window mean here, the zero-Doppler band of the SDK there"}


def inside(observation, region):
    low, high = region["delay_ns"]
    return low <= observation["path_time_ns"] < high \
        and region["doppler_hz"][0] <= observation["doppler_hz"] <= region["doppler_hz"][1]


def timing_reference_ns(toa_ns, mode, max_abs_us):
    """The time that the SDK's own timing correction took out of the delay axis of one interval.

    toa_ns holds the time of arrival that each record of the interval carries. per_slot removes
    the value of each record and window_median their median, where it lies within max_abs_us;
    the reference of the interval is the median of what was removed. An observation of the SDK
    lies at its path length over c plus this reference on the scale of the stored grid.
    """
    if mode not in TA_MODES:
        raise BaselineError(f"the results name the timing mode {mode!r}, which this step does not map")
    values = sorted(float(value) for value in toa_ns)
    if mode == "none" or not values:
        return 0.0
    middle = values[len(values) // 2] if len(values) % 2 else 0.5 * (values[len(values) // 2 - 1] + values[len(values) // 2])
    bound = 1000.0 * max_abs_us
    if mode == "window_median":
        return middle if abs(middle) <= bound else 0.0
    applied = [value for value in values if abs(value) <= bound]
    if not applied:
        return 0.0
    return applied[len(applied) // 2] if len(applied) % 2 else 0.5 * (applied[len(applied) // 2 - 1] + applied[len(applied) // 2])


def observation_of(raw, carrier_hz, reference_ns=0.0):
    """One observation of the SDK on the axes of the study. Nothing is estimated: two units are changed."""
    try:
        length, rate, strength = raw["range_m"], raw["velocity_mps"], raw["snr"]
    except (KeyError, TypeError):
        raise BaselineError("an observation of the SDK holds range_m, velocity_mps and snr") from None
    if not all(_number(value) for value in (length, rate, strength)):
        raise BaselineError("an observation of the SDK holds a path length, a range rate or a strength that is no "
                            "finite number")
    return {"path_time_ns": path_time_ns(length) + float(reference_ns), "doppler_hz": doppler_hz(rate, carrier_hz),
            "snr": float(strength), "range_m": float(length), "velocity_mps": float(rate)}


def decide(observations, region):
    """The decision of one interval: an alert where an observation lies inside the search region.

    Two observations inside the region and one outside are one alert, and it carries the
    stronger of the two. An observation outside the region is counted and decides nothing.
    """
    within = [item for item in observations if inside(item, region)]
    strongest = max(within, key=lambda item: (item["snr"], -item["path_time_ns"])) if within else None
    return {"alert": bool(within), "observations": len(observations), "inside": len(within),
            "outside": len(observations) - len(within), "strongest": strongest}


def import_results(results, members, occasions, region, carrier_hz, toa_ns=None):
    """The results document of one run of the SDK as decisions, one for each member of its trace.

    members are the members of the trace in its order, each with its member number, and toa_ns
    the times of arrival of the records of each member. A member holds one interval of
    occasions records. An interval that the SDK skipped is ineligible: it is no miss and no
    quiet interval, and it stays in the denominator of its label as skipped.
    """
    if not isinstance(results, dict) or results.get("schema") != SDK_RESULTS_SCHEMA:
        raise BaselineError(f"the results are no {SDK_RESULTS_SCHEMA} document: a results document of another version "
                            "is mapped by a step that read it")
    links = results.get("links")
    if not isinstance(links, list) or len(links) != 1:
        raise BaselineError("the results hold one link: the trace of this step holds one UE")
    link = links[0]
    try:
        source, snapshots = link["source"], link["snapshots"]
        timing = source["corrections"]["timing_advance"]
        mode, bound = timing["mode"], timing["max_abs_us"]
        if source["n_slots"] != occasions:
            raise BaselineError(f"the SDK formed intervals of {source['n_slots']} records, and a member holds "
                                f"{occasions}")
        seen = {}
        for snapshot in snapshots:
            first, stop = snapshot["records"]
            if first % occasions or stop - first != occasions:
                raise BaselineError(f"an interval of the SDK spans the records {first} to {stop}, which are not the "
                                    "records of one member")
            if first // occasions in seen:
                raise BaselineError(f"the SDK decided twice on the member {first // occasions}")
            seen[first // occasions] = snapshot
        unknown = sorted(set(seen) - {item["member"] for item in members})
        if unknown:
            raise BaselineError(f"the SDK decided on the member {unknown[0]}, which the trace does not hold")
        decisions = []
        for item in members:
            made = {"schema": DECISION_SCHEMA, "member": item["member"], "episode_id": item["episode_id"],
                    "case": item["case"], "label": item["label"]}
            snapshot = seen.get(item["member"])
            if snapshot is None:
                made.update(eligible=False, alert=None, observations=0, inside=0, outside=0, strongest=None,
                            reason="the SDK formed no uniformly sampled interval on the records of this member")
            else:
                reference = timing_reference_ns((toa_ns or {}).get(item["member"], ()), mode, bound)
                found = [observation_of(raw, carrier_hz, reference) for raw in snapshot["observations"]]
                made.update(eligible=True, reason=None, timing_reference_ns=reference,
                            direct_path_ns=path_time_ns(snapshot["los_range_m"]) + reference, **decide(found, region))
            decisions.append(made)
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, BaselineError):
            raise
        raise BaselineError(f"the results of the SDK are incomplete: {error!r}") from None
    return decisions


def counts_of(decisions):
    """The decisions of one arm by label, with every denominator: skipped intervals are counted and decide nothing."""
    made = {"target_present": {"of": 0, "eligible": 0, "skipped": 0, "detected": 0, "missed": 0},
            "target_absent": {"of": 0, "eligible": 0, "skipped": 0, "alerts": 0, "quiet": 0}}
    for item in decisions:
        tally = made["target_present" if item["label"] else "target_absent"]
        tally["of"] += 1
        if not item["eligible"]:
            tally["skipped"] += 1
            continue
        tally["eligible"] += 1
        if item["label"]:
            tally["detected" if item["alert"] else "missed"] += 1
        else:
            tally["alerts" if item["alert"] else "quiet"] += 1
    return made


# ---------------------------------------------------------------- command lines and settings
def settings_of(arguments):
    """The settings that the arguments of a command of the SDK name: {flag: value}. A short flag reads as its long one."""
    made, index = {}, 0
    arguments = [str(word) for word in arguments]
    while index < len(arguments):
        word = ALIASES.get(arguments[index], arguments[index])
        if not word.startswith("--"):
            raise BaselineError(f"the argument {word!r} follows no flag: a command of the SDK is named setting by setting")
        count = 0 if word in SWITCHES else 2 if word in TWO_VALUES else 1
        values = arguments[index + 1:index + 1 + count]
        if len(values) != count or word in made:
            raise BaselineError(f"the flag {word} lacks a value or is named twice")
        made[word] = True if count == 0 else values[0] if count == 1 else list(values)
        index += 1 + count
    return made


def changed_settings(shipped, point):
    """Every setting in which the arguments of two arms differ, with both values. What names a file of a run is left out."""
    first, second = settings_of(shipped), settings_of(point)
    return [{"setting": name, "as_shipped": first.get(name), "at_point": second.get(name)}
            for name in sorted(set(first) | set(second)) if name not in LOCAL_FLAGS and first.get(name) != second.get(name)]


def check_changed(changed, listed):
    """Refuse a changed setting that the arm at_point does not list."""
    for item in changed:
        if item["setting"] not in listed:
            raise BaselineError(f"the arm at_point changes the setting {item['setting']}, {item['as_shipped']!r} as "
                                f"shipped and {item['at_point']!r} here, and does not list it: it lists "
                                + ", ".join(listed))
    return changed


def flatten(value, prefix=""):
    """A configuration as {dotted key: value}."""
    if not isinstance(value, dict):
        return {prefix: value}
    made = {}
    for key, item in value.items():
        made.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    return made


def config_changes(shipped, point, listed, local=("output.dir",)):
    """The keys in which two effective configurations of the SDK differ. Refused where a key is not one a listed flag sets."""
    first, second = flatten(shipped), flatten(point)
    allowed = {CONFIG_OF_FLAG[name] for name in listed if name in CONFIG_OF_FLAG}
    changed = [{"key": key, "as_shipped": first.get(key), "at_point": second.get(key)}
               for key in sorted(set(first) | set(second)) if key not in local and first.get(key) != second.get(key)]
    for item in changed:
        if item["key"] not in allowed:
            raise BaselineError(f"the effective configuration of at_point differs from the shipped one in {item['key']}, "
                                f"{item['as_shipped']!r} and {item['at_point']!r}, which no listed setting changes")
    return changed


def pfa_text(log10, digits):
    """A value of cfar.pfa as a command line carries it: digits significant digits."""
    return f"{10.0 ** log10:.{digits - 1}e}"


def search_pfa(evaluate, shipped, search, allowed):
    """The value of cfar.pfa at which the rule of the operating point is met, by the declared search.

    evaluate(text) runs the SDK's command on the validation negatives with that value and
    returns the alerts among them: every step is one run, and no value is run twice. The search
    starts at the shipped value. Where that meets the rule it looks upward, to the largest value
    that still lets at most allowed negatives through, and otherwise downward. Between a value
    that meets the rule and one that does not it bisects in the exponent. The value it freezes
    is the largest value it ran that meets the rule. No positive is read.
    """
    low, high, digits = search["log10_low"], search["log10_high"], search["digits"]
    start = math.log10(shipped)
    if not low <= start <= high:
        raise BaselineError(f"the shipped value of cfar.pfa, {shipped:g}, lies outside the bounds of the search")
    steps = []

    def run(log10, why):
        text = pfa_text(log10, digits)
        for step in steps:
            if step["pfa"] == text:
                return step
        alerts = evaluate(text)
        if not _count(alerts):
            raise BaselineError(f"the run at cfar.pfa {text} gave no count of alerts")
        steps.append({"step": len(steps), "pfa": text, "log10": math.log10(float(text)), "alerts": alerts,
                      "meets": alerts <= allowed, "why": why})
        return steps[-1]

    first = run(start, "the value of the shipped detection file")
    bound = None
    if first["meets"]:
        meets, fails = first, run(high, "the upper bound of the search")
        if fails["meets"]:
            meets, fails, bound = fails, None, "upper"
    else:
        fails, meets = first, run(low, "the lower bound of the search")
        if not meets["meets"]:
            meets, bound = None, "lower"
    if meets is not None and fails is not None:
        for _ in range(search["bisections"]):
            middle = run(0.5 * (meets["log10"] + fails["log10"]), "bisection in the exponent")
            if middle is meets or middle is fails:
                break
            if middle["meets"]:
                meets = middle
            else:
                fails = middle
    met = [step for step in steps if step["meets"]]
    chosen = max(met, key=lambda step: step["log10"]) if met else None
    ordered = sorted(steps, key=lambda step: step["log10"])
    return {"allowed": allowed, "steps": steps, "runs": len(steps), "met": chosen is not None,
            "pfa": chosen["pfa"] if chosen else None, "alerts": chosen["alerts"] if chosen else None,
            "at_bound": bound, "monotone": all(a["alerts"] <= b["alerts"] for a, b in zip(ordered, ordered[1:])),
            "rule": "the largest value of cfar.pfa among the runs of the search at which at most allowed validation "
                    "negatives alert; a positive is never read"}


def parse_per_cpi(text):
    """The time of an interval as the SDK's real-time replay states it, or None where its line is absent."""
    found = PER_CPI.search(text or "")
    if not found:
        return None
    return {"median_ms": float(found.group(1)), "p99_ms": float(found.group(2)), "max_ms": float(found.group(3)),
            "snapshot_interval_ms": float(found.group(4))}


def parse_pytest(text):
    """The counts of the last summary line of a pytest run: {"passed": n, "failed": m, ...}."""
    lines = [line for line in (text or "").splitlines() if PYTEST_COUNT.search(line) and " in " in line]
    if not lines:
        return None
    made = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for count, name in PYTEST_COUNT.findall(lines[-1]):
        name = "errors" if name.startswith("error") else name
        if name in made:
            made[name] = int(count)
    made["summary"] = lines[-1].strip(" =")
    return made


# ---------------------------------------------------------------- the environment against the pin
def compare_files(pinned, installed):
    """Two listings {relative path: sha256}: the files of the pin and the files that the environment imports."""
    both = set(pinned) & set(installed)
    return {"compared": len(both), "differing": sorted(name for name in both if pinned[name] != installed[name]),
            "missing": sorted(set(pinned) - set(installed)), "extra": sorted(set(installed) - set(pinned))}


def check_files(found, what="the environment of the SDK"):
    """Refuse an installed file that differs from the pin, one that the pin lacks and one that is missing."""
    for key, text in (("differing", "differs from the file of the pin by at least one byte"),
                      ("missing", "is a file of the pin and is not installed"),
                      ("extra", "is installed and is no file of the pin")):
        if found[key]:
            raise BaselineError(f"{what}: {found[key][0]} {text}" + (f", and {len(found[key]) - 1} more" if len(found[key]) > 1
                                                                   else ""))
    if not found["compared"]:
        raise BaselineError(f"{what}: no installed file was compared with the pin")
    return found


def check_verify(record, commit=None):
    """Refuse a baseline-verify/v1 record that does not prove the environment. Returns the record."""
    if not isinstance(record, dict) or record.get("schema") != VERIFY_SCHEMA:
        raise BaselineError(f"the environment of the SDK has no {VERIFY_SCHEMA} record")
    try:
        if commit is not None and record["sdk"]["commit"] != commit:
            raise BaselineError(f"the environment was verified against the commit {record['sdk']['commit'][:12]}, and the "
                                f"lock names {commit[:12]}")
        if record["pins"]["status"] != 0:
            raise BaselineError(f"the pin of the SDK did not verify: {record['pins']['line']}")
        check_files(record["files"])
        check_files(record["export"], "the export of the pinned commit")
        if record["requirements"]["differing"]:
            name = record["requirements"]["differing"][0]
            raise BaselineError(f"the environment holds {name['name']} {name['installed']}, and the SDK pins "
                                f"{name['pinned']}")
        tests = record["tests"]
        if tests["status"] not in (0, 1) or tests["errors"] or not tests["passed"] or tests["undeclared"] \
                or len(tests["failures"]) != tests["failed"] or (tests["status"] == 0) != (tests["failed"] == 0):
            first = f": {tests['undeclared'][0]}" if tests["undeclared"] else ""
            raise BaselineError(f"the SDK's own tests did not pass in its environment: {tests['summary']}{first}. A test "
                                "that the study does not declare to fail fails the proof")
        if record["passed"] is not True:
            raise BaselineError("the record of the environment does not say that it passed")
    except (KeyError, TypeError) as error:
        raise BaselineError(f"the record of the environment is incomplete: {error!r}") from None
    return record


# ---------------------------------------------------------------- rows
def row_id(cell, chain, arm=None, role="F4", name=None):
    short = CELL_SHORT[cell]
    if role == "F3":
        return f"f3-{short}-srs"
    if role == "oracle":
        return f"x-{short}-project-oracle-{name}"
    if role in ("control", "point"):
        return f"x-{short}-sdk-{name}"
    return f"f4-{short}-project" if chain == CHAIN_PROJECT else f"f4-{short}-sdk-{arm}"


def check_row(row):
    """Check one baseline-row/v1 row and return it."""
    _fields(row, ROW_FIELDS, "a row of the baseline")
    where = f"the row {row.get('id')!r}"
    if row["schema"] != ROW_SCHEMA or row["role"] not in ROLES or row["chain"] not in (CHAIN_SDK, CHAIN_PROJECT) \
            or row["cell"] not in CELL_SHORT or row["group"] != GROUP or row["state"] not in STATES \
            or row["graded"] is not False or row["label"] != LABEL or row["family"] not in FAMILIES \
            or (row["role"] in FAMILIES and row["role"] != row["family"]):
        raise BaselineError(f"{where} is no {ROW_SCHEMA} row of {' or '.join(FAMILIES)} on {GROUP} entries that grades "
                            "nothing")
    if (row["chain"] == CHAIN_SDK) != (row["arm"] is not None) or (row["role"] == "F4" and row["chain"] == CHAIN_SDK
                                                                    and row["arm"] not in ARMS):
        raise BaselineError(f"{where}: a row of the SDK names its arm, and a row of this project names none")
    if not HEX.match(str(row["baseline_record_sha256"])):
        raise BaselineError(f"{where} names no record of the baseline: the arm at_point is frozen and hashed before "
                            "any row is formed")
    if row["state"] == "blocked":
        if not _text(row["reason"]) or row["detection"] is not None:
            raise BaselineError(f"{where} is blocked: it states the reason that a run showed and no detection")
        return row
    if row["reason"] is not None:
        raise BaselineError(f"{where} is decided and holds a reason")
    try:
        interval, region, point, found = row["interval"], row["search_region"], row["operating_point"], row["detection"]
        if not _count(interval["occasions"], 2) or not _number(interval["period_ms"]) \
                or not _number(interval["duration_ms"]) or len(region["delay_ns"]) != 2 or len(region["doppler_hz"]) != 2 \
                or not _count(row["antennas"], 1) or not HEX.match(str(row["occasions"]["sha256"])) \
                or not _count(row["occasions"]["members"], 1):
            raise BaselineError(f"{where} does not state its interval, its search region, its antennas and its occasions")
        if point["group"] != GROUP or not _count(point["negatives"], 1) or not _count(point["allowed"]) \
                or not isinstance(point["met"], bool):
            raise BaselineError(f"{where}: the operating point is a count of alerts allowed among {GROUP} negatives")
        for label, keys in (("target_present", ("detected", "missed")), ("target_absent", ("alerts", "quiet"))):
            tally = found[label]
            if any(not _count(tally[key]) for key in ("of", "eligible", "skipped") + keys) \
                    or tally["eligible"] + tally["skipped"] != tally["of"] or tally[keys[0]] + tally[keys[1]] != tally["eligible"]:
                raise BaselineError(f"{where}: the counts of {label} do not add up to their denominators")
        if point["met"] and found["target_absent"]["alerts"] > point["allowed"]:
            raise BaselineError(f"{where} says that its operating point is met with {found['target_absent']['alerts']} "
                                f"alerts where {point['allowed']} are allowed")
    except (KeyError, TypeError) as error:
        raise BaselineError(f"{where} is incomplete: {error!r}") from None
    return row


def _same(first, second, key, parts, what):
    for part in parts:
        if first[key][part] != second[key][part]:
            raise BaselineError(f"the arms {first['id']} and {second['id']} differ in {what}: {part} is "
                                f"{first[key][part]!r} and {second[key][part]!r}. A pair of {FAMILY} varies the chain alone")


def check_pair(baseline, project):
    """Refuse a pairing of an arm of the baseline with the chain of this project that varies more than the chain.

    Refused: a blocked arm, arms that differ in interval, in search region, in occasions, in
    antennas or in the rule of the operating point, a chain that was fitted for another record
    of the baseline than the one the arm holds, and an arm that changed a setting it does not list.
    """
    check_row(baseline)
    check_row(project)
    if baseline["chain"] != CHAIN_SDK or project["chain"] != CHAIN_PROJECT or baseline["role"] != "F4" \
            or project["role"] != "F4":
        raise BaselineError(f"a pair of {FAMILY} holds an arm of the baseline and the chain of this project")
    for row in (baseline, project):
        if row["state"] != "decided":
            raise BaselineError(f"the row {row['id']} is blocked and is the arm of no pair: {row['reason']}")
    for key in ("cell", "set", "group", "stage", "antennas"):
        if baseline[key] != project[key]:
            raise BaselineError(f"the arms {baseline['id']} and {project['id']} differ in {key}: {baseline[key]!r} and "
                                f"{project[key]!r}")
    _same(baseline, project, "interval", ("occasions", "period_ms", "duration_ms"), "interval")
    _same(baseline, project, "search_region", ("delay_ns", "doppler_hz"), "search region")
    _same(baseline, project, "occasions", ("sha256", "members"), "the occasions they read")
    _same(baseline, project, "operating_point", ("group", "negatives", "allowed"), "the rule of the operating point")
    if project["baseline_record_sha256"] != baseline["baseline_record_sha256"]:
        raise BaselineError(f"the chain of {project['id']} names the record {project['baseline_record_sha256'][:16]} of "
                            f"the baseline, and the arm {baseline['id']} is of the record "
                            f"{baseline['baseline_record_sha256'][:16]}: the chain is fitted after the arm it is paired "
                            "with is frozen, and for no other")
    made = baseline["made_of"]
    check_changed(made["changed"], made["listed"])
    if not baseline["operating_point"]["met"]:
        raise BaselineError(f"the arm {baseline['id']} does not meet the rule of the operating point and is paired with "
                            "no chain")
    return {"family": FAMILY, "varies": ["chain"], "first": baseline["id"], "second": project["id"],
            "cell": baseline["cell"], "interval": baseline["interval"], "search_region": baseline["search_region"],
            "occasions": baseline["occasions"], "operating_point": {key: baseline["operating_point"][key]
                                                                    for key in ("group", "negatives", "allowed")}}


def pair_table(first, second):
    """The members that both arms decided on, by what each decided: exact counts and no statistic.

    first and second map a member key to (eligible, alert). A member that either arm did not
    decide on is in no cell of the table and is counted as not compared.
    """
    made = {"both": 0, "first_only": 0, "second_only": 0, "neither": 0, "not_compared": 0}
    for key in sorted(set(first) | set(second)):
        a, b = first.get(key), second.get(key)
        if a is None or b is None or not a[0] or not b[0]:
            made["not_compared"] += 1
        else:
            made["both" if a[1] and b[1] else "first_only" if a[1] else "second_only" if b[1] else "neither"] += 1
    return made


def floor_of(area, floor):
    """What rule 14 says of an area under the curve: {"value", "floor", "holds"}."""
    return {"statistic": floor["statistic"], "group": floor["group"], "floor": floor["value"], "value": area,
            "holds": area is not None and area >= floor["value"]}


def check_record(record):
    """Check srs_baseline.json and return it: every arm, every row and every pair of it."""
    if not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA or record.get("index") != INDEX \
            or record.get("graded") is not False:
        raise BaselineError(f"the record is no {RECORD_SCHEMA} record of {INDEX} that grades nothing")
    try:
        check_verify(record["sdk"]["verify"], record["sdk"]["commit"])
        for name, cell in record["cells"].items():
            rows = {row["id"]: check_row(row) for row in cell["rows"]}
            if sorted(cell["arms"]) != sorted(ARMS):
                raise BaselineError(f"{name}: the record holds the arms {', '.join(ARMS)}")
            for arm in ARMS:
                item = cell["arms"][arm]
                if item["state"] not in STATES or (item["state"] == "blocked" and not _text(item["reason"])) \
                        or not isinstance(item["commands"], list) or not item["commands"]:
                    raise BaselineError(f"{name}: the arm {arm} states whether it decided, with every command line, or "
                                        "why it is blocked")
                if row_id(name, CHAIN_SDK, arm) not in rows:
                    raise BaselineError(f"{name}: the arm {arm} has no row")
            point = cell["arms"]["at_point"]
            if not HEX.match(str(point["record_sha256"])) or any(row["baseline_record_sha256"] != point["record_sha256"]
                                                                  for row in rows.values()):
                raise BaselineError(f"{name}: every row names the hash of the frozen record of at_point")
            for pair in cell["pairs"]:
                again = check_pair(rows[pair["first"]], rows[pair["second"]])
                if any(pair[key] != again[key] for key in again):
                    raise BaselineError(f"{name}: the pair {pair['first']} and {pair['second']} is not the one that its "
                                        "rows form")
            project = rows.get(row_id(name, CHAIN_PROJECT))
            if project is None:
                raise BaselineError(f"{name}: the chain of this project has no row")
            if project["state"] == "decided" and not cell["floor"]["holds"]:
                raise BaselineError(f"{name}: the chain of this project is a row under its floor, "
                                    f"{cell['floor']['value']} below {cell['floor']['floor']}: such a row is blocked")
            if not _number(cell["time_per_interval"]["seconds"]) or not _text(cell["time_per_interval"]["runtime"]):
                raise BaselineError(f"{name}: the time of an interval of the baseline is stated with its runtime")
    except (KeyError, TypeError) as error:
        raise BaselineError(f"the record of the baseline is incomplete: {error!r}") from None
    return record


def planned_cells(cells):
    """The planned cells of the cell list that this step builds: {id: cell}, from the lines of cells.jsonl."""
    return {cell["id"]: cell for cell in cells if cell.get("family") == FAMILY and INDEX in cell.get("built_in", [])}


def check(action, *errors):
    """The message of the refusal that an action raises, or None where it raises none."""
    try:
        action()
    except (BaselineError, dm.DomainError, ws.WorkshopError) + tuple(errors) as error:
        return str(error)
    return None


__all__ = ["BaselineError", "check_study", "search_region", "import_results", "decide", "counts_of", "search_pfa",
           "changed_settings", "check_changed", "compare_files", "check_files", "check_verify", "check_row",
           "check_pair", "check_record", "sc"]
