#!/usr/bin/env python3
"""Sprint 4.2 integration driver (selector demo_scorecard). Offline command, not part of unit discovery.

It reduces an accepted Sprint 4.1 run to the scorecard of the demonstration and starts no
receiver, no sensor and no GPU work. Every launch of that run is read with the readers of the
sprints that wrote it, joined to the evaluator-only truth of its entries, and reduced by
src/ocudu_cuda_isac/evaluation/demo.py: releases, completions, decisions and truth. Each launch
is then counted a second time from its raw files by evaluation/recount.py in an interpreter of
its own, and the counts of Sprint 4.1 in mps_pacing.json are a third reduction. Eleven cases,
each graded on its own:

  control       the Sprint 4.1 run is graded pass with a closed hardware gate, its plans have the
                hashes its record names, the service levels are declared with their status, and
                the truth of its entries is read: none of the held-out group while the levels
                are proposed
  reduce        every launch that ran clean is reduced, and every declared opportunity of it
                reconciles exactly once: releases, transport blocks, observations, windows
  dsp_only      the observer off: the counts of the scorecard are those of the record, every
                released block has its original bytes by the evaluator's own comparison, and the
                jobs are graded against their release plus the configured allowance
  capture_only  the same with both stages exported, and the account of each ring
  concurrent    the receiver and the sensor together: every declared window in one of five
                states, presence against the truth with its denominators, the latency from the
                first contributing sample cut into parts that add up, and the figure of Sprint
                4.1 from the release of the first slot read back
  standalone    the buffered records to the sensor alone: labeled as a standalone replay, never
                pooled with the concurrent acquisition, and compared with it by the scores of
                the record and by the band of the threshold, never by equal decisions
  pairs         the tap off against the tap on, block by block: the same original and the same
                decoded bytes under every key
  faults        the two fault arms: a skipped release and a lost estimate stay in their
                denominators, and a window without a decision is missing, never correct
  cold_start    the cold start as its own row, from the lead-in alone: no release is the first
                use of its receiver, a line of the lead-in is refused as a release, and a cold
                run is never pooled with a warm one
  independent   the second reduction of every launch from its raw files agrees with the
                scorecard on every integer count
  records       demo_scorecard.json: the arms, the launches, the levels with their status, the
                clock map and the units; a count without an eligible case is undefined

    python tests/integration/demo_scorecard.py --config configs/integration/demo_scorecard.json \\
        --s41-run results/runs/s41-spark-001 --output-dir results/runs/s42-spark-001/demo_scorecard

The output directory must be new. The exit status is 0 only when every check of every case
passed. Nothing here grades a latency or a detection rate: the deadlines and the allowance are
proposed until Sprint 4.6 calibrates them, and the held-out episodes are read by Sprint 4.3.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.episodes import grid_apply as replay  # noqa: E402
from ocudu_cuda_isac.episodes import mps_pacing as mp  # noqa: E402
from ocudu_cuda_isac.episodes import native_estimate as ne  # noqa: E402
from ocudu_cuda_isac.episodes import replay_pusch as rp  # noqa: E402
from ocudu_cuda_isac.episodes import snapshot_ring as sr  # noqa: E402
from ocudu_cuda_isac.evaluation import demo  # noqa: E402
from ocudu_cuda_isac.evaluation.demo import ScorecardError  # noqa: E402

CONFIG_SCHEMA = "integration-config/demo_scorecard/v1"
GRADE_SCHEMA = "integration-grade/demo_scorecard/v1"
REQUEST_SCHEMA = "demo-recount-request/v1"
RECORD_FILE = demo.RECORD_FILE
RECOUNT = ROOT / "src/ocudu_cuda_isac/evaluation/recount.py"
CASES = ("control", "reduce", "dsp_only", "capture_only", "concurrent", "standalone", "pairs", "faults", "cold_start",
         "independent", "records")
CONFIG_FIELDS = {"schema", "selector", "control", "service_levels", "arms", "expect"}
ACQUISITION = {"dsp_only": "none", "capture_only": "none", "ai_only": "standalone_replay", "concurrent": "live",
               "concurrent_reference": "live"}
RECEIVER_ARMS = ("dsp_only", "capture_only", "concurrent")
PLANS = {"channel": "channel-plan.json", "replay": "replay-plan.json", "tap": "plan-tap.json", "dsp": "plan-dsp.json"}
O3_STATES = ("published", "captured", "dropped", "absent", "refused", "failed")


class ConfigError(ValueError):
    """The configuration or the run setup is unusable. Nothing was graded."""


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text(value, digits=1):
    return "none" if value is None else f"{value:.{digits}f}"


def said(found):
    """A count over its denominator as text, or that it is undefined."""
    if found["value"] is None:
        return f"undefined ({found['undefined']})"
    return f"{found['numerator']} of {found['denominator']}"


class Grade:
    """Collects PASS, FAIL and NOTE lines. A case passes only when it has no FAIL line."""

    def __init__(self):
        self.lines, self.results = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self._line(("PASS" if passed else "FAIL") + f"  S4.2 {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, told):
        self._line(f"NOTE  S4.2 {case} {told}")

    def _line(self, line):
        self.lines.append(line)
        print(line, flush=True)


def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != "demo_scorecard":
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object with exactly: "
                          + ", ".join(sorted(CONFIG_FIELDS)))
    try:
        demo.check_levels(config["service_levels"])
        arms, expect = config["arms"], config["expect"]
        if set(arms) != {"graded", "faults"} or tuple(arms["graded"]) != ("dsp_only", "capture_only", "ai_only", "concurrent") \
                or not arms["faults"] or any(not isinstance(kind, str) for kind in arms["faults"]):
            raise ConfigError("arms.graded names dsp_only, capture_only, ai_only and concurrent, and arms.faults the "
                              "fault arms of the run")
        if set(config["control"]) != {"mps_pacing"} or not isinstance(config["control"]["mps_pacing"], str):
            raise ConfigError("control names the directory of the Sprint 4.1 driver inside its run: mps_pacing")
        numbers = [expect["max_clock_residual_ns"], expect["min_repetitions"]]
        if any(type(value) is not int or value < 0 for value in numbers) or expect["min_repetitions"] < 1 \
                or not 0 <= expect["read_back_tolerance_us"] <= 1e-3 or set(expect) != {
                    "max_clock_residual_ns", "min_repetitions", "read_back_tolerance_us"}:
            raise ConfigError("a value of expect is outside its range")
        if config["service_levels"]["clock_map"] not in demo.LIVE_MAPS:
            raise ConfigError("service_levels.clock_map places a sample by the release of its slot: "
                              + " or ".join(demo.LIVE_MAPS))
    except (KeyError, TypeError, ScorecardError) as error:
        raise ConfigError(f"the configuration is incomplete or unusable: {error}") from None
    return config


# ---------------------------------------------------------------- one launch of the control
class Launch:
    """One launch of the Sprint 4.1 run: what it wrote, verified, and what this gate reduced it to."""

    def __init__(self, entry, directory):
        self.label, self.arm, self.control, self.fault = entry["label"], entry["arm"], entry["control"], entry["fault"]
        self.sharing, self.warmup, self.directory = entry["sharing"], entry["warmup"], directory
        self.earlier = list(entry["problems"])
        self.launch = self.output = self.sensor = self.dd = self.feed = self.rows = self.card = self.request = None
        self.checked, self.problems = None, []

    def plain(self):
        return self.control == "mps_default" and self.fault is None and self.sharing == "mps" and not self.warmup


class Setup:
    """What every case shares: the configuration, the control, the plans, the truth and the launches."""

    def __init__(self, config, out, rehearsal):
        self.config, self.out, self.rehearsal = config, out, rehearsal
        self.levels = config["service_levels"]
        self.control = self.record = self.manifest = self.channel = self.replay = self.table = self.truth = None
        self.plans, self.originals, self.launches, self.specs, self.cards = {}, {}, [], {}, {}
        self.opportunities, self.readers = 0, None

    def of(self, arm):
        return [item for item in self.launches if item.arm == arm and item.plain() and item.rows is not None]

    def entry(self, item):
        """What the record of Sprint 4.1 holds for one launch."""
        for found in self.record["arms"].get(item.arm, []):
            if found["label"] == item.label:
                return found
        return None


def last_json(path):
    """The last line of a log that is a JSON object, or None."""
    try:
        lines = Path(path).read_text(errors="replace").strip().splitlines()
        return json.loads(lines[-1]) if len(lines) > 1 else None
    except (OSError, ValueError, IndexError):
        return None


def open_launch(setup, item):
    """Read what one launch wrote with the readers of the sprints that wrote it."""
    where, readers = item.directory, setup.readers
    item.launch = json.loads((where / "launch.json").read_text(encoding="ascii"))
    statuses = {entry["role"]: (entry["kind"], entry["status"]) for entry in item.launch["processes"]}
    if item.arm == "ai_only":
        item.feed = last_json(where / "producer.log")
        if item.feed is None or "published" not in item.feed:
            raise ConfigError("sense_feed printed no report")
    elif statuses.get("producer", (None, None))[1] == 0:
        item.output = mp.open_output(where / "native")
    else:
        raise ConfigError("the receiver of the launch did not end with status 0")
    for role, (kind, status) in statuses.items():
        if status != 0:
            continue
        if kind in ("sense_host", "cusense") and role == "sensor":
            item.sensor = readers["cusense"].open_output(where / "sensor")
            setup.specs.setdefault("cusense_like", item.sensor.manifest["input"]["spec"])
        elif kind == "presence":
            item.dd = readers["presence"].open_output(where / "delay-doppler")
            setup.specs.setdefault("delay_doppler", item.dd.features.spec)
    return item


def byte_check(setup, item):
    """Compare the decoded bytes of every CRC pass with the original block, as the evaluator, from the files."""
    checked = {}
    for record in item.output.records:
        original = setup.originals[record["grant_id"]]
        found = {"original_bytes": len(original["bytes"]), "original_sha256": original["sha256"], "decoded_sha256": None,
                 "equal": None}
        if record["decoded_file"] is not None:
            decoded = (item.directory / "native" / "radio" / record["decoded_file"]).read_bytes()
            found.update(decoded_sha256=hashlib.sha256(decoded).hexdigest(), equal=decoded == original["bytes"])
        checked[record["key"]] = found
    return checked


def branch_facts(branch, spec):
    """What declares the windows of a branch: the numerology, the period and the slots of its specification."""
    if branch == "cusense_like":
        return {"scs_khz": spec["radio"]["scs_khz"], "period_slots": spec["radio"]["period_slots"],
                "slots_in_period": list(spec["window"]["slots_in_period"]), "periods": 1, "hop": 1}
    return {"scs_khz": spec["radio"]["scs_khz"], "period_slots": spec["radio"]["period_slots"],
            "slots_in_period": list(spec["sequence"]["slots_in_period"]), "periods": spec["window"]["periods"],
            "hop": spec["window"]["hop_periods"]}


def accounts_of(item):
    """Where the observations of each stream of a launch ended, under the names of the scorecard."""
    made = {}
    if item.feed is not None:
        feed = item.feed
        # sense_feed reports what its ring counted. A record that its consumer never released is reclaimed when
        # the epoch closes, or pending at the cutoff: both are states of a published record.
        made["feed"] = {"eligible": feed["offered"], "ended": {"published": feed["published"], "dropped": feed["dropped"]},
                        "after_publication": {"released": feed["released"], "reclaimed": feed.get("reclaimed", 0),
                                              "pending": feed["pending_at_cutoff"]}}
    if item.output is None:
        return made
    if item.output.base.ring is not None:
        state = sr.account(item.output.base)
        made["o2"] = {"eligible": state["eligible"], "ended": {"published": state["published"], "dropped": state["dropped"]},
                      "after_publication": {name: state[name] for name in ("released", "reclaimed", "pending")}}
    if item.output.native.ring is not None:
        state = ne.account(item.output.native)
        made["o3"] = {"eligible": state["eligible"], "ended": {name: state[name] for name in O3_STATES},
                      "after_publication": {name: state[name] for name in ("released", "reclaimed", "pending")}}
    return made


def reduce_launch(setup, item):
    """Reduce one launch to rows, and write the request by which its raw files are counted again."""
    levels, where = setup.levels, item.directory
    acquisition = ACQUISITION[item.arm]
    radio = None
    if item.output is not None:
        item.checked = byte_check(setup, item)
        radio = demo.reduce_radio(item.output.pacing, item.output.releases, item.output.records, item.checked,
                                  item.output.lead_in)
    sensing, wanted = [], []
    if acquisition != "none":
        clock = "ready_is_last_sample" if acquisition == "standalone_replay" else levels["clock_map"]
        jobs = None if radio is None or acquisition == "standalone_replay" else radio["jobs"]
        found = [("cusense_like", item.sensor, where / "sensor" / "decisions.jsonl")]
        if item.arm == "concurrent" and (item.dd is not None or (where / "delay-doppler").is_dir()):
            found.append(("delay_doppler", item.dd, where / "delay-doppler" / "decisions.jsonl"))
        for branch, output, path in found:
            spec = setup.specs.get(branch)
            if spec is None or branch not in levels["sensing"]:
                raise ConfigError(f"no specification or no deadline is known for the branch {branch}")
            facts = branch_facts(branch, spec)
            declared = demo.declared_windows(setup.channel["opportunities"], **facts)
            deadline = levels["sensing"][branch]["deadline_us"]
            sensing.append(demo.reduce_sensing(branch, [] if output is None else output.decisions, declared,
                                               1000 * deadline, clock, facts["scs_khz"], jobs, setup.truth,
                                               levels["threshold_band"]["logit"]))
            wanted.append(dict(facts, branch=branch, decisions=None if output is None else str(path),
                               deadline_us=deadline, clock_map=clock, band_logit=levels["threshold_band"]["logit"]))
    runtime = None if item.sensor is None else item.sensor.report["runtime"]
    identity = {"sharing": item.launch["sharing"]["label"], "control": item.control, "fault": item.fault,
                "runtime": None if runtime is None else runtime["entry"],
                "engine": None if runtime is None else runtime.get("engine_backend", "torch"),
                "artifact_sha256": None if item.sensor is None else item.sensor.manifest["sha256"]}
    item.rows = demo.reduce_arm(item.label, item.arm, acquisition, levels, radio, accounts_of(item), sensing, identity)
    item.card = demo.scorecard([item.rows], setup.cold_without())
    item.request = {"schema": REQUEST_SCHEMA, "label": item.label,
                    "native": None if item.output is None else str(where / "native"),
                    "replay_plan": str(setup.plans["replay"]), "channel_plan": str(setup.plans["channel"]),
                    "feed_log": str(where / "producer.log") if item.feed is not None else None,
                    "truth": str(setup.out / "truth.json"), "branches": wanted}
    return item


def cold_without(setup):
    """What a schedule without a lead-in was measured to lose, as the record of Sprint 4.1 carries it."""
    return ((setup.record or {}).get("cold_start") or {}).get("measured_without_lead_in")


Setup.cold_without = cold_without


# ---------------------------------------------------------------- cases
def run_control(setup, grader, s41_run):
    name, config = "control", setup.config
    out = s41_run / config["control"]["mps_pacing"]
    out = out if (out / "grade.json").is_file() else s41_run
    setup.control = out
    grade = json.loads((out / "grade.json").read_text())
    setup.manifest = json.loads((out / "manifest.json").read_text())
    summary = (s41_run / "summary.txt").read_text(errors="replace") if (s41_run / "summary.txt").is_file() else None
    record = json.loads((out / mp_record()).read_text()) if (out / mp_record()).is_file() else None
    setup.record = record
    passed = grade.get("selector") == "mps_pacing" and grade.get("judgment") == "pass" and record is not None \
        and record.get("schema") == "mps-pacing/v1" and record.get("graded") is False
    closed = grade.get("hardware_gate") == "closed" and grade.get("rehearsal") is False and record is not None \
        and record.get("rehearsal") is False
    accepted = summary is None or ("Sprint 4.1: ACCEPTED on this DGX Spark" in summary and "\nFAIL  " not in summary)
    grader.check(name, "run", passed and ((closed and accepted) or setup.rehearsal),
                 f"the Sprint 4.1 driver graded {s41_run.name} as {grade.get('judgment')}, {grade.get('cases_passed')} of "
                 f"{grade.get('cases')} cases and {grade.get('checks_passed')} of {grade.get('checks')} checks, with its "
                 f"hardware gate {str(grade.get('hardware_gate')).split(':')[0]}"
                 + ("" if summary is None else "; its gate ended ACCEPTED on this DGX Spark" if accepted
                    else "; its gate did not end ACCEPTED on this DGX Spark")
                 + f"; {mp_record()} holds {sum(len(items) for items in (record or {}).get('arms', {}).values())} "
                 f"launches with \"graded\": false"
                 + ("; rehearsal: a rehearsed run stands in for an accepted one" if setup.rehearsal and not closed else "")
                 if passed else f"{out} holds no Sprint 4.1 run that is graded pass with its record {mp_record()}")
    if not passed:
        return {}
    # ---- The plans of the run: one channel plan, one replay plan, two plans of version 4, bound by their hashes.
    for key, file in PLANS.items():
        setup.plans[key] = out / "plans" / file
    frozen = (record.get("frozen") or {}).get("plans") or {}
    tap, dsp = mp.load_plan(setup.plans["tap"]), mp.load_plan(setup.plans["dsp"])
    setup.channel = replay.load_plan(setup.plans["channel"])
    setup.replay = rp.load_plan(setup.plans["replay"])
    bound = tap["replay_plan"]["sha256"] == digest(setup.plans["replay"]) == dsp["replay_plan"]["sha256"] \
        and setup.replay["channel_plan"]["sha256"] == digest(setup.plans["channel"]) \
        and frozen == {key: digest(setup.plans[key]) for key in ("tap", "dsp")} and tap["pacing"] == dsp["pacing"]
    pacing = tap["pacing"]
    lead = mp.lead_in_of(pacing)
    setup.opportunities = len(setup.channel["opportunities"])
    grader.check(name, "plans", bound and len(pacing["release_us"]) == setup.opportunities,
                 f"the two plans of version 4 have the hashes the record names and bind one replay plan "
                 f"{tap['replay_plan']['sha256'][:16]} around one channel plan: {setup.opportunities} opportunities of "
                 f"{len(setup.channel['sources'])} realizations, one release each, with an allowance of "
                 f"{pacing['allowance_us']} us and "
                 + (f"a lead-in of {lead['releases']} decodes {lead['lead_us']} us ahead" if lead else
                    "no lead-in: every run of it is a cold run") if bound else
                 "a plan of the run does not have the hash its record names, or the two plans do not bind one schedule")
    for grant in setup.replay["grants"]:
        block = Path(grant["tb"]["path"]).read_bytes()
        setup.originals[grant["grant_id"]] = {"bytes": block, "sha256": hashlib.sha256(block).hexdigest()}
    blocks = all(setup.originals[grant["grant_id"]]["sha256"] == grant["tb"]["sha256"] for grant in setup.replay["grants"])
    # ---- The service levels: declared here, before a launch is read, with their status.
    levels = setup.levels
    same = levels["radio"]["allowance_us"] == pacing["allowance_us"]
    grader.check(name, "levels", same and blocks,
                 f"the service levels {demo.levels_sha256(levels)[:16]} are {levels['status']}: a radio job is graded "
                 f"against its release plus the {pacing['allowance_us']} us its run was configured with; the sensing "
                 "deadlines from the first contributing sample are "
                 + ", ".join(f"{levels['sensing'][branch]['deadline_us']} us for {branch}" for branch in sorted(levels["sensing"]))
                 + f"; the clock map is {levels['clock_map']}; a window within {levels['threshold_band']['logit']} of the "
                 f"threshold logit is counted {levels['threshold_band']['rule'].replace('_', ' ')} and listed; the "
                 f"{len(setup.originals)} original transport block(s) have the hashes the replay plan binds" if same and blocks
                 else f"the levels name an allowance of {levels['radio']['allowance_us']} us and the plans "
                      f"{pacing['allowance_us']} us, or an original transport block changed after the plan was built")
    # ---- The truth of the entries, for the evaluator only. No held-out entry while the levels are proposed.
    frontend, split = setup.readers["frontend"], setup.readers["split"]
    s35 = Path(setup.manifest["s35_run"])
    setup.table = split.check_table(json.loads((s35 / "split.json").read_text()))
    lookup = split.by_key(setup.table)
    positions = frontend.positions(setup.channel)
    truth, groups, wrong = {}, {}, []
    for key, found in positions.items():
        known = lookup.get(key)
        if known is None or bool(known["label"]) != bool(found["present"]):
            wrong.append(key)
            continue
        groups[known["split"]] = groups.get(known["split"], 0) + 1
        truth[key] = {"label": int(found["present"]), "pair": known["pair"], "split": known["split"],
                      "positions": {opportunity: place["position_m"] for opportunity, place in found["opportunities"].items()}}
    setup.truth = truth
    held = groups.get("held_out", 0)
    allowed = held == 0 or levels["status"] == "calibrated"
    write_json(setup.out / "truth.json", truth)
    grader.check(name, "truth", truth and not wrong and allowed,
                 f"the truth of {len(truth)} realizations of the set {setup.table['set_id']} is joined by episode key, "
                 f"{sum(item['label'] for item in truth.values())} with a target and "
                 f"{sum(1 - item['label'] for item in truth.values())} without, from "
                 + ", ".join(f"{count} {group}" for group, count in sorted(groups.items())) + " realizations; it is "
                 "evaluator-only and was read after every decision of the run was written (truth.json); "
                 + ("no held-out entry is read while the levels are proposed" if held == 0 else
                    f"{held} held-out realizations are read under calibrated levels") if truth and not wrong and allowed
                 else f"{len(wrong)} realization(s) of the run are not in the split table of the Sprint 3.5 run, or "
                      f"{held} held-out realization(s) would be read while the service levels are proposed")
    return {"s41_run": str(s41_run), "driver_output": str(out), "s41_grade": {key: grade.get(key) for key in (
        "judgment", "cases", "checks", "hardware_gate", "rehearsal", "pilot_ls_sha256", "artifact_sha256")},
            "plans": {key: digest(path) for key, path in setup.plans.items()}, "opportunities": setup.opportunities,
            "lead_in": lead, "levels_sha256": demo.levels_sha256(levels), "truth": {"realizations": len(truth), "groups": groups}}


def mp_record():
    return "mps_pacing.json"


def run_reduce(setup, grader):
    name, out = "reduce", setup.control
    (setup.out / "rows").mkdir()
    skipped, failed = [], []
    for entry in setup.manifest["launches"]:
        item = Launch(entry, out / entry["directory"])
        if item.warmup or item.earlier or not (item.directory / "launch.json").is_file():
            skipped.append(f"{item.label} ({'a warm-up' if item.warmup else 'did not run clean in Sprint 4.1'})")
            continue
        setup.launches.append(item)
    # A sensor that was killed left no output: its windows are declared from the specification of the frozen
    # artifact, which every other launch names. So every launch is opened before the first one is reduced.
    for item in setup.launches:
        try:
            open_launch(setup, item)
        except Exception as error:  # every reader has its own error type: whatever one raises is a problem of the launch
            item.problems.append(f"an output does not verify: {type(error).__name__}: {error}")
    for item in setup.launches:
        if item.problems:
            failed.append(item)
            continue
        try:
            reduce_launch(setup, item)
            write_json(setup.out / "rows" / f"{item.label}.json", item.rows)
        except (ScorecardError, ConfigError, KeyError, TypeError, OSError) as error:
            item.rows = item.card = None
            item.problems.append(f"{type(error).__name__}: {error}")
            failed.append(item)
    reduced = [item for item in setup.launches if item.rows is not None]
    needed = setup.config["expect"]["min_repetitions"]
    graded = setup.config["arms"]["graded"]
    lacking = [arm for arm in graded if len(setup.of(arm)) < needed]
    beside = [item.label for item in reduced if item.fault is None and not (item.plain() and item.arm in graded)]
    grader.check(name, "launches", reduced and not failed and not lacking,
                 f"{len(reduced)} launches of the run were read with the readers of the sprints that wrote them and "
                 f"reduced to rows: " + ", ".join(f"{len(setup.of(arm))} of {arm}" for arm in graded)
                 + f", {sum(item.fault is not None for item in reduced)} with a fault and {len(beside)} as controls "
                 f"that are pooled with none of them ({', '.join(beside) or 'none'}); not reduced: "
                 + (", ".join(skipped) or "none") if reduced and not failed and not lacking else
                 (f"{len(failed)} launch(es) could not be reduced, first {failed[0].label}: {failed[0].problems[0][:400]}"
                  if failed else f"the run holds fewer than {needed} clean repetition(s) of {', '.join(lacking)}"))
    # ---- Every declared opportunity once: the offered releases, their blocks, the observations and the windows.
    broken, offered, blocks, windows = [], 0, 0, 0
    for item in reduced:
        card = item.card
        broken += [f"{item.label}: {problem}" for problem in card["reconciliation"]["problems"]]
        if card["radio"] is not None:
            offered += card["radio"]["jobs"]["offered"]
            blocks += sum(backend["scheduled"] for backend in card["radio"]["backends"].values())
            if card["radio"]["jobs"]["offered"] != setup.opportunities:
                broken.append(f"{item.label}: {card['radio']['jobs']['offered']} releases for {setup.opportunities} "
                              "opportunities of the plan")
        windows += sum(sensing["windows"]["eligible"] for sensing in card["sensing"].values())
    relations = sum(len(item.card["reconciliation"]["identities"]) for item in reduced)
    grader.check(name, "every opportunity once", reduced and not broken,
                 f"{offered} offered releases, {blocks} scheduled transport blocks and {windows} declared windows of "
                 f"{len(reduced)} launches each end in exactly one state, under a unique key: {relations} relations "
                 "between the counts hold, and no key is listed twice, no decision belongs to a window that was not "
                 "declared and no mark lies before its cause" if reduced and not broken else
                 "; ".join(broken[:3]) or "no launch was reduced")
    return {"reduced": [item.label for item in reduced], "not_reduced": skipped,
            "failed": {item.label: item.problems for item in failed}}


def pooled(setup, arm):
    """The scorecard of the clean repetitions of one arm as one."""
    if arm not in setup.cards:
        setup.cards[arm] = demo.scorecard([item.rows for item in setup.of(arm)], setup.cold_without())
    return setup.cards[arm]


def read_back(setup, arm):
    """The counts of the scorecard of one arm against those the record of Sprint 4.1 holds for the same launches."""
    card, arms = pooled(setup, arm), setup.of(arm)
    entries = [setup.entry(item) for item in arms]
    if any(entry is None or entry["radio"] is None for entry in entries):
        return ["the record of Sprint 4.1 holds no radio side for a launch of this arm"], {}
    jobs, backend = card["radio"]["jobs"], card["radio"]["backends"].get("cuda")
    if backend is None:
        return ["the arm did not decode on the CUDA processor"], {}

    def total(*path):
        made = 0
        for entry in entries:
            value = entry["radio"]
            for key in path:
                value = value[key]
            made += value
        return made

    pairs = {"offered releases": (jobs["offered"], total("pacing", "offered")),
             "on time": (jobs["outcomes"]["on_time"], total("pacing", "counts", "on_time")),
             "late": (jobs["outcomes"]["late"], total("pacing", "counts", "late")),
             "skipped": (jobs["outcomes"]["skipped"], total("pacing", "counts", "skipped")),
             "overruns": (jobs["states"]["overrun"], total("pacing", "counts", "overruns")),
             "within the allowance": (jobs["states"]["within_allowance"], total("pacing", "within_allowance")),
             "scheduled blocks": (backend["scheduled"], total("planned")),
             "decoded": (backend["outcomes"]["decoded"], total("decoded")),
             "resident": (backend["resident"], total("resident")),
             "service samples": (backend["service"]["count"], total("service", "count"))}
    wrong = [f"{what}: {mine} against {theirs} in the record" for what, (mine, theirs) in pairs.items() if mine != theirs]
    return wrong, {what: mine for what, (mine, _) in pairs.items()}


def radio_checks(setup, grader, name):
    """The radio side of one arm: the counts of the record, the bytes of every block, the jobs against their allowance."""
    card, arms = pooled(setup, name), setup.of(name)
    radio = card["radio"]
    jobs, backend = radio["jobs"], radio["backends"].get("cuda") or next(iter(radio["backends"].values()))
    wrong, counts = read_back(setup, name)
    expected = len(arms) * setup.opportunities
    grader.check(name, "counts", not wrong and jobs["offered"] == expected,
                 f"{len(arms)} repetitions pooled, each offered the {setup.opportunities} releases of the one schedule: "
                 + ", ".join(f"{count} {what}" for what, count in counts.items())
                 + f". Every count is the one {mp_record()} of Sprint 4.1 holds for the same launches" if not wrong
                 and jobs["offered"] == expected else "; ".join(wrong[:4]) or
                 f"{jobs['offered']} releases were offered, and {expected} follow from the plan")
    outcomes = backend["outcomes"]
    clean = backend["correctness_failures"] == 0 and backend["inconsistent_records"] == 0 and radio["payload_checked"] \
        and backend["bytes_matched"] == backend["bytes_checked"]
    grader.check(name, "bytes", clean,
                 f"the evaluator compared {backend['bytes_checked']} decoded bytes of {backend['crc_pass']['numerator']} "
                 f"CRC passes with the original blocks and found {backend['bytes_matched']} equal: "
                 f"{outcomes['decoded']} of {backend['scheduled']} scheduled blocks decoded, "
                 f"{outcomes['payload_mismatch']} CRC passes with other bytes, {outcomes['crc_fail']} CRC failures, "
                 f"{outcomes['not_dispatched']} never dispatched, {outcomes['timeout'] + outcomes['decoder_error']} "
                 f"without a result; {backend['inconsistent_records']} radio records contradict the comparison"
                 if clean else
                 f"{backend['correctness_failures']} block(s) passed their CRC with other bytes than the original, "
                 f"{backend['inconsistent_records']} radio record(s) contradict the evaluator's comparison, or no byte "
                 "was compared: a correctness failure")
    goodput = backend["goodput"]
    grader.check(name, "jobs", jobs["offered"] == sum(jobs["states"].values()) and not card["reconciliation"]["problems"],
                 f"{said(jobs['within_allowance'])} offered jobs were done within their release plus {radio['allowance_us']} "
                 f"us ({setup.levels['status']}, inclusive): {jobs['states']['overrun']} overran, "
                 f"{jobs['states']['skipped']} were skipped and {jobs['states']['unfinished']} never finished, and each "
                 f"of those stays in the denominator. {said(backend['within_allowance'])} transport blocks called back "
                 f"within it. Receiver goodput {text(goodput['goodput_bit_s'], 0)} bit/s of "
                 f"{text(goodput['offered_bit_s'], 0)} bit/s offered, over {radio['time_base']['seconds']:.6f} s of "
                 f"offered schedule: {goodput['correct_bits']} correct payload bits of {backend['unique_payloads']} "
                 "blocks, each counted once under its key")
    service = backend["service"]
    theirs = (setup.record.get("contention") or {}).get("service", {}).get(name)
    if theirs is not None:
        limit = setup.config["expect"]["read_back_tolerance_us"]
        same = theirs["count"] == service["count"] and all(
            abs((service[key] or 0.0) - (theirs[key] or 0.0)) <= limit for key in ("p50_us", "p99_us", "max_us"))
        grader.check(name, "service", same,
                     f"the PUSCH service time over {service['count']} decodes, no sample left out, is the one of the "
                     f"record: {text(service['p50_us'])} us in the median, {text(service['p95_us'])} us at the 95th and "
                     f"{text(service['p99_us'])} us at the 99th percentile, {text(service['max_us'])} us at most. "
                     "Recorded, not graded" if same else
                     f"the scorecard has {service['count']} samples with {text(service['p50_us'], 3)} / "
                     f"{text(service['p99_us'], 3)} / {text(service['max_us'], 3)} us, and the record {theirs['count']} "
                     f"with {text(theirs['p50_us'], 3)} / {text(theirs['p99_us'], 3)} / {text(theirs['max_us'], 3)} us")
    return card


def account_checks(setup, grader, name):
    """The account of each ring of one arm, against the counts of the record."""
    card, arms = pooled(setup, name), setup.of(name)
    released = card["radio"]["jobs"]["released"]
    wrong, lines = [], []
    for stream in ("o2", "o3"):
        account = card["observations"].get(stream)
        if account is None:
            wrong.append(f"the arm holds no account of the stage {stream.upper()}")
            continue
        theirs = {key: sum((setup.entry(item)["arrivals"][stream] or {}).get(key) or 0 for item in arms)
                  for key in ("eligible", "published", "dropped", "released", "pending")}
        mine = {"eligible": account["eligible"], "published": account["ended"]["published"],
                "dropped": account["ended"]["dropped"], "released": account["after_publication"]["released"],
                "pending": account["after_publication"]["pending"]}
        if mine != theirs or not account["balanced"] or account["eligible"] != released:
            wrong.append(f"stage {stream.upper()}: {mine} against {theirs} in the record, for {released} released jobs")
        lines.append(f"stage {stream.upper()}: {mine['eligible']} eligible for {released} released jobs, "
                     f"{mine['published']} published, {mine['dropped']} dropped, {mine['released']} released, "
                     f"{account['after_publication']['reclaimed']} reclaimed, {mine['pending']} pending")
    grader.check(name, "observations", not wrong,
                 "; ".join(lines) + ". Every eligible observation ends in one counted state, and the counts are those "
                 "of the record" if not wrong else "; ".join(wrong[:2]))
    return card


def run_dsp_only(setup, grader):
    card = radio_checks(setup, grader, "dsp_only")
    quiet = not card["observations"] and not card["sensing"]
    grader.check("dsp_only", "observer off", quiet,
                 "the arm holds no observation and no decision: nothing of the sensing side is counted, and a rate over "
                 "it would be undefined, not zero")
    return {"counts": card["counts"]}


def run_capture_only(setup, grader):
    radio_checks(setup, grader, "capture_only")
    card = account_checks(setup, grader, "capture_only")
    return {"counts": card["counts"]}


def presence_said(sensing):
    sides = sensing["presence"]["windows"]
    present, absent, band = sides["target_present"], sides["target_absent"], sides["band"]
    return (f"timely presence {said(present['timely_presence'])}: {present['timely_positive']} timely positives, "
            f"{present['late_positive']} late positives, {present['timely_negative'] + present['late_negative']} "
            f"negatives, {present['dropped']} dropped, {present['invalid']} invalid and {present['missing']} missing; "
            f"false alerts {said(absent['false_alert'])}, {said(absent['false_alert_among_observed'])} among the scored "
            f"ones, {absent['dropped'] + absent['invalid'] + absent['missing']} not observed; "
            f"{sensing['band']['in_band']} scored window(s) lie within {sensing['band']['logit']} of the threshold, so "
            f"the timely positives lie between {band['target_present']['timely_positive']['at_least']} and "
            f"{band['target_present']['timely_positive']['at_most']} and the false alerts between "
            f"{band['target_absent']['positive']['at_least']} and {band['target_absent']['positive']['at_most']}")


def window_checks(setup, grader, name, branch, arms, card, declared):
    """The windows of one branch of one arm: every declared one in one state, and the counts of the sensor."""
    sensing = card["sensing"][branch]
    windows, states = sensing["windows"], sensing["windows"]["states"]
    expected = declared * len(arms)
    wrong = []
    if branch == "cusense_like":
        counts = [(setup.entry(item) or {}).get("sensor") for item in arms]
        if all(found is not None for found in counts):
            scored = sum(found["counts"]["scored"] for found in counts)
            lines = sum(found["counts"]["decisions"] for found in counts)
            if (scored, lines) != (windows["scored"], sensing["decision_lines"]["lines"]):
                wrong.append(f"the record of Sprint 4.1 holds {scored} scored windows in {lines} decision lines, and the "
                             f"scorecard {windows['scored']} in {sensing['decision_lines']['lines']}")
    whole = windows["eligible"] == expected == sum(states.values()) and not wrong
    grader.check(name, f"{branch} windows" if branch != "cusense_like" else "windows", whole,
                 f"{windows['eligible']} windows are declared by the offered schedule, {declared} per repetition, and "
                 f"each is in exactly one state: {states['timely']} timely, {states['late']} late, {states['dropped']} "
                 f"dropped, {states['invalid']} invalid and {states['missing']} missing, from "
                 f"{sensing['decision_lines']['lines']} decision lines of which "
                 f"{sensing['decision_lines']['progress']} report a window that is filling"
                 + ("; the scored windows and the lines are those of the record" if branch == "cusense_like" else "")
                 if whole else "; ".join(wrong) or
                 f"{windows['eligible']} windows are eligible, {expected} are declared and {sum(states.values())} have a state")
    return sensing


def run_concurrent(setup, grader):
    name, arms, levels = "concurrent", setup.of("concurrent"), setup.levels
    radio_checks(setup, grader, name)
    card = account_checks(setup, grader, name)
    measured = {"counts": card["counts"]}
    if "cusense_like" not in card["sensing"]:
        grader.check(name, "windows", False, "the arm holds no decision of the cuSense-like branch")
        return measured
    facts = branch_facts("cusense_like", setup.specs["cusense_like"])
    declared = len(demo.declared_windows(setup.channel["opportunities"], **facts))
    sensing = window_checks(setup, grader, name, "cusense_like", arms, card, declared)
    labeled = sensing["labeled"] and sensing["presence"]["windows"]["unlabeled"] == 0
    episodes = sensing["presence"]["episodes"]
    grader.check(name, "presence", labeled and not card["reconciliation"]["problems"],
                 f"against the truth, by window, at the frozen threshold: {presence_said(sensing)}. By episode, "
                 f"{episodes['rule'].split(':')[0]}: {said(episodes['target_present']['timely_presence'])} detected in "
                 f"time and {said(episodes['target_absent']['false_alert'])} false alerts. Recorded, not graded: the "
                 f"deadline is {levels['status']}" if labeled else
                 "a window of the arm has no label: the truth table does not hold its realization")
    # ---- Latency: from the first contributing sample, through the clock map, in parts that add up.
    latency = sensing["latency"]
    whole, acquisition, post = latency["first_sample_to_decision"], latency["acquisition"], latency["post_window"]
    residual = latency["largest_clock_residual_ns"]
    causal = residual is not None and residual <= setup.config["expect"]["max_clock_residual_ns"]
    parts = "; ".join(f"{part} {text(found['p50_us'])}" for part, found in latency["parts"].items())
    grader.check(name, "latency", causal and whole["count"] == sensing["windows"]["scored"],
                 f"from the first contributing sample of a window to the publication of its decision, under the clock "
                 f"map {sensing['clock_map']}: {text(whole['p50_us'])} us in the median, {text(whole['p95_us'])} us at "
                 f"the 95th and {text(whole['p99_us'])} us at the 99th percentile, {text(whole['max_us'])} us at most, "
                 f"over {whole['count']} scored windows, against a deadline of {sensing['deadline']['us']:.0f} us "
                 f"({levels['status']}). Of it {text(acquisition['p50_us'])} us are the acquisition, which the schedule "
                 f"fixes, and {text(post['p50_us'])} us follow the last sample. The parts of every window add up to its "
                 f"latency in whole nanoseconds, medians in us: {parts}. No decision precedes its last sample, and the "
                 f"radio clock and the host clock agree on every acquisition within {residual} ns. Recorded, not graded"
                 if causal else
                 f"the acquisition of a window differs by {residual} ns between the radio clock and the host clock under "
                 f"the map {sensing['clock_map']}: the offered schedule is not the schedule of the slots")
    # ---- The figure of Sprint 4.1, from the release of the first slot, read back from the same rows.
    theirs = ((setup.record.get("runtime") or {}).get("end_to_end")) or []
    mine = [item.card["sensing"]["cusense_like"]["latency"]["release_of_first_slot_to_decision"] for item in arms]
    if len(theirs) == len(mine):
        # The repetitions are matched by what they measured, not by the order in which two records list them.
        limit = setup.config["expect"]["read_back_tolerance_us"]
        order = lambda found: (found["count"], found["p50_us"] or 0.0, found["p99_us"] or 0.0, found["max_us"] or 0.0)  # noqa: E731
        same = all(found["unjoined"] == 0 for found in theirs) and all(
            other["count"] == own["count"] and all(abs((own[key] or 0.0) - (other[key] or 0.0)) <= limit
                                                    for key in ("p50_us", "p99_us", "max_us"))
            for other, own in zip(sorted((found["end_to_end"] for found in theirs), key=order), sorted(mine, key=order)))
        slowest = max(mine, key=lambda own: own["p50_us"] or 0.0)
        moved = (whole["p50_us"] or 0.0) - (latency["release_of_first_slot_to_decision"]["p50_us"] or 0.0)
        grader.check(name, "read back", same,
                     f"the interval that Sprint 4.1 reported, from the release of the first slot of a window to its "
                     f"decision, follows from the same rows without a clock map and equals the record in each of "
                     f"{len(mine)} repetitions: {text(slowest['p50_us'])} us in the median and {text(slowest['p99_us'])} "
                     f"us at the 99th percentile of the slowest one. From the first contributing sample it is "
                     f"{text(moved)} us more in the median: the release of a slot is the end of that slot" if same else
                     "the interval from the release of the first slot to the decision is not the one the record of "
                     "Sprint 4.1 holds for the same repetitions")
    else:
        grader.check(name, "read back", False,
                     f"the record of Sprint 4.1 holds the latency of {len(theirs)} repetition(s), and {len(mine)} were reduced")
    position = sensing["position"]
    grader.note(name, f"recorded, not graded: position error on the scene grid over {position['raw']['eligible']} scored "
                      f"target-present windows, mean / median / 90th percentile in m: raw {text(position['raw']['mean_m'], 2)} "
                      f"/ {text(position['raw']['median_m'], 2)} / {text(position['raw']['p90_m'], 2)}, mean of the maps "
                      f"{text(position['smoothed']['mean_m'], 2)} / {text(position['smoothed']['median_m'], 2)} / "
                      f"{text(position['smoothed']['p90_m'], 2)}, Kalman {text(position['kalman']['mean_m'], 2)} / "
                      f"{text(position['kalman']['median_m'], 2)} / {text(position['kalman']['p90_m'], 2)}; "
                      f"{position['without_a_location']} target-present windows have no location")
    # ---- The delay-Doppler branch beside it, on the reference runtime.
    if "delay_doppler" in card["sensing"]:
        facts = branch_facts("delay_doppler", setup.specs["delay_doppler"])
        declared = len(demo.declared_windows(setup.channel["opportunities"], **facts))
        other = window_checks(setup, grader, name, "delay_doppler", arms, card, declared)
        found = other["latency"]["first_sample_to_decision"]
        grader.note(name, f"recorded, not graded: the delay-Doppler branch on the reference runtime, one window of "
                          f"{facts['periods']} periods per realization: {presence_said(other)}; from the first sample to "
                          f"the decision {text(found['p50_us'])} us in the median over {found['count']} windows, of which "
                          f"{text(other['latency']['acquisition']['p50_us'])} us are the acquisition, against a deadline "
                          f"of {other['deadline']['us']:.0f} us ({levels['status']})")
    else:
        grader.note(name, "the O2 ring of this arm was read and released by obs_tail: no decision of the delay-Doppler "
                          "branch exists to reduce")
    return measured


def agreement(setup):
    """The scores of the sensor beside the receiver against the sensor alone, by repetition, from the raw decisions."""
    alone = {item.label.split("-")[0]: item for item in setup.of("ai_only")}
    counted = ("joined", "agree", "same_input", "same_input_same_logit", "same_input_same_map", "other_input",
               "beyond_tolerance", "flips_at_threshold")
    whole = dict.fromkeys(counted, 0)
    whole.update(flips=[], problems=[])
    theirs = setup.record.get("decisions") or {}
    for item in setup.of("concurrent"):
        other = alone.get(item.label.split("-")[0])
        if other is None or item.sensor is None or other.sensor is None:
            continue
        found = mp.decision_agreement(item.sensor.scored, other.sensor.scored, theirs.get("logit_tolerance", 0.05),
                                      theirs.get("same_input_tolerance", mp.SAME_INPUT_LOGIT))
        for key in counted:
            whole[key] += found[key]
        whole["flips"] += found["flips"]
        whole["problems"] += found["problems"]
    return whole, counted


def run_standalone(setup, grader):
    name, levels = "standalone", setup.levels
    card, beside = pooled(setup, "ai_only"), pooled(setup, "concurrent")
    arms = setup.of("ai_only")
    sensing = card["sensing"]["cusense_like"]
    facts = branch_facts("cusense_like", setup.specs["cusense_like"])
    declared = len(demo.declared_windows(setup.channel["opportunities"], **facts))
    window_checks(setup, grader, name, "cusense_like", arms, card, declared)
    feed = card["observations"].get("feed")
    apart = card["acquisition"] == "standalone_replay" and card["radio"] is None and card["clock"]["map"] == "ready_is_last_sample"
    try:
        demo.scorecard([item.rows for item in setup.of("concurrent")] + [item.rows for item in arms])
        refusal = None
    except ScorecardError as error:
        refusal = str(error)
    grader.check(name, "kept apart", apart and refusal is not None and feed is not None and feed["balanced"],
                 f"the arm is labeled {card['acquisition']}: no receiver ran, sense_feed published "
                 f"{(feed or {}).get('ended', {}).get('published')} of {(feed or {}).get('eligible')} buffered records "
                 f"and its latencies use the clock map {card['clock']['map']}. It is never pooled with the concurrent "
                 f"acquisition: \"{(refusal or '')[:160]}\"" if apart and refusal else
                 "the standalone replay is not labeled apart from the concurrent acquisition, or the two were pooled")
    # ---- Compared by the scores of the record, never by equal decisions.
    found, counted = agreement(setup)
    theirs = setup.record.get("decisions") or {}
    # The counts that every record of Sprint 4.1 holds are required, and whatever else it holds has to agree too.
    needed = ("joined", "agree", "same_input", "same_input_same_logit", "other_input")
    same = all(key in theirs for key in needed) and all(found[key] == theirs[key] for key in counted if key in theirs) \
        and len(found["flips"]) == len(theirs.get("flips", [])) and not found["problems"] and found["joined"] >= 1
    grader.check(name, "scores", same,
                 f"{found['joined']} windows were scored in both arms from two decodes of the same grids. Compared by "
                 f"the input each sensor was given, as `decisions` of {mp_record()} holds it: {found['same_input']} on the "
                 f"same input bytes, {found['same_input_same_logit']} of them with the same logit bit for bit; "
                 f"{found['other_input']} on two decodes that differ, none beyond the declared tolerance; "
                 f"{found['agree']} decide alike and {len(found['flips'])} flip(s) lie at the threshold. No count of "
                 "this gate asks two decodes for equal decisions" if same else
                 "the scores of the two arms are not those the record of Sprint 4.1 holds, or a window breaks the rule: "
                 + "; ".join(found["problems"][:2]))
    # ---- How a count of detections treats a window in the band of the threshold.
    band = levels["threshold_band"]["logit"]
    outside = [flip for flip in found["flips"] if max(abs(margin) for margin in flip["margins"]) > band]

    def positives(some):
        rows = [row for item in some for row in item.rows["sensing"]["cusense_like"]["rows"] if row["present"] is not None]
        count = sum(row["present"] for row in rows)
        return count, count - sum(row["present"] and row["in_band"] for row in rows), \
            count + sum(not row["present"] and row["in_band"] for row in rows)

    live, replayed = positives(setup.of("concurrent")), positives(arms)
    covered = replayed[1] <= live[0] <= replayed[2] and live[1] <= replayed[0] <= live[2] and not outside
    grader.check(name, "band", covered,
                 f"a window whose logit lies within {band} of the threshold ({levels['status']}) is counted by the "
                 f"decision that was published and listed: {beside['sensing']['cusense_like']['band']['in_band']} such "
                 f"windows beside the receiver and {sensing['band']['in_band']} alone. Positives as published: {live[0]} "
                 f"beside the receiver, between {live[1]} and {live[2]} if every window of the band had decided the "
                 f"other way, and {replayed[0]} alone, between {replayed[1]} and {replayed[2]}: each count lies inside "
                 f"the bounds of the other, and every flip of the record lies inside the band" if covered else
                 f"{len(outside)} flip(s) of the record lie outside the band of {band}, or the positives of one arm "
                 f"({live[0]} and {replayed[0]}) lie outside the bounds of the other: the band does not cover what two "
                 "decodes of one grid differ by")
    return {"counts": card["counts"], "agreement": {key: found[key] for key in counted},
            "flips": found["flips"], "positives": {"concurrent": live, "ai_only": replayed}}


def run_pairs(setup, grader):
    name, made, problems = "pairs", [], []
    base = {item.label.split("-")[0]: item for item in setup.of("dsp_only")}
    for arm in ("capture_only", "concurrent"):
        for item in setup.of(arm):
            other = base.get(item.label.split("-")[0])
            if other is None:
                continue
            found = demo.pair_blocks(other.rows, item.rows)
            made.append(found)
            problems += [f"{found['first']} against {found['second']}: {problem}" for problem in found["problems"]]
    joined, both, equal = (sum(found[key] for found in made) for key in ("joined", "both_decoded", "equal_bytes"))
    whole = made and not problems and joined == setup.opportunities * len(made) and equal == both
    grader.check(name, "decoded bytes", whole,
                 f"{len(made)} pairs of launches of one repetition, the tap off against the tap on: {joined} transport "
                 f"blocks joined by key, each offered the same original block in both arms; {both} decoded in both, "
                 f"{equal} of them to the same bytes by the evaluator's own digests; "
                 f"{sum(found['decoded_in_one'] for found in made)} decoded in one arm only. The tap and the sensor "
                 "change no decoded byte" if whole else "; ".join(problems[:3]) or "no pair of launches was joined")
    return {"pairs": made}


def run_faults(setup, grader):
    name, measured = "faults", {}
    for kind in setup.config["arms"]["faults"]:
        items = [item for item in setup.launches if item.fault == kind and item.rows is not None]
        if not items:
            grader.check(name, kind, False, f"the run holds no reduced launch with the fault {kind}")
            continue
        item = items[0]
        card, theirs = item.card, (setup.record.get("faults") or {}).get(kind) or {}
        jobs, backend = card["radio"]["jobs"], card["radio"]["backends"]["cuda"]
        o3 = card["observations"].get("o3") or {"ended": {}, "after_publication": {}, "eligible": None, "balanced": False}
        account = theirs.get("account") or {}
        same = (jobs["released"], backend["outcomes"]["decoded"]) == (theirs.get("released"), theirs.get("decoded")) \
            and all(o3["ended"].get(key) == account.get(key) for key in ("published", "dropped")) \
            and o3["after_publication"].get("pending") == account.get("pending")
        kept = jobs["offered"] == setup.opportunities == backend["scheduled"] \
            and backend["outcomes"]["not_dispatched"] >= jobs["outcomes"]["skipped"] and o3["balanced"] \
            and not card["reconciliation"]["problems"]
        sensing = card["sensing"].get("cusense_like")
        lost = sensing is not None and sensing["windows"]["scored"] == 0 \
            and sensing["windows"]["states"]["missing"] == sensing["windows"]["eligible"] > 0 \
            and sensing["presence"]["windows"]["target_present"]["timely_presence"]["numerator"] == 0 \
            and sensing["presence"]["windows"]["target_absent"]["false_alert_among_observed"]["value"] is None
        grader.check(name, kind, same and kept and lost,
                     f"{jobs['offered']} releases were offered and {jobs['released']} released: the "
                     f"{jobs['outcomes']['skipped']} skipped ones stay in the denominator as {backend['outcomes']['not_dispatched']} "
                     f"blocks that were never dispatched, and {said(jobs['within_allowance'])} jobs kept the allowance; "
                     f"{backend['outcomes']['decoded']} of {jobs['released']} released blocks decoded to their original "
                     f"bytes. Of {o3['eligible']} estimates {o3['ended'].get('published')} were published and "
                     f"{o3['ended'].get('dropped')} dropped, {o3['after_publication'].get('reclaimed')} reclaimed and "
                     f"{o3['after_publication'].get('pending')} pending: each is counted, as in the record. sense_host "
                     f"writes its decisions when it ends, and the one that was killed left none: "
                     f"{sensing['windows']['states']['missing']} of "
                     f"{sensing['windows']['eligible']} declared windows are missing, timely presence is "
                     f"{said(sensing['presence']['windows']['target_present']['timely_presence'])}, and the false-alert "
                     "share among scored windows is undefined, not zero" if same and kept and lost else
                     "the counts of the fault arm are not those of the record, a skipped release or a lost estimate left "
                     "its denominator, or a window without a decision was not counted as missing")
        measured[kind] = {"label": item.label, "counts": card["counts"]}
    return measured


def run_cold_start(setup, grader):
    name = "cold_start"
    items = [item for arm in RECEIVER_ARMS for item in setup.of(arm)]
    cold = demo.cold_start([item.rows for item in items], setup.cold_without())
    lead, theirs = cold["lead_in"], setup.record.get("cold_start") or {}
    if lead is None:
        used = cold["first_use_in_schedule"]
        grader.check(name, "apart", cold["label"] == "cold" and used >= len(items),
                     f"no lead-in: each of {len(items)} runs is labeled cold, and {used} releases are the first use of "
                     f"their receiver, {text(cold['first_use']['p50_us'])} us in the median. They are left out of the "
                     "service statistics and stay in every count of their schedule")
    else:
        decodes = len(items) * lead["releases"]
        first = cold["by_decode"].get("cuda") or [demo.summary([])]
        same = theirs.get("runs") == cold["runs"] and theirs.get("first_use_in_schedule") == cold["first_use_in_schedule"] \
            and len(theirs.get("by_decode_us") or []) == len(first) \
            and all(abs((mine["p50_us"] or 0.0) - (other["p50_us"] or 0.0)) <= setup.config["expect"]["read_back_tolerance_us"]
                    for mine, other in zip(first, theirs.get("by_decode_us") or []))
        whole = cold["decodes"] == decodes == cold["decoded"] and cold["first_use_in_schedule"] == 0 and cold["apart"]
        grader.check(name, "apart", whole and same,
                     f"the cold start is a row of its own, from pacing/lead_in.jsonl of {cold['runs']} runs: "
                     f"{cold['decoded']} of {cold['decodes']} decodes of the lead-in gave their original bytes, done "
                     f"{text(cold['before_first_release']['min_us'])} us or more before the first release. By decode, in "
                     f"the median: " + ", ".join(f"{text(found['p50_us'])}" for found in first)
                     + f" us. Behind it the first release of a schedule took "
                     f"{text(cold['first_release']['cuda']['p50_us'])} us. No release is the first use of its receiver, "
                     f"no decode of the lead-in is a sample of a statistic of the schedule, and the figures are those "
                     f"of `cold_start` in the record"
                     + ("" if not cold["loss_without_lead_in"] else
                        f". Without a lead-in the run {cold['loss_without_lead_in'].get('run')} lost "
                        f"{cold['loss_without_lead_in'].get('skipped_releases_per_run')} of "
                        f"{cold['loss_without_lead_in'].get('releases_per_run')} releases and "
                        f"{cold['loss_without_lead_in'].get('windows_lost_per_run')} of "
                        f"{cold['loss_without_lead_in'].get('windows_per_run')} windows per run")
                     if whole and same else
                     "a decode of the lead-in is missing, a release is the first use of its receiver, or the row is not "
                     "the one `cold_start` of the record holds")
        # ---- A join by key over both files would count an opportunity twice: it is refused.
        item = items[0]
        both = set(line["opportunity_id"] for line in item.output.lead_in) & set(line["opportunity_id"] for line in item.output.releases)
        refusals = []
        for joined in (item.output.releases + item.output.lead_in,
                       item.output.releases + [dict(item.output.releases[0])]):
            try:
                demo.reduce_radio(item.output.pacing, joined, item.output.records, item.checked, item.output.lead_in)
                refusals.append(None)
            except ScorecardError as error:
                refusals.append(str(error))
        grader.check(name, "one key, one release", len(both) == lead["releases"] and None not in refusals
                     and item.card["radio"]["jobs"]["offered"] == setup.opportunities,
                     f"in {item.label} the {len(item.output.lead_in)} decodes of the lead-in carry the keys of "
                     f"{len(both)} opportunities that are also released: joined by key over both files those would "
                     f"count twice. The scorecard counts {item.card['radio']['jobs']['offered']} releases for "
                     f"{setup.opportunities} opportunities, and refuses the joined files: \"{(refusals[0] or '')[:150]}\"")
    # ---- A cold run is never pooled with a warm one.
    item = items[0]
    other = dict(item.rows, label=f"{item.label}-other-lead-in",
                 radio=dict(item.rows["radio"], lead_in_decodes=[],
                            lead_in=None if lead is not None else {"releases": 1, "lead_us": 1}))
    other["cold"] = other["radio"]["lead_in"] is None
    try:
        demo.scorecard([item.rows, other])
        refusal = None
    except ScorecardError as error:
        refusal = str(error)
    grader.check(name, "never pooled", refusal is not None and "never pooled" in refusal,
                 f"the rows of {item.label} and the same rows {'without their' if lead is not None else 'with a'} lead-in "
                 f"are refused as one scorecard: \"{(refusal or '')[:200]}\"")
    return {"cold_start": cold}


def run_independent(setup, grader):
    name, where = "independent", setup.out / "recount"
    where.mkdir()
    reduced = [item for item in setup.launches if item.rows is not None]
    differences, names, failed = [], 0, []
    for item in reduced:
        request = where / f"{item.label}.request.json"
        write_json(request, item.request)
        done = subprocess.run([sys.executable, "-I", str(RECOUNT), "--request", str(request)], capture_output=True,
                              text=True, timeout=1800, check=False)
        if done.returncode != 0:
            failed.append(f"{item.label}: status {done.returncode}: {done.stderr.strip()[-300:]}")
            continue
        (where / f"{item.label}.json").write_text(done.stdout, encoding="ascii")
        counts = json.loads(done.stdout)["counts"]
        mine = item.card["counts"]
        found = demo.compare_counts(mine, counts, sorted(set(mine) | set(counts)))
        names += len(set(mine) & set(counts))
        differences += [f"{item.label}: {problem}" for problem in found]
    grader.check(name, "counts", reduced and not failed and not differences and names > 0,
                 f"evaluation/recount.py counted each of {len(reduced)} launches again from its raw files, in an "
                 f"interpreter of its own, with no code of the scorecard and of no reader: the two reductions name the "
                 f"same {names} integer counts and agree on every one" if reduced and not failed and not differences else
                 "; ".join((failed + differences)[:4]) or "no launch was counted")
    return {"launches": len(reduced), "names": names, "differences": differences, "failed": failed}


def undefined_problems(value, path="record"):
    """Every count without an eligible case that is stated as a number, anywhere in a record."""
    found = []
    if isinstance(value, dict):
        if {"numerator", "denominator", "value", "undefined"} <= set(value):
            if (value["denominator"] == 0) != (value["value"] is None) or (value["value"] is None) != bool(value["undefined"]):
                found.append(f"{path}: {value['numerator']} of {value['denominator']} is stated as {value['value']!r}")
        elif {"count", "p50_us", "undefined"} <= set(value):
            if (value["count"] == 0) != (value["p50_us"] is None) or (value["count"] == 0) != bool(value["undefined"]):
                found.append(f"{path}: a statistic of {value['count']} samples is stated as {value['p50_us']!r}")
        for key, item in value.items():
            found += undefined_problems(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found += undefined_problems(item, f"{path}[{index}]")
    return found


def count_undefined(value):
    if isinstance(value, dict):
        own = 1 if value.get("undefined") and ("value" in value or "count" in value or "eligible" in value) else 0
        return own + sum(count_undefined(item) for item in value.values())
    if isinstance(value, list):
        return sum(count_undefined(item) for item in value)
    return 0


def run_records(setup, grader, measured):
    name, config, levels = "records", setup.config, setup.levels
    reduced = [item for item in setup.launches if item.rows is not None]
    arms = {arm: pooled(setup, arm) for arm in config["arms"]["graded"] if setup.of(arm)}
    record = {
        "schema": demo.SCHEMA, "graded": False, "run_id": setup.out.name, "rehearsal": setup.rehearsal,
        "meaning": "the scorecard of the demonstration, reduced offline from the launches of a Sprint 4.1 run: releases, "
                   "completions, decisions and evaluator-only truth, joined by opportunity. Counts carry their "
                   "denominators. Deadlines and the allowance carry their status and grade nothing while they are "
                   "proposed. Latencies are valid for the host state of the run they were measured in",
        "control": measured.get("control"), "levels": levels, "levels_sha256": demo.levels_sha256(levels),
        "units": demo.UNITS,
        "clock": {"host": "the monotonic clock of the host: every release, mark and publication",
                  "radio": "T_c from slot 0 of the epoch: the first and the last contributing sample of a record",
                  "map": levels["clock_map"], "maps": demo.CLOCK_MAPS,
                  "standalone_replay": "ready_is_last_sample"},
        "opportunity": {"radio": "one offered release of the schedule, and one transport block per release and backend",
                        "sensing": "one declared window: one TDD period for the cuSense-like branch, one window of the "
                                   "specification for the delay-Doppler branch",
                        "episode": demo.SELECTION},
        "arms": arms, "launches": {item.label: item.card for item in reduced},
        "faults": {item.fault: item.label for item in reduced if item.fault is not None},
        "cold_start": (measured.get("cold_start") or {}).get("cold_start"),
        "decisions": (measured.get("standalone") or {}).get("agreement"),
        "pairs": (measured.get("pairs") or {}).get("pairs"), "independent": measured.get("independent"),
        "truth": {"evaluator_only": True, "file": "truth.json", "set_id": setup.table["set_id"],
                  "realizations": len(setup.truth)},
        "load": {"scripted": True, "core_network": "none: no UE, no 5GC and no PRACH procedure is attached"}}
    write_json(setup.out / RECORD_FILE, record)
    lacking = [arm for arm in config["arms"]["graded"] if arm not in arms]
    grader.check(name, "record", not lacking and record["graded"] is False,
                 f"{RECORD_FILE} holds the pooled scorecard of {len(arms)} arms and the scorecard of each of "
                 f"{len(reduced)} launches, with the service levels ({levels['status']}), the clock map, the units, the "
                 "opportunity of every count and the flat integer counts that a KPI stream has to equal; nothing of it "
                 "is graded" if not lacking else f"{RECORD_FILE} lacks the arm(s) {', '.join(lacking)}")
    wrong = undefined_problems(record)
    held = count_undefined(record)
    grader.check(name, "undefined", not wrong and held > 0,
                 f"{held} counts and statistics of the record have no eligible case, as the detection rate of an arm "
                 "without a sensor's decision and the latency of a window that was never scored: each is stated as "
                 "undefined with its reason, and none as zero or one" if not wrong and held > 0 else
                 "; ".join(wrong[:3]) or "no count of the record is undefined: the fault arms were not reduced")
    return {"arms": sorted(arms), "launches": len(reduced), "undefined": held}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for the run")
    parser.add_argument("--s41-run", required=True, type=Path, help="run directory of the accepted Sprint 4.1 gate")
    parser.add_argument("--rehearsal", action="store_true",
                        help="development host: a rehearsed Sprint 4.1 run stands in for an accepted one; the hardware "
                             "gate stays open")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.exit(2, f"demo_scorecard: {args.output_dir} already exists. Evidence is never overwritten.\n")
    try:
        from ocudu_cuda_isac.episodes import cusense_frontend as frontend
        from ocudu_cuda_isac.episodes import presence_head as split
        from ocudu_cuda_isac.sensing import cusense, presence
    except ImportError as error:
        parser.exit(2, f"demo_scorecard: the gate needs NumPy and PyTorch in this interpreter: {error}\n")
    try:
        config = load_config(args.config)
        s41_run = args.s41_run.resolve()
        nested = s41_run / config["control"]["mps_pacing"]
        if not (s41_run / "grade.json").is_file() and not (nested / "grade.json").is_file():
            raise ConfigError(f"{args.s41_run} holds no grade of the Sprint 4.1 driver: name the run directory of "
                              "'make accept-s4.1'")
    except ConfigError as error:
        parser.exit(2, f"demo_scorecard: {error}\n")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    setup = Setup(config, out, args.rehearsal)
    setup.readers = {"cusense": cusense, "presence": presence, "frontend": frontend, "split": split}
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

    measured["control"] = guarded("control", lambda: run_control(setup, grader, s41_run), {})
    if not passed("control"):
        blocked(CASES[1:], "the Sprint 4.1 run, its plans, the levels or the truth do not hold what this case builds on")
    else:
        measured["reduce"] = guarded("reduce", lambda: run_reduce(setup, grader), {})
        if not passed("reduce"):
            blocked(CASES[2:], "a launch of the run was not reduced, or an opportunity does not reconcile: nothing is "
                               "compared")
        else:
            measured["dsp_only"] = guarded("dsp_only", lambda: run_dsp_only(setup, grader), {})
            measured["capture_only"] = guarded("capture_only", lambda: run_capture_only(setup, grader), {})
            measured["concurrent"] = guarded("concurrent", lambda: run_concurrent(setup, grader), {})
            measured["standalone"] = guarded("standalone", lambda: run_standalone(setup, grader), {})
            measured["pairs"] = guarded("pairs", lambda: run_pairs(setup, grader), {})
            measured["faults"] = guarded("faults", lambda: run_faults(setup, grader), {})
            measured["cold_start"] = guarded("cold_start", lambda: run_cold_start(setup, grader), {})
            measured["independent"] = guarded("independent", lambda: run_independent(setup, grader), {})
            measured["records"] = guarded("records", lambda: run_records(setup, grader, measured), {})

    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in CASES if passed(case)]
    whole = not failed and len(passed_cases) == len(CASES)
    control = (measured.get("control") or {}).get("s41_grade") or {}
    real = control.get("hardware_gate") == "closed" and control.get("rehearsal") is False
    gate = "closed" if whole and real and not args.rehearsal else \
        "open: a rehearsal reduces a stand-in run, whose marks lie on the clock of a double" if args.rehearsal else "open"
    grade = {"schema": GRADE_SCHEMA, "selector": "demo_scorecard", "run_id": out.name, "cases": len(CASES),
             "cases_passed": len(passed_cases), "cases_failed": len(CASES) - len(passed_cases),
             "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
             "judgment": "pass" if whole else "fail", "hardware_gate": gate, "rehearsal": args.rehearsal,
             "reason": "every check of every case passed" if not failed else
                       f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
             "s41_run": s41_run.name, "levels_status": config["service_levels"]["status"],
             "levels_sha256": demo.levels_sha256(config["service_levels"]),
             "clock_map": config["service_levels"]["clock_map"],
             "graded_latency": "none: the deadlines and the allowance are proposed until Sprint 4.6 calibrates them",
             "results": grader.results}
    write_json(out / "grade.json", grade)
    write_json(out / "comparison.json", measured)
    (out / "grade.txt").write_text("\n".join(grader.lines) + "\n", encoding="ascii")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/demo_scorecard/v1", "run_id": out.name, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": shlex.join([sys.executable, *sys.argv]), "config": config, "config_sha256": digest(args.config),
        "s41_run": str(s41_run), "s41_driver_output": None if setup.control is None else str(setup.control),
        "s35_run": None if setup.manifest is None else setup.manifest.get("s35_run"), "rehearsal": args.rehearsal,
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "driver_sha256": digest(__file__), "scorecard_sha256": digest(ROOT / "src/ocudu_cuda_isac/evaluation/demo.py"),
        "recount_sha256": digest(RECOUNT),
        "launches": [{"label": item.label, "arm": item.arm, "control": item.control, "fault": item.fault,
                      "sharing": item.sharing, "reduced": item.rows is not None, "problems": item.problems}
                     for item in setup.launches],
        "axes": {"split": "staged_harness", "receiver_stage": "o3_native_estimate, with o2_pilot_ls beside it",
                 "ue_realization": "replayed channel, no UE", "host_stack": "DeepSig-OCUDU", "placement": "one_spark",
                 "gpu_sharing": "mps_default", "runtime": "native", "model": "cusense_cnn",
                 "evaluation": "offline, after the run: no process of this gate holds a CUDA context"},
        "files": [name for name in (RECORD_FILE, "truth.json", "grade.json", "grade.txt", "comparison.json")
                  if (out / name).is_file()]})
    print(f"demo_scorecard: {grade['cases_passed']} of {grade['cases']} cases, {grade['checks_passed']} of "
          f"{grade['checks']} checks, judgment {grade['judgment']}, hardware gate {gate.split(':')[0]} "
          f"({out / 'grade.json'})")
    return 0 if whole else 1


if __name__ == "__main__":
    sys.exit(main())
