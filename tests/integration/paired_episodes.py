#!/usr/bin/env python3
"""Implementation index I-03 integration driver (selector paired_episodes). A command of the gate, not part of unit discovery.

It closes the research sets of the workshop paper in two modes, which the configuration names.

Mode probe, the quick check (configs/integration/paired_episodes_check.json). The budget is
reviewed before the trace, so the first run of the step writes the budget and stops:

  configs    the six set configurations on one list of trajectories, in the room of the
             demonstration, on the slots that the profile of each cell names
  probe      a probe of every set, traced on this host with the accepted exporter: one episode
             on each of six trajectories and two TDD periods, through the three clutter states
             and the three noise levels. Every entry is verified by the accepted reader, with
             the analytic checks that Sprint 2.2 accepted. It measures the time per opportunity
  budget     set_budget.json: for every set the trajectories and episodes of each group, the
             opportunities, the bytes, the time estimated from the probe, and for each chain its
             eligible validation negatives with the target they resolve by rule 2
  index      the split, the window index, the fit manifest, the coverage of each stage and the
             parameter table, on the probes: the tools of the acceptance, run once on this host
  refusals   seeded faults, each of which must be refused

Mode sets, the acceptance (configs/integration/paired_episodes.json), after the budget was
approved and the sets were traced with scripts/research_sets.py:

  configs    as above
  budget     the budget of the tree, bound by the recorded approval
  sets       every file of the six traced sets against its manifests, hash by hash, the counts
             against the approved budget, and the analytic checks on one entry of each set
  index      episode_index.json, splits.json, window_index.jsonl, fit_manifest.json,
             stage_coverage.json and the parameter table, on the traced sets
  refusals   as above

    python tests/integration/paired_episodes.py --config configs/integration/paired_episodes_check.json \\
        --output-dir results/runs/i03-check-spark-001/paired_episodes
    python tests/integration/paired_episodes.py --config configs/integration/paired_episodes.json --plan

The output directory must be new. --plan resolves the configuration, the sets with their registry
entries and every input by its hash, launches nothing and writes nothing. The windows of held_out
and of reserve are not cut here: the protocol is a draft, and a reader refuses both groups. The
exit status is 0 only when every check of every case passed. The hardware gate is closed where
the probes were traced on this host, or where the six sets of this host were verified.
"""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import cell as cells  # noqa: E402
from ocudu_cuda_isac.episodes import episode as episodes  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.episodes import research_set as research  # noqa: E402
from ocudu_cuda_isac.episodes import rt_channel  # noqa: E402
from ocudu_cuda_isac.episodes import schedule as schedules  # noqa: E402
from ocudu_cuda_isac.episodes.research_set import ResearchError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.sensing import windows  # noqa: E402
from ocudu_cuda_isac.sensing.windows import WindowError  # noqa: E402
import research_sets  # noqa: E402

GRADE_SCHEMA = "integration-grade/v1"
SELECTOR, INDEX = "paired_episodes", "I-03"
CASES = {"probe": ("configs", "probe", "budget", "index", "refusals"),
         "sets": ("configs", "budget", "sets", "index", "refusals")}
OPEN = ws.OPEN_GROUPS


def digest(path):
    return research.file_sha256(path)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def gigabytes(count):
    return f"{count / 1e9:.2f} GB"


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {detail}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def refused(action, errors=(ResearchError, WindowError)):
    """The message of the refusal that an action raises, or None where it is not refused."""
    try:
        action()
    except errors as error:
        return str(error)
    return None


def demonstration_room_sha256(scene):
    """The hash that the accepted exporter records for the room of the demonstration."""
    with tempfile.TemporaryDirectory() as temporary:
        files = rt_channel.room_files(Path(temporary) / "room", scene)
    return hashlib.sha256("".join(f"{name}:{value}\n" for name, value in sorted(files.items())).encode("ascii")).hexdigest()


# ---------------------------------------------------------------- configs
def run_configs(setup, grader):
    case, config, expect = "configs", setup["config"], setup["config"]["expect"]
    found = research_sets.load_sets(config)
    setup["sets"] = found
    common = found[0].common
    pairs = sorted((item.kind, item.cell) for item in found)
    grader.check(case, "six sets", len(found) == expect["sets"] and len({item.common_sha256 for item in found}) == 1
                 and pairs == sorted((kind, cell) for kind in expect["kinds"] for cell in expect["cells"]),
                 f"{len(found)} set configurations, one of each kind ({', '.join(expect['kinds'])}) at each cell "
                 f"({', '.join(expect['cells'])}), on one list of trajectories: {found[0].common_path.name} "
                 f"{found[0].common_sha256[:16]}")
    demonstration = json.loads((ROOT / config["demonstration_set"]).read_text(encoding="ascii"))
    departs = research.same_room(common, demonstration)
    grader.check(case, "room of the demonstration", not departs and common["scene_entry"] == "demo_room",
                 "the scene, the endpoints, the array, the target, the solver, the area and the position grid are those "
                 f"of {config['demonstration_set']}, value for value" if not departs else
                 f"the common file departs from the demonstration set in {', '.join(departs)}")
    groups = {group: [t["id"] for t in common["trajectories"] if t["group"] == group] for group in research.GROUPS}
    levels, states = common["noise"]["levels_snr_db"], list(common["clutter"])
    seen = {}
    for item in found:
        for entry in research.plan(item):
            if entry["group"] in OPEN:
                seen.setdefault((item.set_id, entry["group"]), set()).add(entry["condition"]["index"])
    whole = all(len(value) == len(levels) * len(states) for value in seen.values())
    grader.check(case, "declared variation", len(levels) == expect["noise_levels"] and len(states) == expect["clutter_states"]
                 and len(groups["training"]) > expect["training_trajectories_more_than"] and groups["reserve"] and whole,
                 f"noise at {len(levels)} levels ({', '.join(f'{level:g}' for level in levels)} dB), {len(states)} clutter "
                 f"states ({', '.join(states)}), and " + ", ".join(f"{len(groups[group])} {group}" for group in research.GROUPS)
                 + f" trajectories, where the demonstration had {expect['training_trajectories_more_than']} of training; "
                 "the training and the validation group of every set hold all nine conditions")
    slots = all(item.slots == expect["slots"][item.kind] and item.periods == expect["periods"][item.kind] for item in found)
    grader.check(case, "slots", slots, "; ".join(
        f"{kind}: {expect['periods'][kind]} TDD periods on slot(s) {expect['slots'][kind]}" for kind in expect["kinds"])
        + ", as the profile of each cell names them for the sources of the set")
    protocol = ws.load_json(ROOT / config["records"] / ws.PROTOCOL_FILE)
    setup["protocol"] = protocol
    wide, held = [], []
    for item in found:
        plans = research.plan(item)
        shape = episodes.shapes(plans[0]["schedule"])[0]
        wide.append(shape[-1] == cells.derived(item.profile)["subcarriers"] and shape[-2] == 14)
        held.append(protocol["cell_profiles"][item.cell]["sha256"] == cells.file_sha256(cells.path_of(item.cell)))
    grader.check(case, "whole carrier", all(wide),
                 "the arrays of an opportunity cover every subcarrier of the carrier and the fourteen symbols of its slot "
                 "in every set, whatever the grant: "
                 + ", ".join(f"{item.set_id} {cells.derived(item.profile)['subcarriers']}" for item in found))
    grader.check(case, "profiles", all(held),
                 "the profile of each cell has the hash that the draft of protocol W holds for it: a profile does not "
                 "change once a set is traced against it")
    across = []
    for kind in expect["kinds"]:
        first, second = (research.plan(item) for item in found if item.kind == kind)
        across.append([(a["pair_key"], a["condition"], a["group"]) for a in first]
                      == [(b["pair_key"], b["condition"], b["group"]) for b in second])
    grader.check(case, "pairs across the cells", all(across),
                 "an episode of demo_20mhz and the episode of ota_100mhz with its pair key hold the same walk, the same "
                 "times, the same group and the same condition, in every kind of set")
    return True


# ---------------------------------------------------------------- probe
def run_probe(setup, grader):
    case, config, out = "probe", setup["config"], setup["out"]
    tolerance, timing, found, facts = config["tolerance"], {}, {}, []
    problems, opportunities = [], 0
    (out / "probe").mkdir()
    for item in setup["sets"]:
        probe = item.subset(config["probe"]["trajectories"], config["probe"]["periods"])
        directory = out / "probe" / probe.set_id
        research.trace_set(probe, directory, config["variant"])
        manifest, verified = research.verify_set(directory, config["verify_workers"])
        found[item.set_id] = (directory, manifest, verified)
        timing[item.set_id] = manifest["trace"]["seconds_per_opportunity"]
        opportunities += manifest["counts"]["opportunities"]
        for row in manifest["episodes"]:
            wrong, fact = research.check_entry(directory, row, tolerance)
            entry = json.loads((directory / row["directory"] / "manifest.json").read_text(encoding="ascii"))
            fact.update(set_id=item.set_id, group=row["group"], a_sha256=row["files"]["a_h.npy"]["sha256"],
                        reference_power=entry["calibration"]["reference_power"],
                        one_noise=entry["cases"][0]["w"] == entry["cases"][1]["w"],
                        slots=sorted({opportunity["slot"] % 10 for opportunity in entry["opportunities"]}),
                        labels=entry["labels"]["trace"])
            facts.append(fact)
            problems += [f"{item.set_id} {row['episode_id']}: {text}" for text in wrong]
    setup["found"], setup["timing"] = found, timing
    write_json(out / "probe.json", {"schema": "research-set-probe/v1", "timing_seconds_per_opportunity": timing,
                                    "entries": facts})
    grader.check(case, "trace", len(found) == len(setup["sets"]),
                 f"{len(found)} probes traced on this host with the accepted exporter, variant {config['variant']}: "
                 f"{len(facts)} matched pairs and {opportunities} opportunities, every file verified by its hash and every "
                 "entry by the accepted reader of the episode contract")
    direct, solver = max(fact["direct_error"] for fact in facts), max(fact["solver_error"] for fact in facts)
    fewest = min(fact["scattered_paths"][0] for fact in facts)
    grader.check(case, "analytic checks", not problems,
                 f"the checks that Sprint 2.2 accepted hold on every entry: the shortest path of the target-absent case "
                 f"has the free-space delay, gain and per-element phase within {direct:.1e}, at least {fewest} scattered "
                 f"path(s) at every opportunity, Paths.cfr agreement {solver:.1e}" if not problems else problems[0])
    states = {}
    for fact in facts:
        states.setdefault(fact["clutter"], set()).add(fact["scene_sha256"])
    empty = next(name for name, state in setup["sets"][0].common["clutter"].items() if not state["objects"])
    room = demonstration_room_sha256(setup["sets"][0].common["scene"])
    distinct = len({next(iter(value)) for value in states.values()}) == len(states) and all(len(v) == 1 for v in states.values())
    # The same walk in another clutter state does not exist in a probe, so the channels are compared by what the
    # static scene gives the target-absent case: its reference power at one cell.
    powers = {}
    for fact in facts:
        if fact["set_id"] == setup["sets"][0].set_id:
            powers.setdefault(fact["clutter"], fact["reference_power"])
    grader.check(case, "clutter", len(states) == research.CLUTTER_STATES and distinct and states.get(empty) == {room}
                 and len(set(powers.values())) == len(powers),
                 f"{len(states)} clutter states give {len(states)} static scenes; {empty} has the hash of the room of the "
                 f"demonstration, {room[:16]}; the target-absent channel differs between the states (reference power "
                 + ", ".join(f"{name} {value:.4e}" for name, value in sorted(powers.items())) + ")")
    noise = all(abs(fact["sigma"] ** 2 * 10 ** (fact["snr_db"] / 10) - fact["reference_power"])
                <= 1e-9 * fact["reference_power"] for fact in facts)
    levels = sorted({fact["snr_db"] for fact in facts})
    grader.check(case, "noise and pairs", noise and all(fact["one_noise"] for fact in facts)
                 and len(levels) == research.NOISE_LEVELS,
                 f"the noise of every entry has the power that its level states against the target-absent channel, at "
                 f"{', '.join(f'{level:g}' for level in levels)} dB, and both members of every pair share one noise file")
    further = [fact for fact in facts if fact["set_id"].startswith("ws_sources")]
    wanted = config["expect"]["slots"]["sources"]
    directions = further[0]["labels"]["slots"] if further else {}
    grader.check(case, "slots of the further sources", bool(further) and all(fact["slots"] == wanted for fact in further)
                 and all(fact["labels"]["cell_pattern"] == setup["sets"][0].cell_pattern for fact in further),
                 f"a set of the further sources is traced on the slots {wanted}; its labels state the duplex pattern of "
                 f"the cell, {setup['sets'][0].cell_pattern}, and for each slot its direction and its sources: "
                 + ", ".join(f"{slot} {entry['cell_direction']} {'+'.join(entry['sources'])}"
                             for slot, entry in sorted(directions.items(), key=lambda pair: int(pair[0]))))
    grader.note(case, "time per opportunity on this host, steady state: "
                + ", ".join(f"{name} {value:.3f} s" for name, value in timing.items()))
    return True


# ---------------------------------------------------------------- budget
def run_budget(setup, grader):
    case, config, out, mode = "budget", setup["config"], setup["out"], setup["config"]["mode"]
    timing = setup.get("timing")
    if mode == "sets":
        timing = {}
        for item in setup["sets"]:
            state, directory = research_sets.state_of(config, item)
            if state == "traced":
                timing[item.set_id] = research.load_manifest(directory)["trace"]["seconds_per_opportunity"]
        timing = timing if len(timing) == len(setup["sets"]) else None
    record = research_sets.make_budget(config, setup["sets"], timing)
    setup["budget"] = record
    write_json(out / "set_budget.json", record)
    (out / "set_budget.txt").write_text("\n".join(research_sets.budget_lines(record)) + "\n", encoding="ascii")
    total = record["total"]
    hours = "not estimated" if total["hours_one_process"] is None else f"{total['hours_one_process']:.1f} h in one process"
    grader.check(case, "bound", total["within_bytes"] and total["within_hours"] is not False,
                 f"{total['episodes']} matched pairs and {total['opportunities']} opportunities in six sets hold "
                 f"{gigabytes(total['bytes'])} of {gigabytes(record['bound']['bytes'])}, traced in {hours} of "
                 f"{record['bound']['hours']:g} h; {total['cut_trajectories']} trajectories were cut to fit "
                 "(set_budget.json, set_budget.txt)")
    for row in record["sets"]:
        counts = row["episodes"]
        grader.note(case, f"{row['set_id']}: " + ", ".join(f"{counts[group]} {group}" for group in research.GROUPS)
                    + f" pairs, {row['opportunities']} opportunities, {gigabytes(row['bytes'])}"
                    + (f", cut: {', '.join(row['excluded_trajectories'])}" if row["excluded_trajectories"] else ""))
    low = [row for row in record["sets"] if row["training_coverage"]["fraction"] < row["training_coverage"]["minimum_fraction"]]
    grader.check(case, "training coverage", not low, "the training trajectories visit "
                 + ", ".join(f"{row['training_coverage']['visited']} ({row['set_id']})" for row in record["sets"])
                 + f" of {record['sets'][0]['training_coverage']['cells']} cells of the position grid, stated before a "
                   "ray is traced")
    none = [f"{row['set_id']} {entry['label']}" for row in record["sets"] for entry in row["negatives"]
            if entry["operating_point"]["resolved_target"] is None]
    met = sum(entry["operating_point"]["meets"] for row in record["sets"] for entry in row["negatives"])
    arms = sum(len(row["negatives"]) for row in record["sets"])
    grader.check(case, "operating point", not none,
                 f"every chain of every set has its eligible validation negatives stated with the target they resolve by "
                 f"rule 2: {met} of {arms} resolve {record['operating_point']['target']:g}" if not none else
                 f"{none[0]} has fewer validation negatives than expected alerts and resolves no target")
    for text in record["operating_point"]["below_target"]:
        grader.note(case, f"below the target, to review: {text}; such an arm is reported at that target and is not ranked "
                          "beside the others")
    approval = research_sets.read_approval(config)
    reason = None if approval is None else refused(lambda: research.check_approval(approval, record))
    if mode == "sets":
        grader.check(case, "approval", approval is not None and reason is None,
                     f"the budget of the tree, plan {record['plan_sha256'][:16]}, is the one that "
                     f"{approval['approved_by']} approved at {approval['utc']} ({config['approval']})"
                     if approval is not None and reason is None else
                     (reason or f"{config['approval']} does not exist: the budget is not approved and no set is traced"))
    else:
        host = record.get("host", {})
        grader.check(case, "free disk", host.get("fits_free_disk") is True,
                     f"{gigabytes(host.get('free_bytes', 0))} are free at {config['data_root']}, and the sets need "
                     f"{gigabytes(total['bytes'])}")
        if approval is not None and reason is None:
            grader.note(case, f"this budget is approved already, by {approval['approved_by']} at {approval['utc']}")
        else:
            grader.note(case, "the step stops here until the budget is reviewed: read set_budget.txt of this run, then "
                              "record the approval with scripts/research_sets.py approve --budget "
                              "<this run>/paired_episodes/set_budget.json --by NAME, and trace with "
                              "scripts/research_sets.py trace" + (f" (an approval of another plan is recorded: {reason})"
                                                                  if reason else ""))
    return record


# ---------------------------------------------------------------- sets
def run_sets(setup, grader):
    case, config = "sets", setup["config"]
    record, approval = setup.get("budget"), research_sets.read_approval(config)
    found, missing, facts, wrong = {}, [], [], []
    for item in setup["sets"]:
        state, directory = research_sets.state_of(config, item)
        if state != "traced":
            missing.append(f"{item.set_id} ({state})")
            continue
        manifest, verified = research.verify_set(directory, config["verify_workers"])
        found[item.set_id] = (directory, manifest, verified)
    setup["found"] = found
    if missing:
        grader.check(case, "traced", False, f"not traced on this host: {', '.join(missing)}. Trace the approved sets with "
                                            "scripts/research_sets.py trace, then run the gate again")
        return None
    total = sum(verified["bytes"] for _, _, verified in found.values())
    files = sum(verified["files"] for _, _, verified in found.values())
    seconds = sum(verified["seconds"] for _, _, verified in found.values())
    grader.check(case, "every hash", True,
                 f"{files} files of {sum(v['episodes'] for _, _, v in found.values())} episodes in six sets, "
                 f"{gigabytes(total)}, have the size and the SHA-256 of their manifests, computed again in {seconds:.0f} s")
    rows = {row["set_id"]: row for row in record["sets"]} if record else {}
    for item in setup["sets"]:
        directory, manifest, _ = found[item.set_id]
        row = rows.get(item.set_id, {})
        excluded = research.excluded_of(approval, item.set_id) if approval and item.set_id in approval.get("sets", {}) else ()
        planned = [entry["episode_id"] for entry in research.plan(item, excluded)]
        same = manifest["config_sha256"] == item.config_sha256 and manifest["common_sha256"] == item.common_sha256 \
            and manifest["profile_sha256"] == cells.profile_sha256(item.profile) and manifest["probe_of"] is None
        counted = manifest["counts"]["by_group"] == row.get("episodes") and manifest["counts"]["bytes"] == row.get("bytes") \
            and manifest["counts"]["opportunities"] == row.get("opportunities") \
            and [entry["episode_id"] for entry in manifest["episodes"]] == planned
        if not same:
            wrong.append(f"{item.set_id} was traced from another configuration, common file or profile than the tree holds")
        if not counted:
            wrong.append(f"{item.set_id} does not hold the episodes, the opportunities and the bytes of the approved budget")
    grader.check(case, "counts", not wrong,
                 "every set holds the episodes of its plan in order, with the counts by group, the opportunities and the "
                 "bytes of the approved budget, and was traced from the configurations and the profiles of this tree: "
                 + ", ".join(f"{name} {manifest['counts']['episodes']}" for name, (_, manifest, _) in found.items())
                 if not wrong else wrong[0])
    problems = []
    for item in setup["sets"]:
        directory, manifest, _ = found[item.set_id]
        row = next(entry for entry in manifest["episodes"] if entry["group"] == "validation")
        bad, fact = research.check_entry(directory, row, config["tolerance"])
        fact["set_id"] = item.set_id
        facts.append(fact)
        problems += [f"{item.set_id} {row['episode_id']}: {text}" for text in bad]
    grader.check(case, "analytic checks", not problems,
                 "on one validation entry of each set, opened by the accepted reader, the checks that Sprint 2.2 accepted "
                 f"hold: direct path within {max(fact['direct_error'] for fact in facts):.1e}, Paths.cfr agreement "
                 f"{max(fact['solver_error'] for fact in facts):.1e}, at least "
                 f"{min(fact['scattered_paths'][0] for fact in facts)} scattered path(s)" if not problems else problems[0])
    conditions = all(len({(row["condition"]["clutter"], row["condition"]["snr_db"]) for row in manifest["episodes"]
                          if row["group"] == group}) == research.NOISE_LEVELS * research.CLUTTER_STATES
                     for _, manifest, _ in found.values() for group in OPEN)
    ratios = [row["scattered_to_direct_db"] for _, manifest, _ in found.values() for row in manifest["episodes"]
              if row["group"] in OPEN]
    grader.check(case, "conditions", conditions,
                 "the training and the validation group of every set hold the three noise levels in each of the three "
                 f"clutter states; scattered to background power per resource element {min(ratios):.1f} to "
                 f"{max(ratios):.1f} dB (episode medians of the open groups)")
    write_json(setup["out"] / "set_entries.json", {"schema": "research-set-entries/v1", "entries": facts})
    return found


# ---------------------------------------------------------------- index
def run_index(setup, grader):
    case, out, found, protocol = "index", setup["out"], setup.get("found") or {}, setup["protocol"]
    if len(found) != len(setup["sets"]):
        grader.check(case, "sets", False, "the sets of this run are not all there: no index is written")
        return None
    manifests = [manifest for _, manifest, _ in found.values()]
    index = research.episode_index(found)
    write_json(out / "episode_index.json", index)
    splits = windows.split(manifests)
    write_json(out / "splits.json", splits)
    shuffled = []
    for manifest in manifests:
        turned = copy.deepcopy(manifest)
        turned["episodes"].reverse()
        shuffled.append(turned)
    grader.check(case, "split", windows.split(list(reversed(shuffled)))["sha256"] == splits["sha256"],
                 f"splits.json {splits['sha256'][:16]}: " + ", ".join(
                     f"{len(splits['trajectories'][group])} {group}" for group in research.GROUPS)
                 + " trajectories, split before a window is cut, both members of every pair in one group; the manifests "
                   "in another order give the same record")
    write_json(out / "fit_manifest.json", windows.fit_manifest(manifests, splits))
    cut, account, closed = [], {"complete": 0, "incomplete": 0, "periods_outside_a_window": 0}, {}
    denominator = {}
    for set_id, (directory, manifest, _) in found.items():
        cache = {}

        def opportunities_of(row, directory=directory, cache=cache):
            if row["episode_id"] not in cache:
                cache[row["episode_id"]] = json.loads((directory / row["directory"] / "manifest.json")
                                                      .read_text(encoding="ascii"))["opportunities"]
            return cache[row["episode_id"]]

        rows = [row for group in OPEN for row in research.rows_of(manifest, group, protocol)]
        made, counted = windows.cut(manifest, rows, opportunities_of)
        cut += made
        for key in account:
            account[key] += counted[key]
        denominator[set_id] = len(windows.CASES) * sum(row["opportunities"] for row in rows)
        closed[set_id] = {group: manifest["counts"]["by_group"][group] for group in research.GROUPS if group not in OPEN}
    lines = windows.index_lines(cut)
    (out / "window_index.jsonl").write_bytes(lines)
    negatives = windows.negatives(cut)
    wanted = {}
    if setup.get("budget") and setup["config"]["mode"] == "sets":
        for row in setup["budget"]["sets"]:
            for entry in row["negatives"]:
                if entry["unit"] == "window":
                    wanted[row["set_id"]] = entry["eligible_validation_negatives"]
    agree = all(count == wanted[name] for (name, _), count in negatives.items() if name in wanted)
    per_set = [(name, min(count for (owner, _), count in negatives.items() if owner == name),
                max(count for (owner, _), count in negatives.items() if owner == name))
               for name in sorted({owner for owner, _ in negatives})]
    grader.check(case, "window index", bool(cut) and account["incomplete"] == 0 and agree,
                 f"window_index.jsonl {hashlib.sha256(lines).hexdigest()[:16]}: {len(cut)} complete windows of the groups "
                 f"{' and '.join(OPEN)}, none incomplete; target-absent validation windows per stream of each set: "
                 + ", ".join(f"{name} {low}" if low == high else f"{name} {low} to {high}"
                             for name, low, high in per_set)
                 + ("; they are the eligible validation negatives of the budget" if wanted else ""))
    grader.note(case, "the windows of held_out and of reserve are not cut: the protocol is a draft, and a reader refuses "
                      "both groups. Their episodes: " + ", ".join(
                          f"{name} {counts['held_out']}+{counts['reserve']}" for name, counts in closed.items()))
    produced, stages, joined = {}, {}, []
    for set_id, (directory, manifest, _) in found.items():
        row = next(entry for entry in manifest["episodes"] if entry["group"] == "validation")
        # The entry was verified by its hashes, and one entry of the set by the accepted reader: here the
        # schedule alone is built again from the records of the entry, and no array is scanned a second time.
        stored = json.loads((directory / row["directory"] / "manifest.json").read_text(encoding="ascii"))
        schedule = schedules.build(stored["schedule"], grants.build(stored["grant"]))
        keys, rows = [], []
        for opportunity in schedule.opportunities:
            key = (row["episode_id"], opportunity.grant.grant_id, opportunity.slot_start_tc)
            keys.append(key)
            rows.append({"episode": key[0], "grant": key[1], "time_tc": key[2],
                         "support": windows.support_of(opportunity.grant),
                         "inputs": {"h": row["files"]["a_h.npy"]["sha256"], "w": row["files"]["w.npy"]["sha256"]}})
        result = windows.join({windows.TRUTH_STAGE: rows}, keys)
        values = windows.o0_reference(directory / row["directory"], "a", 0, schedule.opportunities[0].grant.pilot_index)
        joined.append((set_id, result["joined"], result["of"], result["rows"][0]["support_elements"], values.shape))
        stages[set_id] = windows.coverage(range(denominator[set_id]), {windows.TRUTH_STAGE: denominator[set_id]})
        produced[set_id] = {"denominator": denominator[set_id],
                            "denominator_is": "the opportunities of the training and validation episodes, both cases",
                            "stages": stages[set_id],
                            "note": "O0 is the stored channel on the pilot elements, held by hash for every opportunity. "
                                    "O1, O2 and O3 are produced by the replay of the set: I-06 for PUSCH, I-07 for SRS "
                                    "and I-09 for the further sources"}
    write_json(out / "stage_coverage.json", {"schema": "research-stage-coverage/v1", "index": INDEX, "sets": produced})
    good = all(count == total and total > 0 and shape[0] == 4 and shape[1] == elements
               for _, count, total, elements, shape in joined)
    grader.check(case, "join and coverage", good,
                 "stage_coverage.json: O0 covers " + ", ".join(
                     f"{value['stages'][windows.TRUTH_STAGE]['present']} of {value['denominator']} ({name})"
                     for name, value in produced.items())
                 + " opportunities, and the three receiver stages 0 of the same denominators until their replay; one "
                   "validation entry of each set joins by episode, grant and time on its pilot support: "
                 + ", ".join(f"{name} {count} of {total} on {elements} pilots" for name, count, total, elements, _ in joined))
    record = research.parameters(setup["sets"])
    write_json(out / "generator_parameters.json", record)
    (out / "generator_parameters.md").write_text(research.parameters_markdown(record), encoding="ascii")
    grader.check(case, "records", len(index["sets"]) == len(found) and len(record["rows"]) >= 11,
                 f"episode_index.json: {index['total']['sets']} sets, {index['total']['episodes']} matched pairs, "
                 f"{index['total']['opportunities']} opportunities, {gigabytes(index['total']['bytes'])}, each set with "
                 "its hash, its axes, its software and its solver settings; fit_manifest.json names the training group "
                 f"alone; generator_parameters.md holds the {len(record['rows'])} rows that the paper prints")
    return {"index": index, "splits": splits}


# ---------------------------------------------------------------- refusals
def run_refusals(setup, grader):
    case, out, protocol, found = "refusals", setup["out"], setup["protocol"], setup.get("found") or {}
    first = setup["sets"][0]
    common = json.loads(first.common_path.read_text(encoding="ascii"))
    results = {}
    with tempfile.TemporaryDirectory() as temporary:
        twice = copy.deepcopy(common)
        twice["trajectories"].append(dict(twice["trajectories"][0], group="held_out"))
        path = Path(temporary) / "common.json"
        path.write_text(json.dumps(twice), encoding="ascii")
        results["a trajectory that two groups name"] = refused(lambda: research.load_common(path))
    rows = [{"set": "s", "episode": "e", "case": "a", "trajectory": "t", "group": "training"},
            {"set": "s", "episode": "e", "case": "b", "trajectory": "t", "group": "validation"}]
    results["a pair whose members lie in two groups"] = refused(lambda: windows.check_rows(
        [rows[0], dict(rows[1], trajectory="u")]))
    held = common["trajectories"][[t["group"] for t in common["trajectories"]].index("held_out")]["id"]
    splits = {"trajectories": {group: [t["id"] for t in common["trajectories"] if t["group"] == group]
                               for group in research.GROUPS}}
    results["a training entry that names a held-out trajectory"] = refused(lambda: windows.check_fit(
        [{"episode": "e", "trajectory": held, "group": "training"}], splits))
    manifest = {"set_id": first.set_id, "episodes": []}
    results["a read of held_out under a draft"] = refused(lambda: research.rows_of(manifest, "held_out", protocol))
    sealed = copy.deepcopy(protocol)
    sealed["status"] = "frozen"
    sealed["seal"] = {"sha256": ws.protocol_sha256(sealed)}
    results["a read of reserve under version 1"] = refused(
        lambda: research.rows_of(manifest, "reserve", sealed, sealed["seal"]["sha256"]))
    results["a runtime join that reads O0"] = refused(lambda: windows.join({windows.TRUTH_STAGE: []}, [], runtime=True))
    results["a validation sample as a fit input"] = refused(lambda: windows.fit_scaler(
        [{"group": "validation", "values": [1.0], "valid": [True]}]))
    if setup.get("budget"):
        other = dict(research.approve(setup["budget"], "seeded fault"), plan_sha256="0" * 64)
        results["an approval of another plan"] = refused(lambda: research.check_approval(other, setup["budget"]))
    if found:
        directory, source, _ = min(found.values(), key=lambda item: item[1]["counts"]["bytes"])
        row = source["episodes"][0]
        copied = out / "refusal_set"
        shutil.copytree(directory / row["directory"], copied / row["directory"])
        one = dict(source, episodes=[row])
        one["counts"] = dict(source["counts"], episodes=1,
                             by_group={group: int(group == row["group"]) for group in research.GROUPS})
        write_json(copied / "manifest.json", one)
        intact = refused(lambda: research.verify_set(copied, 1))
        target = copied / row["directory"] / "w.npy"
        data = bytearray(target.read_bytes())
        data[-1] ^= 1
        target.write_bytes(bytes(data))
        results["a changed byte of a stored array"] = None if intact is not None else refused(
            lambda: research.verify_set(copied, 1))
        shutil.rmtree(copied)
    write_json(out / "refusals.json", results)
    missed = [name for name, message in results.items() if message is None]
    grader.check(case, "seeded faults", not missed,
                 f"{len(results)} of {len(results)} seeded faults are refused, each with its reason: "
                 + "; ".join(results) + " (refusals.json)" if not missed else f"not refused: {missed[0]}")
    return results


# ---------------------------------------------------------------- the plan and the run
def plan(config, args):
    found = research_sets.load_sets(config)
    record = research_sets.make_budget(config, found)
    approval = research_sets.read_approval(config)
    reason = None if approval is None else refused(lambda: research.check_approval(approval, record))
    print(f"paired_episodes: mode {config['mode']}, plan {record['plan_sha256'][:16]}, common file "
          f"{found[0].common_path.name} {found[0].common_sha256[:16]}")
    absent = 0
    for item in found:
        state, directory = research_sets.state_of(config, item)
        absent += state != "traced"
        print(f"  {item.set_id}: {item.cell}, {item.kind}, config {item.config_sha256[:16]}, profile "
              f"{cells.profile_sha256(item.profile)[:16]}, grant {item.base.grant_id}, slots {item.slots}, "
              f"{item.periods} periods; {state} at {research_sets.shown(directory)}")
    for name in ("demonstration_set",):
        print(f"  {config[name]}: {digest(ROOT / config[name])[:16]}")
    protocol = ws.load_json(ROOT / config["records"] / ws.PROTOCOL_FILE)
    print(f"  protocol {protocol['protocol']} version {protocol['version']}, {protocol['status']}")
    print("  approval: " + ("none recorded" if approval is None else
                            (f"binds this plan, by {approval['approved_by']}" if reason is None else reason)))
    print(f"  budget: {record['total']['episodes']} pairs, {record['total']['opportunities']} opportunities, "
          f"{gigabytes(record['total']['bytes'])} of {gigabytes(record['bound']['bytes'])}, "
          f"{record['total']['cut_trajectories']} trajectories cut")
    print(f"paired_episodes: the plan resolves; {absent} set(s) are not traced on this host; nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Implementation index I-03 integration driver: the research sets.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    args = parser.parse_args(argv)
    try:
        config = research_sets.load_config(args.config)
        if args.plan:
            return plan(config, args)
    except (ResearchError, ws.WorkshopError, ValueError, OSError) as error:
        parser.exit(2, f"paired_episodes: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "paired_episodes: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"paired_episodes: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, mode = Grader(), config["mode"]
    names = CASES[mode]
    setup = {"config": config, "out": out}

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

    runners = {"configs": run_configs, "probe": run_probe, "budget": run_budget, "sets": run_sets, "index": run_index,
               "refusals": run_refusals}
    ready = guarded("configs", lambda: run_configs(setup, grader))
    for case in names[1:]:
        if not ready:
            grader.check(case, "configs", False, "the set configurations did not load: the case was not run")
        else:
            guarded(case, lambda case=case: runners[case](setup, grader))
    failed = grader.failed()
    cases_passed = [case for case in names if not grader.failed(case)]
    traced = len(setup.get("found") or {}) == len(setup.get("sets") or [None])
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "mode": mode, "run_id": out.parent.name,
        "cases": len(names), "cases_passed": len(cases_passed), "cases_failed": len(names) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete and traced else
                         "open: the probes or the sets of this host were not all traced and verified",
        "acceptance": "build accepted: the sets are traced and indexed and nothing is graded" if mode == "sets" else
                      "no acceptance: the budget is written for review, and the trace starts when it is approved",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(names)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (ROOT / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "mode": mode,
        "run_id": out.parent.name, "host": platform.node(),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": digest(args.config)},
        "launched": "the accepted exporter on the CPU, for the probes" if mode == "probe" else
                    "nothing: the traced sets were read and verified",
        "files": {path.name: digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"paired_episodes: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
