"""An independent reduction of the raw files of one run to integer counts (Sprint 4.2, selector demo_scorecard).

The scorecard, evaluation/demo.py, is reduced from outputs that the readers of the earlier
sprints verified. This module counts the same run again from the files themselves and shares no
code with the scorecard or with those readers: it imports the standard library and nothing of
this package, reads every file line by line, compares the decoded bytes with the original block
itself, derives the declared windows from the channel plan itself and places a sample on the
host clock with exact fractions. The two reductions must agree on every integer count that both
name. A difference is a defect of one of them or of the files, and the raw files decide.

    python -m ocudu_cuda_isac.evaluation.recount --request FILE

A request is one JSON object:

    schema        "demo-recount-request/v1"
    label         the name of the run
    native        the output directory of the receiver, or null for a run without one
    replay_plan   the replay plan of the run, which names the original transport blocks
    channel_plan  the channel plan of the run, which names the offered opportunities
    feed_log      the log of sense_feed, for a run that replays buffered records, or null
    truth         a file {episode key: {"label": 0 or 1, ...}}, or null: evaluator-only
    branches      [{"branch", "decisions", "scs_khz", "period_slots", "slots_in_period",
                    "periods", "hop", "deadline_us", "clock_map", "band_logit"}]

It prints {"schema": "demo-recount/v1", "label", "counts": {dotted name: integer}}. The names
are those of demo.flat_counts(). Standard library only.
"""

import argparse
import collections
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

SCHEMA = "demo-recount/v1"
REQUEST_SCHEMA = "demo-recount-request/v1"
TC_PER_SECOND = 480000 * 4096
KAPPA = 64
TERMINAL = {"ok": "scored", "gap": "dropped", "stale": "dropped", "stale_skipped": "dropped", "invalid": "invalid"}
BLOCK_OUTCOMES = ("decoded", "payload_mismatch", "crc_fail", "decoder_error", "timeout", "not_dispatched")


class RecountError(ValueError):
    """The raw files of a run cannot be counted: one is missing, or two of them contradict each other."""


def lines_of(path):
    """The JSON objects of a file with one object per line."""
    try:
        with open(path, encoding="ascii") as stream:
            return [json.loads(text) for text in stream if text.strip()]
    except (OSError, ValueError) as error:
        raise RecountError(f"{path}: {error}") from None


def object_of(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise RecountError(f"{path}: {error}") from None


def key_of(text):
    """The opaque key a record carries for an identifier: the leading 64 bits of its SHA-256."""
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


# ---------------------------------------------------------------- radio clock
def slot_begin_tc(scs_khz, absolute_slot):
    """The start of a slot in T_c from slot 0, in closed form.

    A subframe of 1 ms holds 2**mu slots of 14 symbols. Every symbol has a useful part of
    2048 * kappa / 2**mu and a prefix of 144 * kappa / 2**mu, and the first symbol of every half
    subframe carries 16 * kappa more (TS 38.211 5.3.1).
    """
    mu = {15: 0, 30: 1, 60: 2, 120: 3}[scs_khz]
    subframe, inside = divmod(absolute_slot, 1 << mu)
    symbols = 14 * inside
    long_prefixes = -(-symbols // (7 << mu))
    return subframe * (TC_PER_SECOND // 1000) + symbols * (((2048 + 144) * KAPPA) >> mu) + long_prefixes * 16 * KAPPA


def to_ns(tc):
    """A span of the radio clock in nanoseconds, rounded half up, from the exact fraction."""
    return math.floor(Fraction(tc * 10 ** 9, TC_PER_SECOND) + Fraction(1, 2))


def place(clock_map, scs_khz, release_ns, absolute_slot, t_tc):
    begins, ends = slot_begin_tc(scs_khz, absolute_slot), slot_begin_tc(scs_khz, absolute_slot + 1)
    if clock_map == "release_is_slot_end":
        return release_ns - to_ns(ends - t_tc)
    if clock_map == "release_is_slot_start":
        return release_ns + to_ns(t_tc - begins)
    raise RecountError(f"the clock map {clock_map!r} places no sample by a release")


# ---------------------------------------------------------------- radio
def count_radio(native, replay_plan):
    """The counts of the radio side from pacing/, radio/ and native.json, and the release of every opportunity."""
    native = Path(native)
    report = object_of(native / "native.json")
    pacing = report["pacing"]
    allowance = 1000 * pacing["allowance_us"]
    releases = lines_of(native / "pacing" / "releases.jsonl")
    radio = lines_of(native / "radio" / "radio.jsonl")
    originals = {grant["grant_id"]: Path(grant["tb"]["path"]).read_bytes() for grant in object_of(replay_plan)["grants"]}
    counts = collections.Counter()
    names = [line["opportunity_id"] for line in releases]
    if len(set(names)) != len(names) or len({record["key"] for record in radio}) != len(radio):
        raise RecountError("an opportunity is released twice, or two radio records have one key")
    callbacks, by_opportunity = {}, {}
    for line in releases:
        if line["schema"] != "pace-release/v1":
            raise RecountError("pacing/releases.jsonl holds a line that is no release")
        counts["radio.releases.offered"] += 1
        counts["radio.releases." + line["outcome"]] += 1
        limit = line["t_release_ns"] + allowance
        if line["outcome"] == "skipped":
            counts["radio.jobs.skipped"] += 1
        elif line["t_done_ns"] is None:
            counts["radio.jobs.unfinished"] += 1
        elif line["t_done_ns"] - limit > 0:
            counts["radio.jobs.overrun"] += 1
        else:
            counts["radio.jobs.within_allowance"] += 1
        if line["outcome"] != "skipped":
            counts["radio.releases.released"] += 1
        for decode in line["decodes"]:
            callbacks[decode["key"]] = (decode["t_callback_ns"], limit)
        by_opportunity[key_of(line["opportunity_id"])] = line
    for name in ("on_time", "late", "skipped", "released"):
        counts["radio.releases." + name] += 0
    for name in ("within_allowance", "overrun", "skipped", "unfinished"):
        counts["radio.jobs." + name] += 0
    correct = collections.defaultdict(set)
    for record in radio:
        prefix = "radio.tb." + record["backend"]
        for name in BLOCK_OUTCOMES + ("crc_pass", "within_allowance", "correctness_failures", "bytes_checked",
                                      "bytes_matched", "resident", "offered_bits", "correct_bits", "service_samples",
                                      "scheduled"):
            counts[f"{prefix}.{name}"] += 0
        original = originals[record["grant_id"]]
        counts[prefix + ".scheduled"] += 1
        counts[prefix + ".offered_bits"] += 8 * len(original)
        same = False
        if record["crc_ok"]:
            counts[prefix + ".crc_pass"] += 1
            decoded = (native / "radio" / record["decoded_file"]).read_bytes()
            counts[prefix + ".bytes_checked"] += len(original)
            same = decoded == original
        if record["outcome"] in ("not_dispatched", "timeout", "decoder_error"):
            verdict = record["outcome"]
        elif not record["crc_ok"]:
            verdict = "crc_fail"
        elif same:
            verdict = "decoded"
        else:
            verdict = "payload_mismatch"
            counts[prefix + ".correctness_failures"] += 1
        counts[f"{prefix}.{verdict}"] += 1
        if verdict == "decoded":
            counts[prefix + ".bytes_matched"] += len(original)
            counts[prefix + ".correct_bits"] += 8 * len(original)
            correct[record["backend"]].add(record["key"])
        called, limit = callbacks.get(record["key"], (None, None))
        if called is not None and called <= limit:
            counts[prefix + ".within_allowance"] += 1
        if isinstance(record["path"], dict) and record["path"].get("executed") == "resident":
            counts[prefix + ".resident"] += 1
        first_use = bool(record["timing"].get("first_use"))
        if record["timing"]["service_us"] is not None and not first_use:
            counts[prefix + ".service_samples"] += 1
        counts["radio.first_use_in_schedule"] += first_use
    counts["radio.first_use_in_schedule"] += 0
    for backend in {record["backend"] for record in radio}:
        counts[f"radio.tb.{backend}.unique_payloads"] = len(correct[backend])
    ahead = lines_of(native / "pacing" / "lead_in.jsonl") if (native / "pacing" / "lead_in.jsonl").is_file() else []
    counts["radio.lead_in.decodes"] = sum(len(line["decodes"]) for line in ahead)
    counts["radio.lead_in.decoded"] = sum(decode["outcome"] == "decoded" for line in ahead for decode in line["decodes"])
    return counts, by_opportunity


def count_streams(native):
    """Where the observations of the two receiver stages ended, from the account files of each ring."""
    native, counts = Path(native), collections.Counter()
    sources = (("o2", native / "ring" / "publications.jsonl", native / "ring" / "ring.json", ("published", "dropped")),
               ("o3", native / "estimate" / "captures.jsonl", native / "estimate" / "ring.json",
                ("published", "captured", "dropped", "absent", "refused", "failed")))
    for stream, account, ring, outcomes in sources:
        if not account.is_file():
            continue
        prefix = f"observations.{stream}"
        for name in outcomes:
            counts[f"{prefix}.{name}"] += 0
        for line in lines_of(account):
            counts[prefix + ".eligible"] += 1
            counts[f"{prefix}.{line['outcome']}"] += 1
        counts[prefix + ".eligible"] += 0
        if ring.is_file():
            held = object_of(ring)["counts"]
            for name in ("released", "reclaimed", "pending"):
                counts[f"{prefix}.{name}"] = held[name]
    return counts


def count_feed(log):
    """What sense_feed says it published of a consumer archive: the last line of its log."""
    text = Path(log).read_text(errors="replace").strip().splitlines()
    try:
        said = json.loads(text[-1])
        return collections.Counter({"observations.feed.eligible": said["offered"],
                                    "observations.feed.published": said["published"],
                                    "observations.feed.dropped": said["dropped"],
                                    "observations.feed.released": said["released"],
                                    "observations.feed.reclaimed": said.get("reclaimed", 0),
                                    "observations.feed.pending": said["pending_at_cutoff"]})
    except (IndexError, ValueError, KeyError, TypeError) as error:
        raise RecountError(f"{log} ends with no report of sense_feed: {error!r}") from None


# ---------------------------------------------------------------- sensing
def windows_of(channel_plan, scs_khz, period_slots, slots_in_period, periods, hop):
    """The windows the offered schedule declares, as {(episode key, last period): [opportunity keys]}."""
    per_frame = 10 * scs_khz // 15
    state, offered = {}, collections.OrderedDict()
    for item in object_of(channel_plan)["opportunities"]:
        name = item["realization_id"]
        wraps, before = state.get(name, (0, None))
        if before is not None and (item["sfn"], item["slot"]) < before:
            wraps += 1
        state[name] = (wraps, (item["sfn"], item["slot"]))
        absolute = (1024 * wraps + item["sfn"]) * per_frame + item["slot"]
        offered.setdefault(name, {})[absolute] = key_of(item["opportunity_id"])
    declared = {}
    for name, slots in offered.items():
        held = [slot // period_slots for slot in slots if slot % period_slots in slots_in_period]
        if not held:
            continue
        first_period, last_period = min(held), max(held)
        end = first_period + periods - 1
        while end <= last_period:
            needed = [period * period_slots + slot for period in range(end - periods + 1, end + 1)
                      for slot in slots_in_period]
            if all(slot in slots for slot in needed):
                declared[(key_of(name), end)] = [slots[slot] for slot in needed]
            end += hop
    return declared


def count_branch(spec, channel_plan, releases, truth):
    """The counts of one sensing branch from its decisions.jsonl and the declared windows."""
    branch, counts = spec["branch"], collections.Counter()
    prefix = f"sensing.{branch}"
    declared = windows_of(channel_plan, spec["scs_khz"], spec["period_slots"], spec["slots_in_period"], spec["periods"],
                          spec["hop"])
    decisions = lines_of(spec["decisions"]) if spec["decisions"] else []
    counts[prefix + ".lines"] = len(decisions)
    ended = {}
    for line in decisions:
        if line["status"] not in TERMINAL or line.get("window") is None:
            continue
        window = line["window"]
        at = (window["episode"], window["period"] if "period" in window else window["last_period"])
        if at in ended or at not in declared:
            raise RecountError(f"the window {at[0]}/{at[1]} has two terminal decisions, or none was declared for it")
        ended[at] = line
    deadline = 1000 * spec["deadline_us"]
    newest = {}
    for episode, index in declared:
        newest[episode] = max(index, newest.get(episode, index))
    sides = {1: "target_present", 0: "target_absent"}
    names = ("timely_positive", "timely_negative", "late_positive", "late_negative", "dropped", "invalid", "missing",
             "eligible", "scored")
    for scope in ("windows", "episodes"):
        for side in sides.values():
            for name in names:
                counts[f"{prefix}.{scope}.{side}.{name}"] += 0
            if side == "target_absent":
                counts[f"{prefix}.{scope}.{side}.positive"] += 0
                counts[f"{prefix}.{scope}.{side}.negative"] += 0
    for name in ("eligible", "scored", "timely", "late", "dropped", "invalid", "missing", "in_band"):
        counts[f"{prefix}.windows.{name}"] += 0
    counts[prefix + ".position.eligible"] += 0
    for at, opportunities in declared.items():
        episode, index = at
        line = ended.get(at)
        counts[prefix + ".windows.eligible"] += 1
        label = None if truth is None else truth[episode]["label"]
        decided = None
        if line is None:
            state = "missing"
        elif line["status"] != "ok":
            state = TERMINAL[line["status"]]
        else:
            if [entry["opportunity"] for entry in line["contributing"]] != opportunities:
                raise RecountError(f"the window {episode}/{index} was scored from other observations than declared")
            time = line["time"]
            if spec["clock_map"] == "ready_is_last_sample":
                first = line["t_ready_ns"] - to_ns(time["t_last_sample"] - time["t_first_sample"])
            else:
                opened = releases[opportunities[0]]
                first = place(spec["clock_map"], spec["scs_khz"], opened["t_release_ns"],
                              line["contributing"][0]["absolute_slot"], time["t_first_sample"])
            state = "timely" if line["t_decision_ns"] - first <= deadline else "late"
            decided = bool(line["decision"]["present"])
            counts[prefix + ".windows.scored"] += 1
            if abs(line["score"]["logit"] - line["decision"]["threshold_logit"]) <= spec["band_logit"]:
                counts[prefix + ".windows.in_band"] += 1
            if label == 1 and line.get("location") is not None:
                counts[prefix + ".position.eligible"] += 1
        counts[f"{prefix}.windows.{state}"] += 1
        if label is None:
            continue
        outcome = state if decided is None else f"{state}_{'positive' if decided else 'negative'}"
        for scope in ("windows", "episodes") if index == newest[episode] else ("windows",):
            side = f"{prefix}.{scope}.{sides[label]}"
            counts[side + ".eligible"] += 1
            counts[f"{side}.{outcome}"] += 1
            if decided is not None:
                counts[side + ".scored"] += 1
                if label == 0:
                    counts[side + (".positive" if decided else ".negative")] += 1
    return counts


def recount(request):
    """Count one run from its raw files. Returns a demo-recount/v1 object."""
    if not isinstance(request, dict) or request.get("schema") != REQUEST_SCHEMA:
        raise RecountError(f"a request is a {REQUEST_SCHEMA} object")
    counts, releases = collections.Counter(), {}
    try:
        if request.get("native"):
            radio, releases = count_radio(request["native"], request["replay_plan"])
            counts.update(radio)
            counts.update(count_streams(request["native"]))
        if request.get("feed_log"):
            counts.update(count_feed(request["feed_log"]))
        truth = object_of(request["truth"]) if request.get("truth") else None
        for spec in request.get("branches") or []:
            counts.update(count_branch(spec, request["channel_plan"], releases, truth))
    except (KeyError, TypeError, OSError) as error:
        raise RecountError(f"the run {request.get('label')} cannot be counted from its files: {error!r}") from None
    return {"schema": SCHEMA, "label": request.get("label"), "counts": {name: int(counts[name]) for name in sorted(counts)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count one run again from its raw files.")
    parser.add_argument("--request", required=True, type=Path, help="a demo-recount-request/v1 file")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(recount(object_of(args.request)), indent=2, sort_keys=True))
    except RecountError as error:
        parser.exit(2, f"recount: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
