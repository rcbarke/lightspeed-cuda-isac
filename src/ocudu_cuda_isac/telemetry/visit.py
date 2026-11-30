"""The KPIs of one visit, counted from its raw files line by line (Sprint 4.4, selector kpi_stream).

A visit of a deployment is one launch. Its tools write their records when it ends, and the
runner then names where they lie in one object, the request of the second reduction
(recount.request.json, demo-recount-request/v1):

    native        the output directory of the receiver, or null for a visit without one
    replay_plan   the replay plan, which names the original transport blocks
    channel_plan  the channel plan, which names the offered opportunities
    feed_log      the log of sense_feed, for a visit that replays buffered records, or null
    truth         a file {episode key: {"label", "positions"}}: evaluator-only
    branches      one entry per sensing branch: its decisions and what declares its windows

This module reads those files and gives two things. The counts: every integer of the scorecard
under its dotted name, by the counting rules of evaluation/recount.py, written again here so
that the stream, the scorecard and the second reduction are three counts of one visit that
share no code. And the values that a page shows and no count holds: the quantiles of the PUSCH
service time, the goodput, the cold start, the latency of a window from its first contributing
sample with its parts, the boundary and the device time of the sensor, the last decision.

A count that needs the truth of an entry is computed only when a truth table is given, and is
returned apart from the others, as "labeled". Nothing here is a grade. Standard library only,
and nothing of this checkout but the names of the record.
"""

import hashlib
import json
import math
from pathlib import Path

from . import kpi
from .kpi import KpiError

REQUEST_SCHEMA = "demo-recount-request/v1"
RELEASE_SCHEMA = "pace-release/v1"
RELEASE_OUTCOMES = ("on_time", "late", "skipped")
JOB_STATES = ("within_allowance", "overrun", "skipped", "unfinished")
BLOCK_OUTCOMES = ("decoded", "payload_mismatch", "crc_fail", "decoder_error", "timeout", "not_dispatched")
NOT_DELIVERED = ("not_dispatched", "timeout", "decoder_error")
WINDOW_STATES = ("timely", "late", "dropped", "invalid", "missing")
# What a decision line without a score makes of its window. A scored line is timely or late.
GIVEN_UP = {"gap": "dropped", "stale": "dropped", "stale_skipped": "dropped", "invalid": "invalid"}
ACCOUNTS = {"o2": ("ring", "publications.jsonl", ("published", "dropped")),
            "o3": ("estimate", "captures.jsonl", ("published", "captured", "dropped", "absent", "refused", "failed"))}
AFTER_PUBLICATION = ("released", "reclaimed", "pending")
SIDES = {1: "target_present", 0: "target_absent"}
SIDE_NAMES = ("eligible", "timely_positive", "timely_negative", "late_positive", "late_negative", "dropped", "invalid",
              "missing", "scored")
TC_PER_MS = 480 * 4096
LIVE_MAPS = ("release_is_slot_end", "release_is_slot_start")


# ---------------------------------------------------------------- radio clock
def slot_start_tc(scs_khz, absolute_slot):
    """The start of a slot in T_c from slot 0 (TS 38.211 5.3.1).

    A slot of numerology mu holds 14 symbols of (2048 + 144) * 64 / 2**mu T_c. The first symbol
    of every half subframe has a prefix that is 16 * 64 T_c longer.
    """
    try:
        mu = (15, 30, 60, 120).index(scs_khz)
    except ValueError:
        raise KpiError(f"no numerology has a subcarrier spacing of {scs_khz!r} kHz") from None
    per_subframe = 1 << mu
    whole, inside = absolute_slot // per_subframe, absolute_slot % per_subframe
    symbols = 14 * inside
    half = 7 * per_subframe
    long_prefixes = (symbols + half - 1) // half
    return whole * TC_PER_MS + symbols * ((2192 * 64) >> mu) + long_prefixes * 1024


def tc_to_ns(tc):
    """A span of the radio clock in nanoseconds, rounded half up: tc * 10**9 / (480000 * 4096)."""
    return (tc * 3125 + 3072) // 6144


def sample_ns(clock_map, scs_khz, release_ns, absolute_slot, t_tc):
    """The host time of a sample at radio time t_tc inside the slot of one released opportunity."""
    if clock_map == "release_is_slot_end":
        return release_ns - tc_to_ns(slot_start_tc(scs_khz, absolute_slot + 1) - t_tc)
    if clock_map == "release_is_slot_start":
        return release_ns + tc_to_ns(t_tc - slot_start_tc(scs_khz, absolute_slot))
    raise KpiError(f"the clock map {clock_map!r} places no sample by a release")


def opaque_key(text):
    """The key a record carries for an identifier: the leading 64 bits of its SHA-256, as 16 hex digits."""
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


# ---------------------------------------------------------------- the reducer
class Reducer:
    """Reduces the visits of one deployment. It keeps what every visit shares: plans, blocks and truth.

    evaluator says whether the truth of the entries may be opened. Without it no truth file is
    read and no labeled count exists.
    """

    def __init__(self, evaluator=False):
        self.evaluator = bool(evaluator)
        self._blocks, self._windows, self._truth = {}, {}, {}

    # ---- what the visits of a deployment share
    def originals(self, replay_plan, root=None):
        """The original transport block of every grant of a replay plan: {grant id: bytes}.

        root is the deployment that is read: a block that the plan names inside a deployment
        that was moved is looked for under it.
        """
        key = (str(replay_plan), None if root is None else str(root))
        if key not in self._blocks:
            try:
                grants = kpi.object_of(replay_plan)["grants"]
                self._blocks[key] = {
                    grant["grant_id"]: Path(grant["tb"]["path"] if root is None else _found(grant["tb"]["path"], root))
                    .read_bytes() for grant in grants}
            except (KeyError, TypeError, OSError) as error:
                raise KpiError(f"{replay_plan} names no original transport block that can be read: {error!r}") from None
        return self._blocks[key]

    def truth(self, path):
        """The truth of the entries, or None when the evaluator view is off or the visit names none."""
        if not self.evaluator or not path:
            return None
        key = str(path)
        if key not in self._truth:
            self._truth[key] = kpi.object_of(path)
        return self._truth[key]

    def declared(self, channel_plan, spec):
        """The windows that the offered schedule and one branch declare: {(episode key, index): [opportunity keys]}.

        A window of periods periods ends at a period of its realization that holds every slot of
        slots_in_period, counted from the first such period in steps of hop, and is declared
        only when the schedule offers every opportunity it needs.
        """
        facts = tuple(spec[name] if name != "slots_in_period" else tuple(spec[name])
                      for name in ("scs_khz", "period_slots", "slots_in_period", "periods", "hop"))
        key = (str(channel_plan), facts)
        if key in self._windows:
            return self._windows[key]
        scs_khz, period_slots, wanted, periods, hop = facts
        slot_start_tc(scs_khz, 0)  # refuses a spacing that no numerology has, before a slot is counted with it
        per_frame = 10 * scs_khz // 15
        try:
            listed = kpi.object_of(channel_plan)["opportunities"]
            last, wraps, offered = {}, {}, {}
            for item in listed:
                name, here = item["realization_id"], (item["sfn"], item["slot"])
                if name in last and here < last[name]:
                    wraps[name] = wraps.get(name, 0) + 1
                last[name] = here
                slot = (1024 * wraps.get(name, 0) + item["sfn"]) * per_frame + item["slot"]
                offered.setdefault(name, {})[slot] = opaque_key(item["opportunity_id"])
        except (KeyError, TypeError) as error:
            raise KpiError(f"{channel_plan} names no offered opportunity with its realization, frame and slot: "
                           f"{error!r}") from None
        made = {}
        for name, slots in offered.items():
            held = sorted({slot // period_slots for slot in slots if slot % period_slots in wanted})
            if not held:
                continue
            end = held[0] + periods - 1
            while end <= held[-1]:
                needed = [period * period_slots + place for period in range(end - periods + 1, end + 1) for place in wanted]
                if all(slot in slots for slot in needed):
                    made[(opaque_key(name), end)] = [slots[slot] for slot in needed]
                end += hop
        self._windows[key] = made
        return made

    # ---- one visit
    def reduce(self, request, root=None):
        """One visit from its raw files: {"counts", "labeled", "values", "evaluator", "times", "produces"}.

        counts holds every integer of the scorecard that needs no truth, labeled those that need
        it, or None without a truth table. values holds, per group, what a page shows: "radio",
        "sensing" by branch and "observations" by stream. evaluator holds per branch what needs
        the truth: presence by label and position error. Raises KpiError for files that are not
        those of one visit.
        """
        if not isinstance(request, dict) or request.get("schema") != REQUEST_SCHEMA:
            raise KpiError(f"a visit is named by a {REQUEST_SCHEMA} object")
        counts, labeled, values, judged = {}, {}, {"radio": None, "sensing": {}, "observations": {}}, {}
        releases, times = {}, {"t_first_release_ns": None, "t_last_release_ns": None}
        try:
            truth = self.truth(request.get("truth"))
            if request.get("native"):
                native = Path(request["native"])
                values["radio"], releases, times = self._radio(native, self.originals(request["replay_plan"], root),
                                                               counts)
                for stream in ACCOUNTS:
                    found = self._account(native, stream, counts)
                    if found is not None:
                        values["observations"][stream] = found
            if request.get("feed_log"):
                values["observations"]["feed"] = self._feed(request["feed_log"], counts)
            for spec in request.get("branches") or []:
                declared = self.declared(request["channel_plan"], spec)
                found = self._branch(spec, declared, releases, truth, counts, labeled)
                values["sensing"][spec["branch"]] = found["values"]
                if truth is not None:
                    judged[spec["branch"]] = found["evaluator"]
        except (KeyError, TypeError, IndexError, OSError) as error:
            raise KpiError(f"the visit {request.get('label')} cannot be counted from its files: {error!r}") from None
        produces = (["radio"] if values["radio"] is not None else []) + sorted(values["observations"]) \
            + [f"decisions.{branch}" for branch, found in values["sensing"].items() if found["decisions"]["lines"]]
        return {"label": request.get("label"), "counts": dict(sorted(counts.items())),
                "labeled": dict(sorted(labeled.items())) if truth is not None else None, "values": values,
                "evaluator": judged if truth is not None else None, "times": times, "produces": produces}

    # ---- the radio side: pacing/, radio/ and native.json
    def _radio(self, native, originals, counts):
        report = kpi.object_of(native / "native.json")
        allowance_us = report["pacing"]["allowance_us"]
        allowance = 1000 * allowance_us
        releases = kpi.lines_of(native / "pacing" / "releases.jsonl")
        records = kpi.lines_of(native / "radio" / "radio.jsonl")
        if not releases:
            raise KpiError(f"{native} offers no release: a paced visit offers one at least")
        seen, keys = set(), set()
        outcomes, states = dict.fromkeys(RELEASE_OUTCOMES, 0), dict.fromkeys(JOB_STATES, 0)
        by_key, limits, callbacks, lateness, to_done = {}, {}, {}, [], []
        for line in releases:
            if line.get("schema") != RELEASE_SCHEMA:
                raise KpiError("pacing/releases.jsonl holds a line that is no release: a decode of the lead-in is none")
            if line["opportunity_id"] in seen:
                raise KpiError(f"the opportunity {line['opportunity_id']} is released twice")
            seen.add(line["opportunity_id"])
            outcomes[line["outcome"]] += 1
            limit = line["t_release_ns"] + allowance
            if line["outcome"] == "skipped":
                state = "skipped"
            elif line["t_done_ns"] is None:
                state = "unfinished"
            else:
                state = "overrun" if line["t_done_ns"] > limit else "within_allowance"
                to_done.append((line["t_done_ns"] - line["t_release_ns"]) / 1000.0)
            if line["outcome"] != "skipped" and line["t_start_ns"] is not None:
                lateness.append((line["t_start_ns"] - line["t_release_ns"]) / 1000.0)
            states[state] += 1
            for decode in line["decodes"]:
                callbacks[decode["key"]], limits[decode["key"]] = decode["t_callback_ns"], limit
            by_key[opaque_key(line["opportunity_id"])] = line
        offered, released = len(releases), len(releases) - outcomes["skipped"]
        counts["radio.releases.offered"], counts["radio.releases.released"] = offered, released
        for name, count in outcomes.items():
            counts[f"radio.releases.{name}"] = count
        for name, count in states.items():
            counts[f"radio.jobs.{name}"] = count
        first, last = releases[0]["t_release_ns"], releases[-1]["t_release_ns"]
        base_ns = last + allowance - first
        backends, first_use = {}, 0
        for record in records:
            if record["key"] in keys:
                raise KpiError(f"two radio records have the key {record['key']}")
            keys.add(record["key"])
            found = backends.setdefault(record["backend"], {
                "scheduled": 0, "outcomes": dict.fromkeys(BLOCK_OUTCOMES, 0), "crc_pass": 0, "within_allowance": 0,
                "correctness_failures": 0, "bytes_checked": 0, "bytes_matched": 0, "resident": 0, "offered_bits": 0,
                "correct_bits": 0, "unique": set(), "service": []})
            original = originals[record["grant_id"]]
            found["scheduled"] += 1
            found["offered_bits"] += 8 * len(original)
            equal = False
            if record["crc_ok"]:
                found["crc_pass"] += 1
                found["bytes_checked"] += len(original)
                equal = (native / "radio" / record["decoded_file"]).read_bytes() == original
            if record["outcome"] in NOT_DELIVERED:
                outcome = record["outcome"]
            elif not record["crc_ok"]:
                outcome = "crc_fail"
            else:
                outcome = "decoded" if equal else "payload_mismatch"
            found["outcomes"][outcome] += 1
            if outcome == "payload_mismatch":
                found["correctness_failures"] += 1
            if outcome == "decoded":
                found["bytes_matched"] += len(original)
                found["correct_bits"] += 8 * len(original)
                found["unique"].add(record["key"])
            called = callbacks.get(record["key"])
            if called is not None and called <= limits[record["key"]]:
                found["within_allowance"] += 1
            path = record.get("path")
            if isinstance(path, dict) and path.get("executed") == "resident":
                found["resident"] += 1
            timing = record["timing"]
            if timing.get("first_use"):
                first_use += 1
            elif timing["service_us"] is not None:
                found["service"].append(timing["service_us"])
        made = {}
        for name, found in sorted(backends.items()):
            prefix = f"radio.tb.{name}"
            counts[f"{prefix}.scheduled"] = found["scheduled"]
            for outcome, count in found["outcomes"].items():
                counts[f"{prefix}.{outcome}"] = count
            for key in ("crc_pass", "within_allowance", "correctness_failures", "bytes_checked", "bytes_matched",
                        "resident", "offered_bits", "correct_bits"):
                counts[f"{prefix}.{key}"] = found[key]
            counts[f"{prefix}.unique_payloads"] = len(found["unique"])
            counts[f"{prefix}.service_samples"] = len(found["service"])
            decoded, scheduled = found["outcomes"]["decoded"], found["scheduled"]
            made[name] = {
                "scheduled": scheduled, "outcomes": found["outcomes"],
                "crc_pass": kpi.ratio(found["crc_pass"], scheduled), "payload_match": kpi.ratio(decoded, scheduled),
                "payload_mismatch": found["outcomes"]["payload_mismatch"],
                "block_error_rate": kpi.ratio(scheduled - decoded, scheduled),
                "within_allowance": kpi.ratio(found["within_allowance"], scheduled),
                "resident": kpi.ratio(found["resident"], scheduled),
                "service": kpi.summary(found["service"]),
                "goodput": {"correct_bits": found["correct_bits"], "offered_bits": found["offered_bits"],
                            "bit_s": 1e9 * found["correct_bits"] / base_ns if base_ns > 0 else None,
                            "offered_bit_s": 1e9 * found["offered_bits"] / base_ns if base_ns > 0 else None}}
        counts["radio.first_use_in_schedule"] = first_use
        ahead = native / "pacing" / "lead_in.jsonl"
        lead = kpi.lines_of(ahead) if ahead.is_file() else []
        decodes = [decode for line in lead for decode in line["decodes"]]
        counts["radio.lead_in.decodes"] = len(decodes)
        counts["radio.lead_in.decoded"] = sum(decode["outcome"] == "decoded" for decode in decodes)
        cold = {}
        for line in lead:
            for decode in line["decodes"]:
                if decode.get("service_us") is not None:
                    cold.setdefault(decode["backend"], []).append(decode["service_us"])
        values = {
            "allowance_us": allowance_us,
            "jobs": {"offered": offered, "released": released, "outcomes": outcomes, "states": states,
                     "within_allowance": kpi.ratio(states["within_allowance"], offered),
                     "misses": kpi.ratio(offered - states["within_allowance"], offered),
                     "lateness": kpi.summary(lateness), "release_to_done": kpi.summary(to_done)},
            "backends": made,
            "cold_start": {"apart": bool(lead), "decodes": len(decodes), "decoded": counts["radio.lead_in.decoded"],
                           "first_use_in_schedule": first_use,
                           "service_us": {name: {"first": found[0], "last": found[-1], "decodes": len(found)}
                                          for name, found in sorted(cold.items())}},
            "time_base": {"name": "offered_schedule", "seconds": base_ns / 1e9,
                          "definition": "from the first offered release to the last offered release plus the allowance"}}
        return values, by_key, {"t_first_release_ns": first, "t_last_release_ns": last}

    # ---- where the observations of one stream ended
    def _account(self, native, stream, counts):
        folder, name, outcomes = ACCOUNTS[stream]
        account = native / folder / name
        if not account.is_file():
            return None
        prefix = f"observations.{stream}"
        ended = dict.fromkeys(outcomes, 0)
        lines = kpi.lines_of(account)
        for line in lines:
            ended[line["outcome"]] = ended.get(line["outcome"], 0) + 1
        counts[f"{prefix}.eligible"] = len(lines)
        for outcome, count in ended.items():
            counts[f"{prefix}.{outcome}"] = count
        after, ring = None, native / folder / "ring.json"
        facts, deepest = {}, None
        if ring.is_file():
            report = kpi.object_of(ring)
            after = {key: report["counts"][key] for key in AFTER_PUBLICATION}
            for key, count in after.items():
                counts[f"{prefix}.{key}"] = count
            # What a ring says of itself beside its counts, where its report names it. Shown, never counted.
            for key in ("slot_count", "slot_bytes", "window_records", "memory_path"):
                if isinstance(report.get(key), (int, str)) and not isinstance(report.get(key), bool):
                    facts[key] = report[key]
            if isinstance(report.get("wait"), dict) and isinstance(report["wait"].get("consumer"), str):
                facts["wait"] = report["wait"]["consumer"]
            if type(report["counts"].get("max_depth")) is int:
                deepest = report["counts"]["max_depth"]
        # The deepest a ring got: records that were published and not yet released. It is what a sensor that holds
        # the records of a window after its decision shows. Shown, never counted.
        depths = [line["depth"] for line in lines if type(line.get("depth")) is int]
        if depths:
            deepest = max(depths) if deepest is None else max(deepest, max(depths))
        return {"eligible": len(lines), "ended": ended, "after_publication": after,
                "dropped": kpi.ratio(ended.get("dropped", 0), len(lines)),
                "depth_max": deepest, "ring": facts or None}

    def _feed(self, log, counts):
        """What sense_feed says it published of a consumer archive: the last line of its log."""
        try:
            said = json.loads(Path(log).read_text(errors="replace").strip().splitlines()[-1])
            ended = {"published": said["published"], "dropped": said["dropped"]}
            after = {"released": said["released"], "reclaimed": said.get("reclaimed", 0), "pending": said["pending_at_cutoff"]}
            eligible = said["offered"]
        except (IndexError, ValueError, KeyError, TypeError, OSError) as error:
            raise KpiError(f"{log} ends with no report of sense_feed: {error!r}") from None
        counts["observations.feed.eligible"] = eligible
        for key, count in {**ended, **after}.items():
            counts[f"observations.feed.{key}"] = count
        return {"eligible": eligible, "ended": ended, "after_publication": after,
                "dropped": kpi.ratio(ended["dropped"], eligible), "depth_max": None, "ring": None}

    # ---- one sensing branch: its decisions against its declared windows
    def _branch(self, spec, declared, releases, truth, counts, labeled):
        branch = spec["branch"]
        prefix = f"sensing.{branch}"
        clock_map, scs, deadline, band = spec["clock_map"], spec["scs_khz"], 1000 * spec["deadline_us"], spec["band_logit"]
        decisions = kpi.lines_of(spec["decisions"]) if spec.get("decisions") else []
        ended = {}
        for line in decisions:
            window = line.get("window")
            if line.get("status") != "ok" and line.get("status") not in GIVEN_UP:
                continue
            if window is None:
                continue
            at = (window["episode"], window["period"] if "period" in window else window["last_period"])
            if at in ended:
                raise KpiError(f"the window {at[0]}/{at[1]} of {branch} has two terminal decisions")
            if at not in declared:
                raise KpiError(f"the window {at[0]}/{at[1]} of {branch} has a decision and was not declared")
            ended[at] = line
        newest = {}
        for episode, index in declared:
            newest[episode] = max(index, newest.get(episode, index))
        states = dict.fromkeys(WINDOW_STATES, 0)
        sides = {scope: {side: dict.fromkeys(SIDE_NAMES, 0) for side in SIDES.values()} for scope in ("windows", "episodes")}
        for scope in sides:
            sides[scope]["target_absent"].update(positive=0, negative=0)
        band_absent = {scope: {"positive": 0, "negative": 0} for scope in sides}
        scored = in_band = present = position_eligible = 0
        whole, acquired, behind, boundary, device, errors = [], [], [], [], [], []
        last = None
        for at, opportunities in declared.items():
            episode, index = at
            line = ended.get(at)
            label = None if truth is None else truth[episode]["label"]
            decided = None
            if line is None:
                state = "missing"
            elif line["status"] != "ok":
                state = GIVEN_UP[line["status"]]
            else:
                if [entry["opportunity"] for entry in line["contributing"]] != opportunities:
                    raise KpiError(f"the window {episode}/{index} of {branch} was scored from other observations than "
                                   "its declaration names")
                time = line["time"]
                if clock_map in LIVE_MAPS:
                    first = sample_ns(clock_map, scs, releases[opportunities[0]]["t_release_ns"],
                                      line["contributing"][0]["absolute_slot"], time["t_first_sample"])
                    final = sample_ns(clock_map, scs, releases[opportunities[-1]]["t_release_ns"],
                                      line["contributing"][-1]["absolute_slot"], time["t_last_sample"])
                elif clock_map == "ready_is_last_sample":
                    final = line["t_ready_ns"]
                    first = final - tc_to_ns(time["t_last_sample"] - time["t_first_sample"])
                else:
                    raise KpiError(f"unknown clock map {clock_map!r}")
                latency = line["t_decision_ns"] - first
                state = "timely" if latency <= deadline else "late"
                decided = bool(line["decision"]["present"])
                margin = line["score"]["logit"] - line["decision"]["threshold_logit"]
                inside = abs(margin) <= band
                scored, in_band, present = scored + 1, in_band + inside, present + decided
                whole.append(latency / 1000.0)
                acquired.append((final - first) / 1000.0)
                behind.append((line["t_decision_ns"] - final) / 1000.0)
                notified = (line.get("marks") or {}).get("t_notify_ns")
                if notified is not None:
                    boundary.append((line["t_decision_ns"] - notified) / 1000.0)
                if line.get("infer_ns") is not None:
                    device.append(line["infer_ns"] / 1000.0)
                place = line.get("location")
                if last is None or line["t_decision_ns"] >= last["t_decision_ns"]:
                    last = {"window": index, "t_decision_ns": line["t_decision_ns"], "logit": line["score"]["logit"],
                            "probability": line["score"].get("probability"),
                            "threshold_logit": line["decision"]["threshold_logit"], "margin": margin, "present": decided,
                            "in_band": inside, "latency_us": latency / 1000.0,
                            "position_m": None if place is None else list(place["position_m"]),
                            "cell": None if place is None else place.get("cell")}
                if label == 1 and place is not None:
                    position_eligible += 1
                    known = (truth[episode].get("positions") or {}).get(opportunities[-1])
                    if known is not None:
                        errors.append(math.dist([float(item) for item in place["position_m"]],
                                                [float(item) for item in known]))
            states[state] += 1
            if label is None:
                continue
            outcome = state if decided is None else f"{state}_{'positive' if decided else 'negative'}"
            for scope in ("windows", "episodes") if index == newest[episode] else ("windows",):
                side = sides[scope][SIDES[label]]
                side["eligible"] += 1
                side[outcome] += 1
                if decided is not None:
                    side["scored"] += 1
                    if label == 0:
                        side["positive" if decided else "negative"] += 1
                        if inside:
                            band_absent[scope]["positive" if decided else "negative"] += 1
        counts[f"{prefix}.lines"] = len(decisions)
        counts[f"{prefix}.windows.eligible"], counts[f"{prefix}.windows.scored"] = len(declared), scored
        for state, count in states.items():
            counts[f"{prefix}.windows.{state}"] = count
        counts[f"{prefix}.windows.in_band"] = in_band
        judged = None
        if truth is not None:
            for scope, found in sides.items():
                for side, names in found.items():
                    for name, count in names.items():
                        labeled[f"{prefix}.{scope}.{side}.{name}"] = count
            labeled[f"{prefix}.position.eligible"] = position_eligible
            judged = {"presence": {}, "rule": "one prospectively selected window per realization for episodes: its last "
                                              "declared window, whatever became of it"}
            for scope, found in sides.items():
                here, gone = found["target_present"], found["target_absent"]
                judged["presence"][scope] = {
                    "timely_presence": kpi.ratio(here["timely_positive"], here["eligible"]),
                    "false_alert": kpi.ratio(gone["positive"], gone["eligible"]),
                    "false_alert_bounds": {"at_least": gone["positive"] - band_absent[scope]["positive"],
                                           "at_most": gone["positive"] + band_absent[scope]["negative"]},
                    "not_observed": gone["eligible"] - gone["positive"] - gone["negative"]}
            judged["position_error_m"] = kpi.summary(errors, "m")
            judged["position_error_m"]["eligible"] = position_eligible
        values = {
            "deadline_us": spec["deadline_us"], "clock_map": clock_map, "band_logit": band,
            "windows": {"eligible": len(declared), "scored": scored, "states": states, "in_band": in_band,
                        "timely": kpi.ratio(states["timely"], len(declared))},
            "decisions": {"lines": len(decisions), "scored": scored, "present": present},
            "latency": {"first_sample_to_decision": kpi.summary(whole), "acquisition": kpi.summary(acquired),
                        "post_window": kpi.summary(behind), "sensor_boundary": kpi.summary(boundary),
                        "device": kpi.summary(device)},
            "last": None if last is None else {key: found for key, found in last.items() if key != "t_decision_ns"}}
        return {"values": values, "evaluator": judged}


def _found(path, directory):
    """A path of a request as it is, or its longest tail that exists under the deployment directory."""
    if path is None or Path(path).exists():
        return path
    parts = Path(path).parts
    for cut in range(1, len(parts)):
        candidate = Path(directory).joinpath(*parts[cut:])
        if candidate.exists():
            return str(candidate)
    return path


def relocated(request, directory):
    """The request of a visit, with every path that is gone looked for under the deployment that is read.

    A request names the files of its visit by the absolute paths of the day it ran. A deployment
    that was copied or moved keeps its layout, so a path that no longer exists is tried again as
    its longest tail under the directory of the deployment. A path that exists is never changed.
    """
    made = dict(request)
    for name in ("native", "replay_plan", "channel_plan", "feed_log", "truth"):
        made[name] = _found(request.get(name), directory)
    made["branches"] = [dict(spec, decisions=_found(spec.get("decisions"), directory))
                        for spec in request.get("branches") or []]
    return made


def request_of(path):
    """The request of one visit, from its file. Raises KpiError for a file that is still being written."""
    found = kpi.object_of(path)
    if found.get("schema") != REQUEST_SCHEMA:
        raise KpiError(f"{path} is no {REQUEST_SCHEMA} object")
    return found
