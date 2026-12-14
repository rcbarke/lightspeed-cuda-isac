#!/usr/bin/env python3
"""Read-only summary of the kept job of implementation index I-08 (the released SRS chain as the baseline).

A diagnostic by rule 20 of docs/dev/TESTING.md: it asks of the kept job what no gate asked,
launches nothing, holds no lock and changes nothing in the checkout. The owner keeps it in the
checkout since 2026-12-11, beside the other summary scripts: at the root until 2026-12-14, and in
summarizers/ since. It writes outside the checkout alone. Its figures are provisional until a
step under a gate has produced them again.

Run it on the host that holds the job, with the interpreter of the environment isac:

    python summarizers/aerial_isac_sdk_comparison.py --repo .

It writes summary.txt and summary.json to a directory outside the checkout (--out, by default
~/i08-summary-<plan>), prints summary.txt, and ends with status 0 where every reproduction
held and 1 where one did not.

What it reports, for each cell:
  1. provenance: the commit of the job, and whether the accepted commit is that commit plus
     the delivered patch and nothing else (git patch-id);
  2. reads as written: the decisions of every arm, point and control formed again from the
     results documents of the SDK with the functions of the tree, against the kept ones;
  3. the observations of the SDK: how many lie inside and outside the search region, and
     where the strongest one lies in path time, Doppler and strength;
  4. a control that shares no code with the SDK or with the chain of this project: a
     delay-Doppler map of each interval, formed here from the exported grid with the window
     mean removed, and how far the observations of the SDK lie from its peak. The map applies
     neither correction of the SDK's measured path, the timing correction per record and the
     phase compensation per slot (band_xcorr_common), so the distance bounds what the two
     corrections moved;
  5. the scores of this project's chain: threshold, margins and the area under the curve
     formed again;
  6. the members on which the two chains of the pair of F4 decide differently.

Version 2 (after the first run on the kept job, 2026-12-11) changes no figure of version 1 and
adds: the count of members that hold an observation anywhere; the distance of the nearest
observation against the resolution that the SDK itself states in its results document; for a
target-present alert that lies off the mover, what the target-absent partner of its entry
shows; whether the two members of an entry share their noise, by the correlation of their
residuals at delays that no path of the room reaches; and summary.json now holds every
listed case and the distances by member, which version 1 announced and did not write.
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

DELIVERED_PATCH_ID = "4ee488de197969aa68732e5dff88cf435140d98d"  # git patch-id --stable of sprint-i08-srs-sdk-baseline.patch
ACCEPTED_COMMIT = "c760b540d082e2370c9eccea6698746a2e5902a2"     # the commit that make accept-i08 ran at
CASES = (("negatives", 0), ("positives", 1))
OVERSAMPLING = 8


class SummaryError(RuntimeError):
    pass


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def read_lines(path):
    with open(path, encoding="ascii") as stream:
        return [json.loads(text) for text in stream if text.strip()]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def spread(values, unit="", digits=1):
    """min / median / max of some numbers as text."""
    values = sorted(values)
    if not values:
        return "none"
    middle = values[len(values) // 2] if len(values) % 2 else 0.5 * (values[len(values) // 2 - 1] + values[len(values) // 2])
    return f"{values[0]:.{digits}f} / {middle:.{digits}f} / {values[-1]:.{digits}f}{unit}"


def decibel(value):
    return 10.0 * math.log10(value) if value > 0 else float("-inf")


def git(repo, *words, data=None):
    try:
        done = subprocess.run(["git", "-C", str(repo), *words], input=data, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, repr(error)
    return (done.stdout, None) if done.returncode == 0 else (None, done.stderr.decode("utf-8", "replace").strip())


def provenance(repo, job, accepted):
    """The commit of the job, and whether the accepted commit is that commit plus the delivered patch."""
    made = {"job_commit": job.get("commit"), "plan_sha256": job["plan"]["sha256"], "created_utc": job.get("created_utc"),
            "host": job.get("host"), "accepted_commit": accepted, "delivered_patch_id": DELIVERED_PATCH_ID}
    lines = [f"provenance: the job was created {made['created_utc']} on {made['host']} at commit "
             f"{str(made['job_commit'])[:12]}, plan {made['plan_sha256'][:16]}"]
    if not made["job_commit"]:
        lines.append("  the job names no commit: nothing is compared")
        return made, lines, None
    stat, error = git(repo, "diff", "--shortstat", made["job_commit"], accepted)
    if stat is None:
        lines.append(f"  git could not compare {made['job_commit'][:12]} with {accepted[:12]}: {error}")
        return made, lines, None
    made["shortstat"] = stat.decode().strip() or "no difference"
    diff, error = git(repo, "diff", made["job_commit"], accepted)
    found = None
    if diff is not None and diff:
        text, error = git(repo, "patch-id", "--stable", data=diff)
        found = text.decode().split()[0] if text else None
    made["patch_id"] = found
    same = found == DELIVERED_PATCH_ID
    made["commit_is_the_delivered_patch"] = same
    lines.append(f"  from that commit to the accepted commit {accepted[:12]}: {made['shortstat']}; patch identity "
                 f"{found or 'none'}: " + ("EQUAL to the delivered patch: the accepted commit is the commit of the job with that patch "
                                           "and nothing else" if same else f"NOT that of the delivered patch ({DELIVERED_PATCH_ID})"))
    return made, lines, same


def located(repo, job_dir, cell, name):
    """A file that a record of the job names from the root of the checkout, also where the job was moved."""
    first = repo / name
    if first.is_file():
        return first
    marker = f"/{cell}/"
    if marker in name:
        second = job_dir / cell / name.split(marker, 1)[1]
        if second.is_file():
            return second
    raise SummaryError(f"{name} is in neither the checkout nor the job directory")


def all_observations(sb, results, members, occasions, region, carrier_hz, toa):
    """Every observation of the SDK on the axes of the study, by member: the mapping of the tree, kept whole."""
    link = results["links"][0]
    timing = link["source"]["corrections"]["timing_advance"]
    seen = {snapshot["records"][0] // occasions: snapshot for snapshot in link["snapshots"]}
    made = {}
    for item in members:
        snapshot = seen.get(item["member"])
        if snapshot is None:
            made[item["member"]] = None
            continue
        reference = sb.timing_reference_ns(toa.get(item["member"], ()), timing["mode"], timing["max_abs_us"])
        made[item["member"]] = [sb.observation_of(raw, carrier_hz, reference) for raw in snapshot["observations"]]
    return made


class Maps:
    """The delay-Doppler map of every interval of one member of the pair, formed here from the exported grid."""

    def __init__(self, np, srs, directory, region):
        self.np, self.export = np, read_json(directory / "export.json")
        made = self.export
        res, shape = made["srs"], tuple(made["grid"]["shape"])
        self.grid = np.memmap(directory / made["grid"]["file"], dtype="<c8", mode="r", shape=shape)
        self.comb = res["first_subcarrier"] + res["comb_size"] * np.arange(res["pilots"])
        shifts = 12 if res["comb_size"] == 4 else 8
        self.sequence = np.array(srs.sequence(res["sequence_id"] % srs.GROUPS, 0, res["cyclic_shift"], shifts, res["pilots"]))
        self.occasions = made["interval"]["occasions"]
        self.period_s = 1e-9 * made["interval"]["occasion_period_ns"]
        self.delay_cell_ns = 1e9 / (res["pilots"] * res["comb_size"] * made["carrier"]["scs_hz"])
        self.doppler_cell_hz = 1.0 / (self.occasions * self.period_s)
        self.n_delay, self.n_doppler = OVERSAMPLING * res["pilots"], OVERSAMPLING * self.occasions
        step = self.delay_cell_ns / OVERSAMPLING
        low, high = region["delay_ns"]
        ahead = np.arange(0, int(math.floor(high / step)) + 1)
        behind = np.arange(int(math.ceil(low / step)), 0)
        self.bins = np.concatenate([behind % self.n_delay, ahead])
        self.delays_ns = np.concatenate([behind, ahead]) * step
        k = np.arange(self.n_doppler)
        self.dopplers_hz = np.where(k < self.n_doppler // 2, k, k - self.n_doppler) / (self.n_doppler * self.period_s)

    def of(self, member):
        """(path time of the peak in ns, its Doppler in Hz, the peak over the median of the map in dB)."""
        np = self.np
        first = member * self.occasions
        received = np.asarray(self.grid[first:first + self.occasions])[:, :, self.comb].astype(np.complex128)
        squares = received * np.conj(self.sequence)[None, None, :]
        moving = squares - squares.mean(axis=0, keepdims=True)
        delay = np.fft.ifft(moving, n=self.n_delay, axis=2)[:, :, self.bins]
        power = (np.abs(np.fft.fft(delay, n=self.n_doppler, axis=0)) ** 2).sum(axis=1)
        row, column = np.unravel_index(int(np.argmax(power)), power.shape)
        median = float(np.median(power))
        return float(self.delays_ns[column]), float(self.dopplers_hz[row]), decibel(float(power[row, column]) / median)

    def far(self, member):
        """The slow-time residual of one interval at delays that no path of the room reaches: noise."""
        np = self.np
        first = member * self.occasions
        received = np.asarray(self.grid[first:first + self.occasions])[:, :, self.comb].astype(np.complex128)
        squares = received * np.conj(self.sequence)[None, None, :]
        delay = np.fft.ifft(squares - squares.mean(axis=0, keepdims=True), axis=2)
        pilots = delay.shape[2]
        return delay[:, :, pilots // 4: 3 * pilots // 4]


def area_under_curve(labels, logits):
    """The rank statistic of two classes, ties counted half."""
    positives = [value for label, value in zip(labels, logits) if label]
    negatives = [value for label, value in zip(labels, logits) if not label]
    if not positives or not negatives:
        return None
    ordered = sorted(negatives)
    import bisect
    total = 0.0
    for value in positives:
        below = bisect.bisect_left(ordered, value)
        equal = bisect.bisect_right(ordered, value) - below
        total += below + 0.5 * equal
    return total / (len(positives) * len(negatives))


def summarize_cell(np, sb, srs, repo, job_dir, plan, name, say, faults):
    cell_plan, out = plan["cells"][name], job_dir / name
    region, occasions = cell_plan["search_region"], cell_plan["interval"]["occasions"]
    carrier_hz = cell_plan["resource"]["carrier"]["carrier_hz"]
    detect, chain = read_json(out / "detect.json"), read_json(out / "chain.json")
    exports, toa, maps = {}, {}, {}
    for case, _ in CASES:
        exports[case] = read_json(out / "export" / case / "export.json")
        toa[case] = {}
        for line in read_lines(out / "export" / case / "occasions.jsonl"):
            toa[case].setdefault(line["member"], []).append(1e9 * line["toa_s"])
        maps[case] = Maps(np, srs, out / "export" / case, region)
    delay_cell, doppler_cell = maps["positives"].delay_cell_ns, maps["positives"].doppler_cell_hz
    say(f"{name}: an interval of {occasions} occasions; search region {region['delay_ns'][0]:.1f} to "
        f"{region['delay_ns'][1]:.1f} ns and {region['doppler_hz'][0]:.0f} to {region['doppler_hz'][1]:.0f} Hz; one cell is "
        f"{delay_cell:.2f} ns by {doppler_cell:.2f} Hz")
    made = {"cell": name, "delay_cell_ns": delay_cell, "doppler_cell_hz": doppler_cell, "entries": {}, "chain": {}}
    # the map of every member, once
    peaks = {case: {item["member"]: maps[case].of(item["member"]) for item in exports[case]["members"]} for case, _ in CASES}
    for case, _ in CASES:
        made[f"map_peak_over_median_db_{case}"] = sorted(round(value[2], 2) for value in peaks[case].values())
    say(f"  the map of this tool, peak over median: target present {spread([v[2] for v in peaks['positives'].values()], ' dB')}"
        f"; target absent {spread([v[2] for v in peaks['negatives'].values()], ' dB')} (min / median / max)")
    shared = []
    for item in exports["positives"]["members"]:
        absent, present = maps["negatives"].far(item["member"]), maps["positives"].far(item["member"])
        shared.append(float(abs(np.vdot(absent, present)) / math.sqrt(np.vdot(absent, absent).real * np.vdot(present, present).real)))
    made["correlation_of_the_far_delay_residuals_of_the_two_members"] = sorted(round(value, 4) for value in shared)
    say(f"  the two members of an entry at delays that no path reaches: their residuals correlate at {spread(shared, '', 4)} "
        "(min / median / max over the entries; near 1 where both hold one noise realization)")
    entries = [("at_point", detect["arms"].get("at_point")), ("shipped_file", detect["points"].get("shipped_file"))] \
        + [(key, value) for key, value in sorted(detect["controls"].items())]
    kept_decisions = {}
    for label, entry in entries:
        if not entry or "runs" not in entry:
            say(f"  {label}: no decision in the job")
            continue
        if sha256_file(out / entry["decisions"]["file"]) != entry["decisions"]["sha256"]:
            raise SummaryError(f"{out / entry['decisions']['file']} is not the file that the record of {label} binds")
        kept = read_lines(out / entry["decisions"]["file"])
        kept_decisions[label] = kept
        detail = label in ("at_point", "shipped_file")
        again, observed = [], {}
        for case, _ in CASES:
            path = located(repo, job_dir, name, entry["runs"][case]["results"]["file"])
            if sha256_file(path) != entry["runs"][case]["results"]["sha256"]:
                raise SummaryError(f"{path} is not the file that the record of {label} binds")
            results = read_json(path)
            link = results["links"][0]
            stated = (sb.path_time_ns(link["range_resolution_m"]),
                      abs(sb.doppler_hz(link["velocity_resolution_mps"], carrier_hz)))
            again += sb.import_results(results, exports[case]["members"], occasions, region, carrier_hz, toa[case])
            observed[case] = all_observations(sb, results, exports[case]["members"], occasions, region, carrier_hz, toa[case])
        differ = sum(first != second for first, second in zip(kept, again)) + abs(len(kept) - len(again))
        if differ:
            faults.append(f"{name} {label}: {differ} of {len(kept)} decisions formed again differ from the kept ones")
        say(f"  {label} at cfar.pfa {entry['pfa']}: reads as written, {len(kept) - differ} of {len(kept)} decisions formed "
            "again are the kept ones")
        record = {"pfa": entry["pfa"], "decisions": len(kept), "decisions_that_differ": differ, "labels": {},
                  "resolution_that_the_sdk_states": {"ns": stated[0], "hz": stated[1]}}
        partner = {item["member"]: item for item in kept if not item["label"]}
        for case, wanted in CASES:
            rows = [item for item in kept if item["label"] == wanted]
            eligible = [item for item in rows if item["eligible"]]
            alerts = [item for item in eligible if item["alert"]]
            total = sum(item["observations"] for item in eligible)
            inside = sum(item["inside"] for item in eligible)
            outside = sum(item["outside"] for item in eligible)
            with_outside = sum(1 for item in eligible if item["outside"])
            with_any = sum(1 for item in eligible if item["observations"])
            strongest = [item["strongest"] for item in alerts]
            near_strongest = near_any = near_stated = 0
            apart, off_ns, off_hz, by_member, off_the_mover = [], [], [], [], []
            for item in alerts:
                tau, shift, _ = peaks[case][item["member"]]
                found = [one for one in observed[case][item["member"]] or [] if sb.inside(one, region)]
                nearest = min(found, key=lambda one: math.hypot((one["path_time_ns"] - tau) / delay_cell,
                                                                (one["doppler_hz"] - shift) / doppler_cell))
                off_ns.append(nearest["path_time_ns"] - tau)
                off_hz.append(nearest["doppler_hz"] - shift)
                by_member.append([item["episode_id"], round(off_ns[-1], 3), round(off_hz[-1], 3)])
                if abs(off_ns[-1]) <= stated[0] and abs(off_hz[-1]) <= stated[1]:
                    near_stated += 1
                else:
                    off_the_mover.append((item, nearest, tau, shift))
                close = [one for one in found if abs(one["path_time_ns"] - tau) <= delay_cell
                         and abs(one["doppler_hz"] - shift) <= doppler_cell]
                best = item["strongest"]
                if abs(best["path_time_ns"] - tau) <= delay_cell and abs(best["doppler_hz"] - shift) <= doppler_cell:
                    near_strongest += 1
                if close:
                    near_any += 1
                else:
                    apart.append((item, tau, shift))
            word = "target present" if wanted else "target absent"
            say(f"    {word}: {len(alerts)} of {len(eligible)} alert ({len(rows) - len(eligible)} skipped); {total} "
                f"observations, {inside} inside the region and {outside} outside, in {with_outside} members; {with_any} "
                "members hold an observation anywhere")
            tally = {"of": len(rows), "eligible": len(eligible), "alerts": len(alerts), "observations": total,
                     "inside": inside, "outside": outside, "members_with_an_observation_outside": with_outside,
                     "members_with_an_observation_anywhere": with_any,
                     "strongest_within_one_cell_of_the_map_peak": near_strongest,
                     "an_observation_within_one_cell_of_the_map_peak": near_any, "listed": []}
            if strongest and detail:
                say(f"      the strongest inside: path time {spread([s['path_time_ns'] for s in strongest], ' ns')}; "
                    f"|Doppler| {spread([abs(s['doppler_hz']) for s in strongest], ' Hz')}; strength "
                    f"{spread([decibel(s['snr']) for s in strongest], ' dB')}; direct path "
                    f"{spread([item['direct_path_ns'] for item in alerts], ' ns')}")
            if wanted and alerts:
                say(f"      against the map of this tool: the strongest lies within one cell of the map peak in "
                    f"{near_strongest} of {len(alerts)}, and some observation inside the region does in {near_any} of "
                    f"{len(alerts)}; the nearest observation lies {spread(off_ns, ' ns', 2)} and "
                    f"{spread(off_hz, ' Hz', 2)} from the peak")
                tally["nearest_observation_minus_map_peak"] = {"ns": sorted(round(value, 3) for value in off_ns),
                                                               "hz": sorted(round(value, 3) for value in off_hz),
                                                               "by_member": by_member}
                tally["nearest_within_the_resolution_that_the_sdk_states"] = near_stated
                with_partner = sum(1 for item in alerts if partner.get(item["member"], {}).get("alert"))
                tally["alerts_whose_target_absent_partner_alerts"] = with_partner
                say(f"      against the resolution that the SDK states, {stated[0]:.1f} ns by {stated[1]:.2f} Hz: the nearest "
                    f"observation lies within it in {near_stated} of {len(alerts)}; the target-absent partner of {with_partner} "
                    "of these alerts alerts as well")
                tally["beyond_the_stated_resolution"] = []
                for item, nearest, tau, shift in off_the_mover:
                    other = partner.get(item["member"])
                    text = (f"{item['episode_id']}: the nearest observation, {nearest['path_time_ns']:.1f} ns "
                            f"{nearest['doppler_hz']:+.1f} Hz at {decibel(nearest['snr']):.1f} dB, against the map peak at "
                            f"{tau:.1f} ns {shift:+.1f} Hz; its target-absent partner "
                            + (f"alerts at {other['strongest']['path_time_ns']:.1f} ns {other['strongest']['doppler_hz']:+.1f} Hz "
                               f"at {decibel(other['strongest']['snr']):.1f} dB" if other and other.get("alert") else "is quiet"))
                    tally["beyond_the_stated_resolution"].append(text)
                for text in tally["beyond_the_stated_resolution"][:6]:
                    say(f"        beyond that resolution: {text}")
                if len(off_the_mover) > 6:
                    say(f"        and {len(off_the_mover) - 6} more, in summary.json")
                tally["apart"] = []
                for item, tau, shift in apart:
                    best = item["strongest"]
                    tally["apart"].append(f"{item['episode_id']}: SDK {best['path_time_ns']:.1f} ns {best['doppler_hz']:+.1f} Hz, "
                                          f"map {tau:.1f} ns {shift:+.1f} Hz at {peaks[case][item['member']][2]:.1f} dB over median")
                for text in tally["apart"][:6]:
                    tally["listed"].append(text)
                    say(f"        apart: {text}")
                if len(apart) > 6:
                    say(f"        and {len(apart) - 6} more, in summary.json")
            conditions = {item["member"]: item["condition"] for item in exports[case]["members"]}
            if not detail:
                pass
            elif wanted:
                missed = [one for one in eligible if not one["alert"]]
                tally["missed"] = []
                for item in missed:
                    tau, shift, level = peaks[case][item["member"]]
                    where = conditions[item["member"]]
                    tally["missed"].append(f"{item['episode_id']} ({where['clutter']}, {where['snr_db']:g} dB): the map peak is "
                                           f"{level:.1f} dB over median at {tau:.1f} ns {shift:+.1f} Hz; the SDK made "
                                           f"{item['observations']} observations")
                if missed:
                    say(f"      missed {len(missed)}: the map peak of those intervals is "
                        f"{spread([peaks[case][one['member']][2] for one in missed], ' dB')} over median")
                for text in tally["missed"][:8]:
                    tally["listed"].append("missed " + text)
                    say(f"      missed: {text}")
                if len(missed) > 8:
                    say(f"      and {len(missed) - 8} more, in summary.json")
            else:
                for item in alerts[:8]:
                    best, where = item["strongest"], conditions[item["member"]]
                    level = peaks[case][item["member"]][2]
                    text = (f"{item['episode_id']} ({where['clutter']}, {where['snr_db']:g} dB): {best['path_time_ns']:.1f} ns "
                            f"{best['doppler_hz']:+.1f} Hz at {decibel(best['snr']):.1f} dB; the map peak of that interval is "
                            f"{level:.1f} dB over median")
                    tally["listed"].append("alert " + text)
                    say(f"      alert: {text}")
            record["labels"][case] = tally
        made["entries"][label] = record
    # the chain of this project
    for head in chain.get("heads", []):
        tag = head["window"]
        path = out / "chain" / "scores" / f"{tag}.json"
        if not path.is_file():
            say(f"  this project's chain {tag}: no score file")
            continue
        scores = read_json(path)
        labels, logits, threshold = scores["labels"], scores["logits"], head["threshold"]["logit"]
        positives = [value for label, value in zip(labels, logits) if label]
        negatives = [value for label, value in zip(labels, logits) if not label]
        top = max(negatives)
        area = area_under_curve(labels, logits)
        detected, alerting = sum(value > threshold for value in positives), sum(value > threshold for value in negatives)
        clear = sum(value > top for value in positives)
        made["chain"][tag] = {"threshold_logit": threshold, "negatives": len(negatives), "positives": len(positives),
                              "largest_negative_logit": top, "smallest_positive_logit": min(positives),
                              "detected": detected, "alerts": alerting, "positives_above_every_negative": clear,
                              "area_under_curve": area}
        say(f"  this project's chain {tag} ({head['id']}): threshold {threshold:.3f}; at it {detected} of {len(positives)} "
            f"detected and {alerting} of {len(negatives)} alert; negatives up to {top:.3f}, positives from "
            f"{min(positives):.3f}; {clear} of {len(positives)} positives lie above every negative; area under the curve "
            f"{area:.4f}")
        if tag == "i32" and "at_point" in kept_decisions:
            ours = {}
            for window, label, value in zip(scores["windows"], labels, logits):
                _, episode, case, _ = window.split("/")
                ours[(episode, label)] = value
            for item in kept_decisions["at_point"]:
                value = ours.get((item["episode_id"], item["label"]))
                if value is None or not item["eligible"]:
                    continue
                if bool(item["alert"]) != (value > threshold):
                    case = "positives" if item["label"] else "negatives"
                    where = {one["member"]: one["condition"] for one in exports[case]["members"]}[item["member"]]
                    level = peaks[case][item["member"]][2]
                    text = (f"{item['episode_id']} target {'present' if item['label'] else 'absent'} ({where['clutter']}, "
                            f"{where['snr_db']:g} dB): the SDK {'alerts' if item['alert'] else 'is quiet'}, this project's "
                            f"chain {'alerts' if value > threshold else 'is quiet'} at {value:.3f}; map peak {level:.1f} dB "
                            "over median")
                    made["chain"].setdefault("decided_differently", []).append(text)
            differently = made["chain"].get("decided_differently", [])
            say(f"  the pair of F4 decides differently on {len(differently)} of {len(kept_decisions['at_point'])} members"
                + (":" if differently else ""))
            for text in differently[:12]:
                say(f"    {text}")
    return made


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, type=Path, help="the checkout that holds the job and the code of I-08")
    parser.add_argument("--job", type=Path, help="the job directory; by default the one of the plan that the tree holds")
    parser.add_argument("--accepted", default=ACCEPTED_COMMIT, help="the commit that the gate of I-08 ran at")
    parser.add_argument("--out", type=Path, help="where summary.txt and summary.json go: outside the checkout")
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    if not (repo / "src" / "ocudu_cuda_isac" / "evaluation" / "srs_baseline.py").is_file():
        sys.exit(f"{repo} holds no code of I-08")
    sys.path.insert(0, str(repo / "src"))
    try:
        import numpy as np
    except ImportError:
        sys.exit("NumPy is missing: run this tool with the interpreter of the environment isac")
    from ocudu_cuda_isac.evaluation import srs_baseline as sb
    from ocudu_cuda_isac.sensing.sources import srs

    if args.job:
        job_dir = args.job.expanduser().resolve()
    else:
        found = sorted((repo / "results" / "runs").glob("i08-baseline-*"))
        if len(found) != 1:
            sys.exit(f"{repo / 'results' / 'runs'} holds {len(found)} job directories i08-baseline-*: name one with --job")
        job_dir = found[0]
    job = read_json(job_dir / "job.json")
    plan = job["plan"]
    out = (args.out or Path.home() / f"i08-summary-{plan['sha256'][:16]}").expanduser().resolve()
    if out == repo or repo in out.parents:
        sys.exit(f"{out} lies inside the checkout: an untracked file there fails 'committed tree' at the next gate")
    lines, faults = [], []

    def say(text):
        lines.append(text)

    say(f"Summary of the kept job {job_dir.name} of I-08, mode {plan.get('mode')}: read only, a diagnostic by rule 20, and "
        "every figure below is provisional until a step under a gate has produced it again")
    facts, text, same = provenance(repo, job, args.accepted)
    lines.extend(text)
    kept = [path for path in job_dir.rglob("*") if path.is_file()]
    size = sum(path.stat().st_size for path in kept)
    facts["files"], facts["bytes"] = len(kept), size
    say(f"  the job directory holds {len(kept)} files and {size / 1e9:.2f} GB")
    if same is False:
        faults.append("the accepted commit is not the commit of the job plus the delivered patch")
    summary = {"schema": "i08-summary/v2", "job": job_dir.name, "provenance": facts, "cells": {}}
    try:
        for name in sorted(plan["cells"]):
            summary["cells"][name] = summarize_cell(np, sb, srs, repo, job_dir, plan, name, say, faults)
    except (SummaryError, sb.BaselineError, OSError, KeyError, ValueError) as error:
        faults.append(f"stopped: {error!r}")
    summary["faults"] = faults
    say("REPRODUCTION HELD: every decision formed again is the kept one" + ("" if same is None else
                                                                             ", and the accepted commit is the job's commit "
                                                                             "plus the delivered patch")
        if not faults else "REPRODUCTION FAILED: " + "; ".join(faults))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print("\n".join(lines))
    print(f"Written: {out / 'summary.txt'} and {out / 'summary.json'}. Send back summary.txt.")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
