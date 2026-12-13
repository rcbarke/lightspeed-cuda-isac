"""The evaluator of the stage matrix (implementation index I-06, selector domain_matrix).

What stands between a research set and the rows of ocudu_cuda_isac.evaluation.domain_matrix:

  table        the open groups of a traced research set as a split table, from the manifest of the
               set and the manifest of each entry, each against its hash. No array is opened
  specs        the window of each chain at a cell, from the cell profile and the trace of the set
  Replay       what one capture replays: for each record, the arrays of its entry, the pilot
               rectangle of its grant and the transmit grid, by the keys that the record carries
  windows      every record of a capture through the accepted streams of both chains, once per
               arm: the four stages on the pilot support, and the receiver's estimate on every
               subcarrier. The samples of a capture are written beside it
  scores       a frozen artifact on the windows of any stage of its support, with the arithmetic
               of its deployment, and the threshold of that pairing frozen on validation negatives

The streams, the sample sets, the fits and the scoring are those of the accepted modules,
ocudu_cuda_isac.sensing.cusense, .features and .presence, called and not copied. A stage is
handed to them as records in the layout of the observer (ocudu_cuda_isac.episodes.stage_views).

Evaluator only: this module reads labels, positions and the stored channel. It needs NumPy and PyTorch,
through the modules it calls.
"""

import json
import math
from pathlib import Path
import struct

from ..evaluation import domain_matrix as dm
from ..evaluation import workshop as ws
from ..sensing import cusense, features, presence
from ..sensing import pilot_ls as o2_reference
from . import cusense_frontend, presence_head
from . import episode as episodes
from . import grid_apply as replay
from . import pilot_ls as pl
from . import research_set as research
from . import stage_views as views

WINDOWS_SCHEMA = "domain-windows/v1"
CAPTURE_SCHEMA = "domain-capture/v1"
SCORES_SCHEMA = "domain-scores/v1"
ROLES = ws.OPEN_GROUPS
REFERENCE_ARM = "o2"      # the arm whose windows name the windows of a cell: the record of the observer
DIAGONAL_TOLERANCE = 1e-4  # a frozen threshold against the one computed here again, in logits


class DomainMatrixError(ValueError):
    """The stage matrix cannot be formed from what a run left. The message says why."""


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DomainMatrixError(f"cannot read {path}: {error}") from None


# ---------------------------------------------------------------- the open groups of a set
def spread(rows, count):
    """Some rows of a group, spread over it in the order of the set. Every row where count is None."""
    if count is None or count >= len(rows):
        return list(rows)
    if type(count) is not int or count < 1:
        raise DomainMatrixError("a quick check takes at least one entry of a group")
    return [rows[(index * len(rows)) // count] for index in range(count)]


def table_of(set_dir, protocol, take=None):
    """The training and the validation entries of a traced research set as a split table.

    take, {"training": n, "validation": m}, keeps some entries of each group for a quick check.
    The group of an entry is that of its trajectory, as the set fixed it before a trace. A group
    that the protocol does not open is not read (rule 1). Each row carries what a row of the
    matrix cites of its inputs: the hash of the entry manifest, the seed and the level of its
    noise and the record of each grant. Returns (table, set manifest).
    """
    set_dir = Path(set_dir)
    try:
        manifest = research.load_manifest(set_dir)
        listed = {group: spread(research.rows_of(manifest, group, protocol), (take or {}).get(group)) for group in ROLES}
    except research.ResearchError as error:
        raise DomainMatrixError(str(error)) from None
    rows, keys = [], set()
    for group in ROLES:
        for row in listed[group]:
            directory = (set_dir / row["directory"]).resolve()
            if research.file_sha256(directory / "manifest.json") != row["manifest_sha256"]:
                raise DomainMatrixError(f"the manifest of episode {row['episode_id']} differs from the set manifest")
            entry = read_json(directory / "manifest.json")
            try:
                made = {case["id"]: o2_reference.opaque_key(case["realization_id"]) for case in entry["cases"]}
                if sorted(made) != sorted(episodes.CASES) or any(key in keys for key in made.values()) \
                        or {case["id"]: case["realization_id"] for case in entry["cases"]} != row["realizations"]:
                    raise DomainMatrixError(f"episode {row['episode_id']} is no matched pair under its own keys")
                keys.update(made.values())
                rows.append({"episode_id": row["episode_id"], "trajectory": row["trajectory"], "group": group,
                             "directory": str(directory), "periods": entry["schedule"]["periods"],
                             "opportunities": row["opportunities"], "keys": made,
                             "grid_gain": replay.entry_calibration(entry)[0],
                             "manifest_sha256": row["manifest_sha256"], "noise_seed": entry["noise"]["seed"],
                             "snr_db": entry["noise"]["snr_db"], "condition": row["condition"],
                             "grants": {name: item["record_sha256"] for name, item in sorted(entry["grants"].items())}})
            except (KeyError, TypeError, replay.GridApplyError) as error:
                raise DomainMatrixError(f"the entry {row['episode_id']} is incomplete: {error!r}") from None
    table = {"schema": presence_head.SPLIT_SCHEMA, "set_id": manifest["set_id"], "set_status": manifest["status"],
             "config_sha256": manifest["config_sha256"], "assignment_sha256": manifest["assignment_sha256"],
             "unit": "trajectory", "rule": manifest["assignment_rule"],
             "groups": {group: sorted({row["trajectory"] for row in rows if row["group"] == group}) for group in ROLES},
             "labels": {case: int(present) for case, present in episodes.CASES.items()},
             "counts": {group: sum(row["group"] == group for row in rows) for group in ROLES}, "episodes": rows}
    if any(not table["groups"][group] for group in ROLES) \
            or set(table["groups"]["training"]) & set(table["groups"]["validation"]):
        raise DomainMatrixError("the entries read hold no trajectory of a group, or one trajectory in both groups")
    return table, manifest


def inputs_of(table, set_sha256, group):
    """The domain-inputs/v1 record of one group of a table: what every arm of a cell was formed from."""
    return dm.inputs_record(table["set_id"], set_sha256, table["assignment_sha256"], group, [
        {"episode": row["episode_id"], "manifest_sha256": row["manifest_sha256"], "noise_seed": row["noise_seed"],
         "snr_db": row["snr_db"], "grants": row["grants"]} for row in table["episodes"] if row["group"] == group])


def expected_windows(table, group):
    """The window keys that the entries of one group hold: every member of every pair at every period."""
    return [(table["set_id"], row["episode_id"], case, period) for row in table["episodes"] if row["group"] == group
            for case in sorted(episodes.CASES) for period in range(row["periods"])]


# ---------------------------------------------------------------- specifications
def arm_names():
    """The arms of a cell by chain: {chain: [(name, stage, support)]}."""
    every = [(dm.arm_name(stage, support), stage, support) for stage, support in dm.arms()]
    return {"cusense_like": every, "delay_doppler": [item for item in every if item[2] == dm.PAIRED_SUPPORT]}


def cnn_spec(cell, arm, profile, derived, slots):
    """The window of the cuSense-like chain at a cell: the uplink slots of one period.

    An arm on the pilot support reads the layout of the observer, whatever stage it holds. The
    deployed entry reads the receiver's estimate on every subcarrier of the allocation.
    """
    deployed = arm.endswith("-deployed")
    entry = "o3_fp16" if deployed else "o2_comb"
    planes, symbols, pilots = derived["o2"]["shape"]
    try:
        return cusense.check_spec({
            "schema": cusense.SPEC_SCHEMA, "spec_id": f"ws-{dm.CELL_SHORT[cell]}-cnn-{arm}",
            "input": dict(cusense.INPUTS[entry], entry=entry),
            "radio": {"scs_khz": profile["carrier"]["scs_khz"], "period_slots": derived["tdd_period_slots"]},
            "window": {"slots_in_period": list(slots), "min_valid_fraction": 0.9},
            "support": {"first_subcarrier": 0, "subcarrier_step": 1 if deployed else 2,
                        "subcarriers": derived["subcarriers"] if deployed else pilots, "dmrs_symbols": symbols,
                        "rx": planes},
            "steps": {"ingest": cusense.INPUTS[entry]["layout"], "window": "coherent_mean",
                      "clutter": "background_magnitude", "symbols": "dmrs_mean", "normalizer": "zscore_global"},
            "validity": {"tau": cusense.PUBLISHED_TAU}})
    except cusense.CuSenseError as error:
        raise DomainMatrixError(f"the window of the cuSense-like chain at {cell} is refused: {error}") from None


def dd_spec(cell, arm, profile, derived, slots, settings):
    """The window of the delay-Doppler branch at a cell: the DM-RS symbols of the uplink slots of one period.

    The samples of such a window are not on one grid, so the Doppler step is the transform at
    their actual times, on the grid that settings declares.
    """
    try:
        return features.check_spec({
            "schema": features.SPEC_SCHEMA, "spec_id": f"ws-{dm.CELL_SHORT[cell]}-dd-{arm}",
            "input": {"stage": "O2", "source": "pusch_dmrs", "layout": views.VIEW_LAYOUT, "dtype": views.VIEW_DTYPE},
            "radio": {"scs_khz": profile["carrier"]["scs_khz"], "period_slots": derived["tdd_period_slots"]},
            "sequence": {"slots_in_period": list(slots), "reference_symbols": list(range(derived["dmrs_symbols"]))},
            "window": {"periods": 1, "hop_periods": 1, "min_valid_fraction": 0.9},
            "steps": {"cube": "comb_cube", "static": settings["static"], "delay": "ifft", "doppler": "ndft",
                      "features": "dd_compact"},
            "view": {"delay_bins": settings["delay_bins"], "doppler_grid": dict(settings["doppler_grid"]),
                     "floor_db": settings["floor_db"]}})
    except (features.FeaturesError, KeyError, TypeError) as error:
        raise DomainMatrixError(f"the window of the delay-Doppler branch at {cell} is refused: {error}") from None


def specs_of(cell, profile, derived, slots, settings):
    """Every specification of a cell: {chain: {arm: spec}}."""
    names = arm_names()
    return {"cusense_like": {arm: cnn_spec(cell, arm, profile, derived, slots) for arm, _, _ in names["cusense_like"]},
            "delay_doppler": {arm: dd_spec(cell, arm, profile, derived, slots, settings)
                              for arm, _, _ in names["delay_doppler"]}}


# ---------------------------------------------------------------- one capture
class Replay:
    """What one capture replays, by the keys that its records carry.

    channel is the channel plan of the capture and plan the plan of its tapped run. Each
    opportunity names its entry, its case, its index in the entry and its grant; a grant names
    the pilot rectangle of its sensing source and its transmit grid.
    """

    def __init__(self, channel, plan):
        try:
            self.gain = channel["gain"]["value"]
            sources = {item["grant_id"]: pl.load_source(item) for item in plan["sources"]}
            self.lattices = {name: views.Lattice(source) for name, source in sources.items()}
            self.grids = {grant["grant_id"]: views.transmit_grid(grant["x"]["path"]) for grant in channel["grants"]}
            names = {name: case for case, name in episodes.FILES.items() if case in episodes.CASES}
            self.entries, self.manifests, owner = {}, {}, {}
            for source in channel["sources"]:
                path = Path(source["h"]["path"])
                if str(path.parent) not in self.entries:
                    self.entries[str(path.parent)] = views.Entry(path.parent)
                    self.manifests[str(path.parent)] = read_json(path.parent / "manifest.json")
                owner[source["realization_id"]] = (str(path.parent), names[path.name])
            self.where, self.truth = {}, {}
            for item in channel["opportunities"]:
                directory, case = owner[item["realization_id"]]
                episode = o2_reference.opaque_key(item["realization_id"])
                opportunity = o2_reference.opaque_key(item["opportunity_id"])
                self.where[(int(episode, 16), int(opportunity, 16))] = (directory, case, item["index"], item["grant_id"])
                known = self.truth.setdefault(episode, {"present": episodes.CASES[case], "entry": directory,
                                                        "opportunities": {}})
                place = self.manifests[directory]["cases"][1]["truth"][item["index"]] if episodes.CASES[case] else None
                known["opportunities"][opportunity] = {
                    "index": item["index"], "cell": None if place is None else [int(v) for v in place["cell"]],
                    "position_m": None if place is None else [float(v) for v in place["position_m"][:2]]}
        except (KeyError, IndexError, TypeError, pl.PilotLsPlanError, views.StageViewError) as error:
            raise DomainMatrixError(f"the plans of the capture do not name what its records were formed from: "
                                    f"{error!r}") from None

    def stages(self, record, executed):
        """The four stages of the opportunity of one O2 record on its pilot support: {stage: (values, valid)}."""
        header = record.header
        found = self.where.get((header["episode"], header["opportunity"]))
        if found is None:
            raise DomainMatrixError(f"the record {header['sequence']} names an opportunity that the capture did not replay")
        directory, case, index, grant = found
        lattice, entry = self.lattices[grant], self.entries[directory]
        if tuple(record.shape) != lattice.shape:
            raise DomainMatrixError(f"the record {header['sequence']} has the shape {list(record.shape)}, and the source of "
                                    f"its grant {list(lattice.shape)}")
        h = entry.h(case, index)
        return {"o0_reference": views.o0_view(lattice, h, self.gain),
                "o1_grid": views.o1_view(lattice, h, self.grids[grant], entry.w(index), self.gain),
                "o2_pilot_ls": views.o2_view(record),
                "o3_executed": views.o3_view(executed, record)}

    def close(self):
        for entry in self.entries.values():
            entry.close()


class _Features:
    """The lines of a feature stream under the names that the sample join of the accepted head reads."""

    def __init__(self, lines, stream):
        self.lines, self.ok = lines, [line for line in lines if line["status"] == "ok"]
        self.report = {"counts": dict(stream.counts)}


def capture_windows(context, archives, specs, table, role, keys, tolerance, directory, arms=None):
    """Every record of one capture through the streams of both chains, once per arm. Returns a domain-capture/v1 part.

    archives maps "o2" and "o3" to the verified archives of the capture, and specs is specs_of().
    The samples of each arm are written into directory, which must not exist. The control of the
    step is taken here on every opportunity: the least squares of the grid at ingress against the
    record of the observer, on the pilot support. arms names the arms that are formed, where
    the records of a capture do not hold every one: the estimates that a second receiver formed
    lie on the pilot support, and hold no arm on every subcarrier. The arm of the observer is
    among them.
    """
    directory = Path(directory)
    if directory.exists():
        raise DomainMatrixError(f"{directory} already exists. The samples of a capture are never overwritten.")
    names = arm_names()
    if arms is not None:
        unknown = [arm for arm in arms if arm not in [name for name, _, _ in names["cusense_like"]]]
        if unknown or REFERENCE_ARM not in arms:
            raise DomainMatrixError(f"the arms {list(arms)} are not arms of a cell that hold the arm {REFERENCE_ARM}")
        names = {chain: [item for item in found if item[0] in arms] for chain, found in names.items()}
    stage_of = {arm: stage for arm, stage, _ in names["cusense_like"]}
    cnn = {arm: cusense.WindowStream(specs["cusense_like"][arm]) for arm in stage_of}
    dd = {arm: features.Stream(specs["delay_doppler"][arm]) for arm, _, _ in names["delay_doppler"]}
    lines = {"cusense_like": {arm: [] for arm in cnn}, "delay_doppler": {arm: [] for arm in dd}}
    control, steps, executed_steps = [], {}, set()
    by_opportunity = archives["o3"].by_opportunity
    for record in archives["o2"].records:
        executed = by_opportunity.get(record.header["opportunity"])
        if executed is None:
            raise DomainMatrixError(f"the opportunity of the O2 record {record.header['sequence']} has no O3 record")
        try:
            found = context.stages(record, executed)
        except views.StageViewError as error:
            raise DomainMatrixError(f"the record {record.header['sequence']}: {error}") from None
        control.append(views.compare(*found["o1_grid"], *found["o2_pilot_ls"], tolerance))
        executed_steps.add(views.steps_of(executed))
        bits = {"o0_reference": views.STEPS["o0_reference"], "o1_grid": views.steps_of(record),
                "o2_pilot_ls": views.steps_of(record), "o3_executed": views.steps_of(executed)}
        for arm in dd:
            stage = stage_of[arm]
            view = record if stage == "o2_pilot_ls" else views.view_record(record, *found[stage], bits[stage])
            steps[arm] = bits[stage]
            lines["cusense_like"][arm] += cnn[arm].push(view)
            lines["delay_doppler"][arm] += dd[arm].push(view)
    for record in archives["o3"].records:
        for arm, stage, support in names["cusense_like"]:
            if support == dm.DEPLOYED_SUPPORT:
                lines["cusense_like"][arm] += cnn[arm].push(record)
                steps[arm] = views.steps_of(record)
    directory.mkdir(parents=True)
    accounts, identifiers = {"cusense_like": {}, "delay_doppler": {}}, {}
    try:
        for arm, stream in cnn.items():
            sealed = cusense.seal(lines["cusense_like"][arm], stream)
            means, counts = cusense.stacked(stream)
            rows, means, counts, account = cusense_frontend.samples(sealed, means, counts, table, role, context.truth, keys)
            cusense.write_samples(directory / f"cusense_like-{arm}.jsonl", rows, means, counts)
            accounts["cusense_like"][arm] = dict(account, counts=dict(stream.counts))
            identifiers[("cusense_like", arm)] = [row["window"] for row in rows]
        for arm, stream in dd.items():
            rows, account = presence_head.samples(_Features(lines["delay_doppler"][arm], stream), table, role, keys)
            presence.write_samples(directory / f"delay_doppler-{arm}.jsonl", rows)
            accounts["delay_doppler"][arm] = account
            identifiers[("delay_doppler", arm)] = [row["window"] for row in rows]
    except (cusense.CuSenseError, presence.PresenceError, cusense_frontend.CuSenseFrontendError,
            presence_head.PresenceHeadError) as error:
        raise DomainMatrixError(f"the windows of the capture give no samples: {error}") from None
    # The windows of a capture, named once: by the pair, the member and the period within the entry.
    lookup = presence_head.by_key(table)
    first, windows = {}, {}
    for line in lines["cusense_like"][REFERENCE_ARM]:
        if line["window"] is not None:
            key = line["window"]["episode"]
            first[key] = min(first.get(key, line["window"]["period"]), line["window"]["period"])
    for line in lines["cusense_like"][REFERENCE_ARM]:
        if line["status"] == "ok":
            known = lookup[line["window"]["episode"]]
            windows[line["window"]["id"]] = {"episode": known["pair"], "case": known["case"],
                                             "period": line["window"]["period"] - first[line["window"]["episode"]]}
    wanted = sorted(windows)
    same = all(sorted(found) == wanted for found in identifiers.values())
    return {"schema": CAPTURE_SCHEMA, "role": role, "records": {name: len(archives[name].records) for name in archives},
            "control": views.merge_comparisons(control), "windows": windows, "same_windows": same,
            "accounts": accounts, "producer_steps": {arm: views.step_names(bits) for arm, bits in steps.items()},
            "executed_steps": sorted({name for bits in executed_steps for name in views.step_names(bits)}),
            "payload_bytes": {"o2": archives["o2"].records[0].header["payload_bytes"] if archives["o2"].records else None,
                              "o3": archives["o3"].records[0].header["payload_bytes"] if archives["o3"].records else None}}


def merge_parts(parts_dirs, chain, arm):
    """The samples of one arm over the captures of one role, as one set: rows and, for the CNN, tensors."""
    if chain == "delay_doppler":
        rows = [row for directory in parts_dirs for row in presence.read_samples(Path(directory) / f"{chain}-{arm}.jsonl")]
        if not rows:
            raise DomainMatrixError(f"the arm {arm} of {chain} holds no window")
        return rows, None, None
    try:
        found = [cusense.read_samples(Path(directory) / f"{chain}-{arm}.jsonl") for directory in parts_dirs]
        return cusense_frontend.merge_samples([(part.rows, part.means, part.counts) for part in found])
    except (cusense.CuSenseError, cusense_frontend.CuSenseFrontendError) as error:
        raise DomainMatrixError(f"the samples of the arm {arm} of {chain} cannot be merged: {error}") from None


# ---------------------------------------------------------------- radio outcome of a replay
def service_times(records):
    """The PUSCH service time of the decodes of some radio records, by backend, the first use of each run left out."""
    made = {}
    for record in records:
        timing = record.get("timing") or {}
        if timing.get("service_us") is None or timing.get("first_use") or record.get("outcome") != "decoded":
            continue
        made.setdefault(str(record.get("backend")), []).append(float(timing["service_us"]))
    result = {}
    for backend, times in sorted(made.items()):
        times.sort()
        result[backend] = {"count": len(times), "mean_us": sum(times) / len(times), "p50_us": times[len(times) // 2],
                           "p99_us": times[min(len(times) - 1, math.ceil(0.99 * len(times)) - 1)], "max_us": times[-1]}
    return result


def merge_times(parts):
    """Service times of several captures as one statement: the counts added, the largest p99 and maximum kept."""
    made = {}
    for part in parts:
        for backend, item in part.items():
            total = made.setdefault(backend, {"count": 0, "sum": 0.0, "p50_us": [], "p99_us": 0.0, "max_us": 0.0})
            total["count"] += item["count"]
            total["sum"] += item["mean_us"] * item["count"]
            total["p50_us"].append(item["p50_us"])
            total["p99_us"], total["max_us"] = max(total["p99_us"], item["p99_us"]), max(total["max_us"], item["max_us"])
    return {backend: {"count": item["count"], "mean_us": item["sum"] / item["count"],
                      "p50_us_median_of_runs": sorted(item["p50_us"])[len(item["p50_us"]) // 2],
                      "p99_us_largest_of_runs": item["p99_us"], "max_us": item["max_us"]}
            for backend, item in sorted(made.items()) if item["count"]}


def executed_paths(records):
    """backend -> executed path -> count over some radio records, with the reason of every fallback."""
    paths, reasons = {}, set()
    for record in records:
        path = record.get("path") if isinstance(record.get("path"), dict) else {}
        counts = paths.setdefault(str(record.get("backend")), {})
        counts[str(path.get("executed"))] = counts.get(str(path.get("executed")), 0) + 1
        if path.get("fallback"):
            reasons.add(str(path["fallback"]))
    return paths, sorted(reasons)


# ---------------------------------------------------------------- scores of a frozen artifact
def window_lines(rows, windows, set_id):
    """A window line per sample row, in order: the key that joins two arms, and the label."""
    made = []
    for row in rows:
        known = windows.get(row["window"])
        if known is None:
            raise DomainMatrixError(f"the window {row['window']} is not among the windows of the cell")
        made.append({"set": set_id, "episode": known["episode"], "case": known["case"], "period": known["period"],
                     "window": row["window"], "label": row["label"]})
    return made


def score_cnn(model, samples):
    """Every window of a sample set through one frozen model: (logits, position errors in metres or None).

    The arithmetic is that of the deployment: one window at a time, float32, from the tensors of
    the window. The model reads a window of any stage that has the shape it was fitted on.
    """
    logits, errors = [], []
    try:
        for index, row in enumerate(samples.rows):
            scored = model.score(samples.means[index], samples.counts[index])
            logits.append(float(scored["logit"]))
            errors.append(math.dist(cusense.locate(scored["map"], model.grid)["position_m"], row["position_m"])
                          if row["label"] == 1 else None)
    except cusense.CuSenseError as error:
        raise DomainMatrixError(f"the model {model.artifact.sha256[:16]} does not score these windows: {error}") from None
    return logits, errors


def score_dd(artifact, rows):
    """Every window of a sample file through one frozen linear head, as its deployment computes it."""
    manifest = artifact.manifest
    try:
        values = struct.unpack(f"<{manifest['weights']['count']}f", artifact.weights)
        return [float(value) for value in presence.logits_of(rows, artifact.vector, artifact.columns,
                                                             manifest["normalizer"], values[:-1], values[-1])]
    except (presence.PresenceError, struct.error, KeyError) as error:
        raise DomainMatrixError(f"the head {artifact.sha256[:16]} does not score these windows: {error}") from None


def position_statistics(errors):
    """The position error of the target-present windows of one arm: count, mean and nearest-rank percentiles."""
    values = sorted(value for value in errors if value is not None)
    if not values:
        return None
    rank = lambda share: values[min(len(values) - 1, max(0, math.ceil(share * len(values)) - 1))]  # noqa: E731
    return {"count": len(values), "mean_m": sum(values) / len(values), "p50_m": rank(0.5), "p90_m": rank(0.9),
            "max_m": values[-1]}


def seed_entry(seed, artifact_sha256, frozen, logits, errors, lines, target, expected):
    """What one seed of one cell of the matrix states: its threshold on this stage and its decisions there.

    frozen is the threshold that the fit froze on the stage it was fitted on, or None for a cell
    off the diagonal. The threshold of this pairing is computed here on the validation negatives
    of the stage read, after the whole chain. Nothing is graded: these windows are those the
    threshold was frozen on.
    """
    labels = [line["label"] for line in lines]
    threshold = dm.threshold_of(logits, labels, target)
    made = {"seed": seed, "artifact_sha256": artifact_sha256, "threshold": threshold,
            "detection": dm.detection(logits, labels, threshold, expected),
            "position": position_statistics(errors) if errors is not None else None}
    if frozen is not None:
        made["frozen_logit"] = float(frozen)
        made["frozen_minus_recomputed"] = float(frozen) - threshold["logit"]
    return made
