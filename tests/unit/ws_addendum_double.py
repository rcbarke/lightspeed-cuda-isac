"""Stand-ins for the unit gate of implementation index I-20 (selector study_metrics).

The addendum is frozen once and collected once, on the Spark, behind two jobs that no
development host holds. A unit case therefore takes the step through that act on a copy (rule
51 of the testing page): a tree under a temporary directory with the records of protocol W as
the tree holds them, frozen, and beside them what a host would hold at the freeze:

  version 1      the units pusch-100 and framework-100 of its dataset, written by the double of
                 the reduction of I-17 (tests/unit/ws_reduction_double.py), with the capture
                 records and the replay lines of the second receiver that this step reads, and a
                 reduction of record formed from those rows
  the job of I-18  filter_run.json with four entries, their points on validation negatives, the
                 carried thresholds, the validation scores of its captures and a timed pair, with
                 the fields that scripts/trained_filter.py writes, read in its source
  the job of I-19  the quick job of scripts/run_srs_suppressor.py itself, behind the doubles of
                 tests/unit/srs_suppressor_double.py: its records are those of the tool
  the gates      a gate record of each step of stage R1, with the fields of scripts/ws_gate.sh
  the probe      the command probe of scripts/ws_addendum.py itself on the kept job, with the
                 process of isac-sdk answered by notes of the shape that
                 baselines/aerial_isac_sdk/map_probe.py writes, which the SDK-side module holds.
                 The fourth step of the held-out unit, the map behind the network, starts the
                 same process and is answered by the same notes

The collection is then that of scripts/ws_addendum.py itself, through its command run, with a
site that answers the two commands that a unit starts: the sealed stage tool, in whose place
the unit of the trained filter is laid as the double of the reduction writes one, with the
validation scores of the job of I-18; and the stage command of the tool of the addendum, in
whose place the held-out job of the suppressor is laid, which the tool of the addendum itself
formed on the doubles of I-19. Nothing of the freeze, the run, the reduction, the notes or the
indexes is copied or stood in for.

Turned off, each by this module and named here: the lock of rule G5, the state of the GPU, Git
and the clock (the site of tests/unit/ws_campaign_double.py); the inputs of a unit by hash,
since no development host holds a set or a kept job of version 1 (the function of
tests/unit/ws_collection_double.py); and the sets, of which the one of the suppressor is the
probe of it that the quick job of the doubles traced. No case reads a result of this checkout, a GPU or the SDK.
"""

import argparse
import contextlib
import json
from pathlib import Path
import shutil
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import addendum as ad  # noqa: E402
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as tf  # noqa: E402
import run_srs_suppressor as job_tool  # noqa: E402
import srs_suppressor_double as suppressor_double  # noqa: E402
import ws_addendum as tool  # noqa: E402
import ws_campaign_double as base  # noqa: E402
import ws_collection_double as collection_double  # noqa: E402
import ws_reduction_double as reduction_double  # noqa: E402

HOST = "spark-ecf8"
CELL = "ota_100mhz"
ENTRIES = tuple(tf.ENTRIES)
FILTERS = reduction_double.FILTERS
SEEDS = reduction_double.SEEDS
UNIT, SUPPRESSOR_UNIT = ad.UNITS["I-18"], ad.UNITS["I-19"]
BY = "Unit Gate"
# What the double of the reduction writes as the threshold of every file of scores.
THRESHOLD = 1.6
STAGED = "staged"
# What the step leaves in a checkout behind its freeze: its record, its reduction and the indexes of its archives.
PRODUCTS = (tool.RECORD_FILE, f"{tool.ADDENDUM}/reduction", f"{tool.ADDENDUM}/dataset")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="ascii")
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def key_of(name):
    """The key that a replay line carries for a realization, as the reduction forms it."""
    import hashlib

    return hashlib.sha256(name.encode("ascii")).hexdigest()[:16]


class Unit(reduction_double.Collection):
    """The double of the reduction of I-17, writing one unit below another directory of units."""

    def __init__(self, root, units, seed=23):
        super().__init__(root, seed)
        self.spark = Path(units)


def capture_records(job, plans, names, quality):
    """The capture records and the replay lines of the second receiver under some filters, for one capture of each
    decided group, with the channel plan of the capture in the unit that formed its grids."""
    for group in ("validation", "held_out"):
        directory, capture = job / CELL / "records" / f"{group}-00", f"{group}-00"
        realizations = [f"{capture}-r{index}" for index in range(3)]
        if plans is not None:
            sources = []
            for index, name in enumerate(realizations):
                entry = plans / "entries" / name
                write(entry / "manifest.json", {"noise": {"snr_db": (10.0, 20.0, 30.0)[index]}})
                sources.append({"realization_id": name, "h": {"path": str(entry / "h_absent.npy"), "sha256": "0" * 64}})
            write(plans / CELL / "records" / capture / "channel-plan.json", {"sources": sources})
        pairs = []
        for number, name in enumerate(names):
            lines = [{"episode_key": key_of(realization), "decode": {"payload_equal": True},
                      "post_eq": {"sinr_db": [10.0 * (index + 1) + quality + 0.1 * number]}}
                     for index, realization in enumerate(realizations) for _ in range(4)]
            path = directory / "replay" / name / "replay.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")
            for estimate, error in (("o2", 0.2), ("o3", 0.05 + 0.01 * number)):
                pairs.append({"id": f"{name}-{estimate}", "fidelity": {"records": 12, "by": {
                    level: {"elements": 1000, "error": error / (index + 1), "error_db": None}
                    for index, level in enumerate(("all", "snr_db=10", "snr_db=20", "snr_db=30"))}}})
        write(directory / "capture.json", {"schema": "ws-framework-capture/v1", "name": capture, "role": group,
                                           "episodes": [], "opportunities": 12, "pairs": pairs})


def version_1(root):
    """The two units of the dataset of version 1 that the addendum reads, and the reduction of record of their rows."""
    made = reduction_double.Collection(root)
    made.cnn("100")
    made.replay("pusch-100", CELL, "100")
    made.framework()
    units = made.spark
    capture_records(units / "framework-100" / "job", units / "pusch-100" / "job", FILTERS, 0.0)
    blocks = {}
    for key, unit, label in [("deepsig.o3", "pusch-100", None)] + [
            (f"{short}.o3", "framework-100", name) for name, short in (
                ("free_energy_filter", "free_energy"), ("weighted_threshold_filter", "weighted_threshold"),
                ("identity_filter", "identity"))]:
        found = {"held_out": [], "validation": []}
        for seed in SEEDS:
            for group in found:
                record = read(units / unit / "job" / CELL / "decide" / ("cnn" + (f"-{label}" if label else ""))
                              / f"seed-{seed}-o3-o3-{group}.json")
                decided = cp.decisions_of(record["scores"], record["labels"], record["threshold"])
                found[group].append({"seed": seed, "detected": decided["detected"],
                                     "target_present": decided["target_present"], "alerts": decided["false_alarms"],
                                     "target_absent": decided["target_absent"]})
        blocks[key] = found
    write(root / "experiments/infocom_ws/manuscript/metrics.json", {
        "schema": "ws-metrics/v1", "blocks": {"framework": {"cnn": blocks},
                                              "cnn": {"100": {"spread_of_a_fit": {"detected_share": 0.02, "pairs": 6}}}}})
    return made


def staged_unit(root):
    """The unit of the trained filter as its steps leave it, below a directory beside the results: it is laid into
    its place by the site, where the stage tool would have written it. Returns its job directory."""
    units = root / STAGED / "units"
    made = Unit(root, units)
    for label in ENTRIES:
        made.cnn("100", UNIT, label, arms=("o2", "o3"))
        made.linear("100", UNIT, label, arms=("o2", "o3"))
        made.statistics("100", UNIT, label, arms=("o2", "o3"))
    job = units / UNIT / "job"
    capture_records(job, None, ENTRIES, 0.3)
    write(job / CELL / "framework.json", {
        "schema": "ws-framework-unit/v1", "unit": UNIT, "cell": CELL, "filters": list(ENTRIES), "arms": ["o2", "o3"],
        "groups": ["validation", "held_out"], "label": ["functional", "tv_direct", "addendum"],
        "captures": [{"name": f"{group}-00", "role": group, "episodes": [], "opportunities": 12}
                     for group in ("validation", "held_out")]})
    return job


def scores_of(job, entry, seed, group="validation"):
    """The scores of the frozen artifact of the point of an entry on the filtered estimate, as the unit holds them."""
    return read(job / CELL / "decide" / f"cnn-{entry}" / f"seed-{seed}-o2-o3-{group}.json")


def job_of_i18(root, lists, staged, changed=None):
    """The kept job of I-18: filter_run.json and the validation scores of its capture, those of the staged unit."""
    job = root / lists["kept"]["i18"]["directory"]
    scores, rows, points, fits, proof, engines = {}, [], {}, {}, {}, []
    for number, name in enumerate(ENTRIES):
        recipe, fit = tf.ENTRIES[name]
        fits[name] = {"record_sha256": f"{number + 1:x}" * 64, "recipe": recipe, "host": "station", "epochs": 40,
                      "steps": 1000, "model_epoch": 38, "converged": True, "history": [], "gain": 1.0 + 0.1 * number,
                      "model": {file: f"{number + 5:x}" * 64 for file in tf.MODEL_FILES}, "dmrs_route": "plugin",
                      "channels": {"body": recipe, "counts": {"training": 100, "validation": 10}}}
        proof[name] = {"passed": True, "points": {}}
        engines.append({"channel_filter": name, "engine_sha256": f"{number + 9:x}" * 64, "slot": 4})
        for seed in SEEDS:
            held = scores_of(staged, name, seed)
            logits = list(held["scores"])
            if changed and changed.get(name):
                logits = [value + changed[name] for value in logits]
            artifact = {"seed": f"seed-{seed}", "id": held["artifact"]["id"], "sha256": held["artifact"]["sha256"]}
            point = tf.check_point(tf.own_point(name, artifact, held["scores"], held["labels"], "validation", name, 0.01),
                                   name)
            points.setdefault(name, {})[f"seed-{seed}"] = point
            scores.setdefault(f"seed-{seed}", {})[f"aerial_framework-o3-{name}"] = {
                "windows": held["windows"], "labels": held["labels"], "pairs": held["pairs"], "logits": logits}
            rows.append({"schema": tf.ROW_SCHEMA, "label": tf.LABEL, "channel_filter": name, "artifact": artifact,
                         "group": "validation", "windows": len(held["windows"]),
                         "at_version_1": tf.decisions(held["scores"], held["labels"], THRESHOLD),
                         "at_own_point": tf.decisions(held["scores"], held["labels"], point["threshold"]["logit"]),
                         "point": point, "area_under_curve": tf.area_under_curve(held["scores"], held["labels"])})
    write(job / "rows" / "captures" / "validation-00" / "scores.json", {"scores": scores})

    def timed(median):
        return {"rows": [{"mode": mode, "calls": {"service_ns": {"p50": median - 30000 * index, "p99": median + 90000},
                                                  "samples": 20, "calls": 20, "crc_failed": 0}}
                         for index, mode in enumerate(tf.TIMED_MODES)]}

    run = tf.sealed({
        "schema": tf.RUN_SCHEMA, "label": tf.LABEL, "index": tf.INDEX, "plan_sha256": "1a032800c89eca0f" + "0" * 48,
        "host": {"name": HOST}, "commit": "c0ffee", "protocol_seal": tool.seal_of(root),
        "framework": {"commit": "ec862e6dc4a8"}, "fits": fits, "taken": {"host": "station", "files": 8}, "proof": proof,
        "entries_with_a_row": list(ENTRIES), "engines": engines, "rows": rows, "points": points,
        "radio": {}, "estimate_against_stored_channel": {}, "captures": ["validation-00"], "version_1_beside": None,
        "timed_pair": {"schema": tf.PAIR_SCHEMA, "label": tf.LABEL, "status": "executed", "session": "pair-1",
                       "control": "free_energy_filter", "entry": "ai_tukey_filter",
                       "arms": {"free_energy_filter": timed(402000), "ai_tukey_filter": timed(514900)}, "releases": 20},
        "utc": "2026-12-18T00:00:00Z"})
    write(job / "filter_run.json", run)
    return job


class Suppressor:
    """The job of I-19 on its doubles: the quick job of the tool itself, and behind the freeze its held-out half."""

    def __init__(self, root):
        self.root = Path(root)
        self.work = self.root / "i19-doubles"
        self.work.mkdir()
        self.restore = suppressor_double.install(job_tool, self.work)
        try:
            self.study_path, _ = suppressor_double.study_of(self.work)
            self.plan, self.study, self.protocol = job_tool.resolve(self.study_path, probe=True)
            job_tool.preflight(self.study, self.plan, lambda text: None)
            self.job = self.work / "validation-job"
            if job_tool.run(self.plan, self.study, self.protocol, self.job, host_held=True, say=lambda text: None) != 0:
                raise RuntimeError("the quick job of I-19 did not end on its doubles")
        except Exception:
            self.restore()
            raise
        self.saved, self.probed = job_tool.addendum_record, []

    def kept(self, root, lists):
        """Lay the quick job where the lists name the kept job of I-19, with the cells that it planned."""
        target = root / lists["kept"]["i19"]["directory"]
        shutil.copytree(self.job, target)
        shutil.copyfile(self.job / "cells.jsonl", root / tool.CELL_FILES["I-19"])
        return target

    def held_out(self, root, record, kept, out, steps=(1, 2, 3, 4), said=None):
        """The held-out half of the unit, by the stage command of the tool of the addendum, into out. Its fourth step
        reads the map behind the network, by the launches of the probe, which are answered here."""
        job_tool.addendum_record = lambda: record
        with self.answered():
            for step in steps:
                args = argparse.Namespace(unit=SUPPRESSOR_UNIT, step=step, job=out, entries=tool.ENTRIES,
                                          protocol=tool.SEAL_OF_VERSION_1, host_held=True, quick=True,
                                          study=self.study_path, kept=kept, lists=None)
                tool.stage_unit(root, args, (said.append if said is not None else (lambda text: None)), tool=job_tool,
                                record=record)
        return out

    @contextlib.contextmanager
    def answered(self):
        """Answer the process of isac-sdk that a probe of the map starts: for a request, the notes that map_probe.py
        writes of the members of its trace. Every other launch is that of the doubles of I-19."""
        baseline, inner = job_tool.baseline_tool, job_tool.baseline_tool.launch

        def launch(command, log, timeout, env=None, cwd=None):
            words = [str(word) for word in command]
            if not any(word.endswith("map_probe.py") for word in words):
                return inner(command, log, timeout, env, cwd)
            self.probed.append(words)
            request = read(words[words.index("--request") + 1])
            trace = read(Path(request["argv"][request["argv"].index("--capture") + 1]).parent / "trace.json")
            members = [{"imsi": link["imsi"], "label": int(request["name"].endswith("positives"))}
                       for link in trace["links"]]
            write(words[words.index("--output") + 1], {
                "schema": "suppressor-map-probe-run/v1", "name": request["name"], "status": 0, "message": None,
                "argv": request["argv"], "observer_faults": [], "results": None, "links": len(members),
                "software": {"sdk": "1.1.0", "imports_this_project": False},
                "intervals": probe_notes(members, {"intervals": trace["cadence"]["intervals_per_member"]}, False)})
            Path(log).write_text(" ".join(words) + "\nmap_probe: wrote\n", encoding="ascii")
            return 0, "map_probe: wrote"

        baseline.launch = launch
        try:
            yield
        finally:
            baseline.launch = inner

    def probe(self, root, kept, out, said=None):
        """The command probe of the tool of the addendum on the kept job."""
        with self.answered():
            return tool.probe(root, (said.append if said is not None else (lambda text: None)), True, out, job_tool, True,
                              self.study_path, kept)

    def close(self):
        job_tool.addendum_record = self.saved
        self.restore()


def gates(root, study, failed=()):
    for index, step in study["steps"].items():
        run = f"{step['gate']}-{HOST}-20261218T0{index[-1]}0000Z"
        write(root / tool.RUNS / run / "gate.json", {
            "schema": "ws-gate-run/v1", "step": index, "mode": "accept", "run_id": run,
            "began_utc": f"2026-12-18T0{index[-1]}:00:00Z", "verdict": "NOT ACCEPTED" if index in failed else "BUILD ACCEPTED",
            "counts": {"PASS": 40, "FAIL": 1 if index in failed else 0, "NOTE": 2, "SKIP": 0}, "lines": []})


def probe_notes(members, cadence, detected):
    """Notes of the shape that the probe writes, for some members: a map behind the network whose strongest cell the
    detector leaves unevaluated, or with an observation where detected says so."""
    notes = []
    for member in members:
        for order in range(cadence["intervals"]):
            seen = detected and member["label"]
            notes.append({
                "imsi": member["imsi"], "order": order, "link": f"{member['imsi']}->RU", "time_s": 0.125 * order,
                "stage": "ran", "map": [128, 107],
                "before": {"not_numbers": 0, "peak_over_median_db": 60.0}, "after": {"not_numbers": 0,
                                                                                    "peak_over_median_db": 45.0},
                "strongest_cell": {"path_m": 18.3, "attenuation_db": -0.1, "before_over_floor_db": 40.0,
                                   "after_over_floor_db": 39.9},
                "raised_cells": 0, "region": {"cells": 900, "before_peak_over_floor_db": 40.0 if member["label"] else 6.0,
                                              "after_peak_over_floor_db": 39.9 if member["label"] else 6.0},
                "observations": {"whole_map": 1 if seen else 0, "in_window": 1 if seen else 0},
                "detector": {"wrap": [True, False], "pfa": 1e-6, "n_integrated": 4, "map": [128, 107],
                             "guard_bins": [10, 5], "training_bins": [12, 41], "bin_m": 1.22, "map_path_m": [0.0, 129.3],
                             "evaluated_cells_share": 0.12, "evaluated_range_bins": [47, 59],
                             "evaluated_path_m": [57.3, 72.0], "flagged_cells": 1 if seen else 0,
                             "threshold_factor_db": 12.0, "reported_window_m": [0.0, 60.0],
                             "strongest_cell": {"path_m": 18.3, "evaluated": False, "flagged": False,
                                                "over_median_db": 40.0, "over_threshold_db": None}}})
    return notes


class Site(base.Site):
    """The site of the campaign double, answering the two commands that a unit of the addendum starts."""

    def __init__(self, world, host=HOST):
        super().__init__(host)
        self.world, self.commands, self.fail_at = world, [], None

    def run(self, command, log, timeout, root, env=None):
        words = [str(word) for word in command]
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text(" ".join(words) + "\n", encoding="ascii")
        self.commands.append(words)
        unit, step, job = words[words.index("--unit") + 1], int(words[words.index("--step") + 1]), \
            Path(root) / words[words.index("--job") + 1]
        if self.fail_at == (unit, step):
            with open(log, "a", encoding="ascii") as stream:
                stream.write("FAIL  the double was asked to fail this step\n")
            return 1, "the double was asked to fail this step"
        if words[1] == "scripts/ws_stage.py" and unit == UNIT:
            if step == 1:
                shutil.copytree(self.world.staged, job, dirs_exist_ok=True)
            return 0, "done"
        if words[1:3] == ["scripts/ws_addendum.py", "stage"] and unit == SUPPRESSOR_UNIT:
            if step == 1:
                shutil.copytree(self.world.held_out, job, dirs_exist_ok=True)
            return 0, "done"
        return 127, f"the site of the unit gate answers no command {' '.join(words[:3])}"


def as_the_step_starts(root, products=PRODUCTS):
    """Leave out of a copied tree what a step left in the checkout behind its freeze. Returns what was left out.

    The tree of a double is the one that the step starts from, whatever the checkout holds by now, as that of the
    double of I-17 is. A checkout holds the frozen record once its owner has frozen the addendum, and a copy that
    kept it would be frozen before its own freeze.
    """
    found = []
    for name in products:
        path = Path(root) / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        else:
            continue
        found.append(name)
    return found


class World:
    """A tree with everything that a host holds at the freeze of the addendum, and what its units will leave."""

    def __init__(self, root, changed=None, without_probe=False):
        self.root = Path(root)
        reduction_double.tree(self.root)
        as_the_step_starts(self.root)
        self.study = read(self.root / tool.STUDY_FILE)
        self.lists = read(self.root / tool.LISTS_FILE)
        for name in list(self.study["tools"]) + ["scripts/ws_addendum_reduce.py"]:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, self.root / name)
        base.profile(self.root, HOST)
        version_1(self.root)
        self.staged = staged_unit(self.root)
        self.suppressor = Suppressor(self.root)
        try:
            self.kept = self.suppressor.kept(self.root, self.lists)
            job_of_i18(self.root, self.lists, self.staged, changed)
            gates(self.root, self.study)
            self.probe_said = []
            if not without_probe:
                self.probe = self.suppressor.probe(self.root, self.kept, self.root / tool.RUNS / "i20-probe-unit",
                                                   self.probe_said)
            # The launches of the probe before the freeze, apart from those of the map on held-out entries behind it.
            self.probe_launches = len(self.suppressor.probed)
        except Exception:
            self.close()
            raise
        # The set of the suppressor on this host is the probe of it that the quick job of the doubles traced.
        self.data = self.kept / "data"
        self.record, self.held_out, self.site = None, None, Site(self)

    def freeze(self, **named):
        said = []
        self.record = tool.freeze(self.root, named.pop("by", BY), said.append, utc="2026-12-18T12:00:00Z",
                                  commit="c0ffee", **named)
        return self.record, said

    def collect_suppressor(self):
        """Form the held-out half of the unit of the suppressor behind the freeze, beside the results."""
        self.held_out = self.suppressor.held_out(self.root, self.record, self.kept, self.root / STAGED / "held-out-job")
        return self.held_out

    def run(self, only=None, said=None):
        say = said.append if said is not None else (lambda text: None)
        with mock.patch.object(cp, "inputs_of", collection_double.inputs_by_name):
            return tool.run(self.root, say, self.site, only, False)

    def host_dir(self):
        return self.root / cp.RESULTS_ROOT / tool.STAGE / "hosts" / HOST

    def close(self):
        self.suppressor.close()


__all__ = ["World", "Site", "Suppressor", "HOST", "ENTRIES", "FILTERS", "SEEDS", "UNIT", "SUPPRESSOR_UNIT", "BY", "read",
           "write", "gates", "probe_notes", "job_of_i18", "scores_of", "THRESHOLD"]
