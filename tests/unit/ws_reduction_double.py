"""A stand-in for the records of a finished collection of protocol W, for the unit modules of workshop step I-17.

The reduction reads what the collection left on the Spark: 90 GB that no development host
holds. This module writes a small collection with the same shapes into a scratch tree, from
the source of the tools that write the real one at this tree:

  scripts/ws_stage.py                   ws-scores/v1 and ws-decide/v1 of every decide step, the
                                        records ws-baseline-unit/v1, ws-runtime-pair/v1 and
                                        ws-framework-unit/v1, and the pointer of a station session
  scripts/stage_matrix.py               replay.json and split.json of a PUSCH unit
  src/.../episodes/stage_controls.py    stage_fidelity.json
  tests/integration/memory_paths.py     sharing-matrix/v1 of the staged harness
  tests/integration/split_profiles.py   sharing-matrix/v1 and scheduled-sources/v1 of the gNB
  src/.../episodes/mig_bridge.py        the rows of a station part

No host has shown these writers a record of the reduction: the quick check of the step is the
first read of real ones. The scores are drawn from a seeded source, so a double made twice is
the same bytes. The records of the study, the lists and the summary of the campaign are those
of the tree, copied: the double adds the results and nothing of the protocol.

This is test support of the study and no tool of it. Standard library only. ASCII only.
"""

import hashlib
import json
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parents[2]
RECORDS = "experiments/infocom_ws"
COPIED = ("experiments/infocom_ws", "configs/episodes", "configs/cells", "configs/grants", "docs/interfaces",
          "docs/research", "docs/integration", "figures/infocom_ws", "src/ocudu_cuda_isac")
FILES = ("README.md", "ext/lock.json", "docs/dev/NATIVE_BASELINE.md", "scripts/ws_reduce.py", "scripts/ws_records.py",
         "scripts/ws_tables.py")
CELLS = {"20": "demo_20mhz", "100": "ota_100mhz"}
STAGES = {"o0": "o0_reference", "o1": "o1_grid", "o2": "o2_pilot_ls", "o3": "o3_executed"}
SEEDS = (20261213, 20261214, 20261215)
SEEN = ("full", "inner", "full_inner", "full_skip2")
HELD = ("low_high", "narrow", "inner_skip1", "random")
FILTERS = ("free_energy_filter", "weighted_threshold_filter", "identity_filter")
TAGS = {"p1": 8, "p2": 4, "p4": 2, "p8": 1, "p8s1": 1}
STATISTICS = ("template_energy", "template_energy_nearest", "template_delay")
SOURCES = ("pucch_dmrs", "ssb", "pdcch_dmrs", "csi_rs", "prs", "pdsch_dmrs")
EPISODES = {"held_out": 6, "validation": 12}
SEAL = None


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value, indent=1, sort_keys=True) + "\n",
                    encoding="ascii")
    return path


KEPT = ("ledger.json", "figure_plan.json", "published.json")     # of the manuscript directory: what a commit holds
                                                                 # before the reduction


def tree(target, root=ROOT):
    """A scratch tree with the records of the study and the files that the reduction reads of the tree.

    The tree is the one that the step starts from, whatever the checkout holds by now (line 9
    of the split): the products of a reduction are left out, the index of the dataset is not
    copied, the claim map is the draft with its six declared entries, and the two slots of the
    protocol that the step fills are open. None of them is under the seal.
    """
    target = Path(target)
    for name in COPIED:
        shutil.copytree(root / name, target / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "dataset_index.jsonl"))
    freeze = json.loads((root / RECORDS / "campaign/freeze.json").read_text(encoding="ascii"))
    for name in FILES + tuple(sorted(freeze["runner"]["files"])):
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target / name)
    for path in (target / RECORDS / "manuscript").iterdir():
        if path.name not in KEPT:
            path.unlink()
    claims = json.loads((target / RECORDS / "claims.json").read_text(encoding="ascii"))
    claims["status"] = "draft"
    claims["entries"] = [dict(entry, state="declared", inputs_sha256=None) for entry in claims["entries"]
                         if entry["id"].startswith("table.e.")]
    (target / RECORDS / "claims.json").write_text(json.dumps(claims, indent=1) + "\n", encoding="ascii")
    protocol = json.loads((target / RECORDS / "protocol.json").read_text(encoding="ascii"))
    protocol["reduction"].update(path=None, sha256=None)
    protocol["records"]["claims"]["sha256"] = None
    (target / RECORDS / "protocol.json").write_text(json.dumps(protocol, indent=1) + "\n", encoding="ascii")
    return target


def episodes_of(group, short, kind="pusch"):
    return [f"ws-{kind}-{short}-{group}-{index:03d}" for index in range(EPISODES[group])]


def condition_of(index):
    return {"snr_db": (10.0, 20.0, 30.0)[index % 3], "clutter": ("c0_empty", "c1_cabinet", "c2_cabinet_panel")[(index // 3) % 3]}


class Collection:
    """The results of one stand-in collection below a tree, written unit by unit."""

    def __init__(self, root, seed=17):
        self.root = Path(root)
        self.stage = self.root / "results/infocom_ws/w1"
        self.spark = self.stage / "hosts/spark-ecf8/units"
        self.station = self.stage / "hosts/ai-ran-foundry/units"
        self.source = random.Random(seed)
        self.index = []
        protocol = json.loads((self.root / RECORDS / "protocol.json").read_text(encoding="ascii"))
        self.seal = protocol["seal"]["sha256"]

    # ---------------------------------------------------------------- the rows of sensing quality
    def scores(self, unit, cell, adapter, name, artifact, arm, role, pairs, per_pair, quality, threshold=1.6, label=None,
               extra=None, lines=None, low=0.0):
        job = self.spark / unit / "job"
        windows, labels, pair_of, scores = [], [], [], []
        for number, pair in enumerate(pairs):
            for target in (1, 0):
                for index in range(per_pair):
                    windows.append(f"{pair}/{'present' if target else 'absent'}/{index}")
                    labels.append(target)
                    pair_of.append(pair)
                    lift = quality * (0.55 + 0.15 * (number % 3)) if target else low
                    scores.append(round(self.source.gauss(lift, 1.0), 6))
        above = [value > threshold for value in scores]
        decisions = {"windows": len(scores), "ties": 0, "strict": sum(above), "inclusive": sum(above), "depends": 0,
                     "without_a_score": 0, "target_present": sum(labels), "target_absent": len(labels) - sum(labels),
                     "detected": sum(1 for flag, target in zip(above, labels) if flag and target),
                     "false_alarms": sum(1 for flag, target in zip(above, labels) if flag and not target),
                     "reported_by": "count"}
        record = {"schema": "ws-scores/v1", "index": "I-15", "unit": unit, "cell": cell, "adapter": adapter,
                  "artifact": artifact, "arm": arm, "group": role, "entries": "held_out", "graded": role == "held_out",
                  "protocol_seal": self.seal, "threshold": threshold, "threshold_from": "the double",
                  "tie": "a score equal to its threshold is no alert", "windows": windows, "labels": labels,
                  "pairs": pair_of, "scores": scores, "decisions": decisions}
        record.update(extra or {})
        directory = job / cell / "decide" / (adapter + (f"-{label}" if label else ""))
        path = write(directory / f"{name}-{arm}-{role}.json", record)
        line = {"id": artifact["id"], "sha256": artifact["sha256"], "arm": arm, "role": role, "threshold": threshold,
                "file": str(path.relative_to(job)), "sha256_of_file": sha256_of(path)}
        line.update({key: decisions[key] for key in decisions})
        (lines if lines is not None else []).append(line)
        self.index.append((unit, path, "scores"))
        return record

    def close(self, unit, cell, adapter, lines, label=None, tags=None):
        directory = self.spark / unit / "job" / cell / "decide" / (adapter + (f"-{label}" if label else ""))
        write(directory / "summary.json", {
            "schema": "ws-decide/v1", "index": "I-15", "unit": unit, "cell": cell, "adapter": adapter,
            "entries": "held_out", "groups": ["validation", "held_out"], "protocol_seal": self.seal, "quick": False,
            "artifacts": lines, "parity": {"tolerance": 0.001, "compared": 0, "beyond": 0, "largest_difference": None,
                                           "rows": []},
            "label": label, "tags": tags or {}, "graded": False})

    def cnn(self, short, unit=None, label=None, arms=("o0", "o1", "o2", "o3")):
        cell, unit = CELLS[short], unit or f"pusch-{short}"
        tags = {"receiver": "aerial_framework", "channel_filter": label} if label else None
        lines = []
        for trained, stage in STAGES.items():
            for seed in SEEDS:
                artifact = {"id": f"ws-{short}-cnn-{trained}-s{seed}", "sha256": "a" * 64, "chain": "cusense_like",
                            "trained_on": stage, "support": "pilot_support", "seed": seed}
                for arm in arms:
                    for role in EPISODES:
                        quality = 4.0 if arm == trained else 2.2 if arm != "o0" else 3.0
                        self.scores(unit, cell, "cnn", f"seed-{seed}-{trained}", artifact, arm, role,
                                    episodes_of(role, short), 8, quality, label=label, lines=lines,
                                    extra=dict(tags or {}, errors_m=[round(self.source.uniform(0.2, 3.0), 3)
                                                                     for _ in range(EPISODES[role] * 16)]))
        if not label:
            for seed in SEEDS:
                artifact = {"id": f"ws-{short}-cnn-o3-deployed-s{seed}", "sha256": "b" * 64, "chain": "cusense_like",
                            "trained_on": STAGES["o3"], "support": "every_subcarrier", "seed": seed}
                for role in EPISODES:
                    # The errors of the position, and no draw of the source: the rows behind this one keep theirs.
                    self.scores(unit, cell, "cnn", f"seed-{seed}-deployed", artifact, "o3-deployed", role,
                                episodes_of(role, short), 8, 4.0, lines=lines,
                                extra={"errors_m": [round(0.3 + 0.07 * ((number * 7 + seed) % 40), 3)
                                                    for number in range(EPISODES[role] * 16)]})
        self.close(unit, cell, "cnn", lines, label, tags)

    def linear(self, short, unit=None, label=None, arms=("o1", "o2", "o3")):
        cell, unit = CELLS[short], unit or f"controls-{short}"
        tags = {"receiver": "aerial_framework", "channel_filter": label} if label else None
        lines = []
        for tag, per_pair in TAGS.items():
            for arm in arms:
                stages = ("o1", "o2", "o3") if tag == "p8" and not label else (arm,)
                for trained in stages:
                    artifact = {"id": f"ws-{short}-dd-{tag}-{trained}", "sha256": "c" * 64, "chain": "delay_doppler",
                                "trained_on": STAGES[trained], "window": tag, "row": f"{short}-dd-{tag}-{trained}-on-{arm}"}
                    for role in EPISODES:
                        self.scores(unit, cell, "linear", f"{tag}-{trained}", artifact, arm, role,
                                    episodes_of(role, short), per_pair, 1.5 + 0.9 * list(TAGS).index(tag), label=label,
                                    lines=lines, extra=dict(tags or {}, threshold_common=1.2))
        self.close(unit, cell, "linear", lines, label, tags)

    def statistics(self, short, unit=None, label=None, arms=("o2", "o3", "o3-deployed")):
        cell, unit = CELLS[short], unit or f"controls-{short}"
        tags = {"receiver": "aerial_framework", "channel_filter": label} if label else None
        lines = []
        for arm in arms:
            for number, statistic in enumerate(STATISTICS):
                artifact = {"id": f"ws-{short}-templates-{arm}", "sha256": "d" * 64, "chain": "template_control",
                            "statistic": statistic, "trained_on": STAGES[arm[:2]], "row": f"{short}-f14-{statistic}-{arm}"}
                for role in EPISODES:
                    self.scores(unit, cell, "statistics", statistic, artifact, arm, role, episodes_of(role, short), 8,
                                0.4 + 2.0 * number, label=label, lines=lines, extra=dict(tags or {}, threshold_common=1.2))
        self.close(unit, cell, "statistics", lines, label, tags)

    def sources(self, short):
        cell, unit, lines = CELLS[short], f"sources-{short}", []
        for number, source in enumerate(SOURCES):
            artifact = {"id": f"ws-{short}-dd-{source}", "sha256": "e" * 64, "chain": "delay_doppler", "source": source,
                        "trained_on": STAGES["o2"]}
            for role in EPISODES:
                self.scores(unit, cell, "linear_sources", source, artifact, "o2", role, episodes_of(role, short, "sources"),
                            2, 1.0 + 0.4 * number, lines=lines)
        self.close(unit, cell, "linear_sources", lines)

    def srs(self, short):
        """The baseline unit: this project's heads on SRS, and the record of the released chain with its decisions."""
        cell, unit, lines = CELLS[short], f"baseline-{short}", []
        for tag, occasions, per_pair in (("i32", 32, 1), ("w8", 8, 4), ("i4", 4, 8), ("i8", 8, 4), ("i16", 16, 2)):
            targets = ("entry",) if tag in ("i32", "w8") else ("entry", "common")
            artifact = {"id": f"ws-{short}-srs-{tag}", "sha256": "f" * 64, "chain": "project", "source": "srs",
                        "window": tag, "trained_on": STAGES["o2"]}
            for role in EPISODES:
                for target in targets:
                    self.scores(unit, cell, "linear_srs", f"{tag}-{target}", artifact, "o2", role,
                                episodes_of(role, short, "srs"), per_pair, 3.0, lines=lines,
                                threshold=1.6 if target == "entry" else 1.2,
                                extra={"window": tag, "target": target, "occasions": occasions})
        self.close(unit, cell, "linear_srs", lines)
        for role in EPISODES:
            out = self.spark / unit / "job" / role / cell
            pairs = episodes_of(role, short, "srs")

            def counts(detected, alerts, of):
                return {"target_present": {"of": of, "eligible": of, "skipped": 0, "detected": detected,
                                           "missed": of - detected},
                        "target_absent": {"of": of, "eligible": of, "skipped": 0, "alerts": alerts, "quiet": of - alerts}}

            def by_condition(detected, of):
                return {"all": [detected, of, 1, of], "snr_db": {"10.0": [detected // 3, of // 3, 1, of // 3],
                                                                 "20.0": [detected // 3, of // 3, 0, of // 3]},
                        "clutter": {}}
            intervals = {}
            for tag, occasions in (("i4", 4), ("i8", 8)):
                intervals[tag] = {"state": "blocked", "occasions": occasions, "targets": {},
                                  "baseline_record_sha256": "0" * 64,
                                  "reason": f"wrapped axis 0 has length {2 * occasions}, but the training window needs at "
                                            f"least {15 + occasions // 2} samples"}
            targets = {}
            for target in ("entry", "common"):
                decisions = []
                for number, pair in enumerate(pairs):
                    for first in (0, 16):
                        for label in (1, 0):
                            alert = (label == 1 and (number + first) % 5 != 0) or (label == 0 and number == 1 and first == 0)
                            decisions.append({"episode_id": pair, "first_occasion": first, "label": label,
                                              "eligible": True, "alert": bool(alert)})
                path = out / "decisions" / f"i16-{target}.jsonl"
                write(path, "".join(json.dumps(line, sort_keys=True) + "\n" for line in decisions))
                self.index.append((unit, path, "decisions of the SDK"))
                detected = sum(1 for line in decisions if line["label"] and line["alert"])
                targets[target] = {"pfa": 0.01, "flags": [], "detection": counts(detected, 1, 2 * len(pairs)),
                                   "by_condition": by_condition(detected, 2 * len(pairs)),
                                   "decisions": {"file": f"decisions/i16-{target}.jsonl", "sha256": sha256_of(path),
                                                 "lines": len(decisions)}, "kept_counts": None}
            intervals["i16"] = {"state": "decided", "occasions": 16, "targets": targets, "baseline_record_sha256": "0" * 64}
            record = {
                "schema": "ws-baseline-unit/v1", "index": "I-15", "unit": unit, "cell": cell, "group": role,
                "entries": "held_out", "protocol_seal": self.seal, "quick": False,
                "time_of_arrival": {"backend": "cuda", "from_the_other_backend": {"occasions": 0, "of": 64 * len(pairs)}},
                "arms": {"as_shipped": {"state": "blocked", "reason": "the walkthrough of the SDK asks for 128 records and "
                                                                      "an entry holds 32", "detection": None,
                                        "interval": None},
                         "at_point": {"state": "decided", "pfa": 0.02, "flags": [], "commands": [],
                                      "detection": counts(len(pairs) - (1 if short == "20" else 0), 0, len(pairs)),
                                      "by_condition": by_condition(len(pairs), len(pairs)),
                                      "baseline_record_sha256": "0" * 64, "kept_counts": None}},
                "points": {"shipped_file": {"detection": counts(len(pairs), 1, len(pairs))}},
                "controls": {"ta_none": {"state": "decided", "detection": counts(len(pairs) - 1, 0, len(pairs))},
                             "ta_window_median": {"state": "decided", "detection": counts(len(pairs), 0, len(pairs))}},
                "intervals": intervals, "chain": {}, "counts_that_differ_from_the_kept_job": [], "searched": False,
                "graded": role == "held_out"}
            self.index.append((unit, write(out / "baseline.json", record), "record of the baseline unit"))

    def context(self, short):
        cell, unit, lines = CELLS[short], f"context-{short}", []
        models = [(f"{entry}-seed-{seed}", {"id": f"ws-{short}-gru-{entry}-s{seed}", "sha256": "1" * 64, "chain": "project",
                                            "model": "gru", "conditioning": entry, "role": "arm", "seed": seed,
                                            "trained_on": STAGES["o3"]}, 3.4 if entry == "none" else 3.2)
                  for entry in ("none", "mask_time_state") for seed in SEEDS]
        models.append((f"mask_time_state-seed-{SEEDS[0]}-again",
                       {"id": f"ws-{short}-gru-mask_time_state-s{SEEDS[0]}-again", "sha256": "2" * 64, "chain": "project",
                        "model": "gru", "conditioning": "mask_time_state", "role": "spread", "seed": SEEDS[0],
                        "trained_on": STAGES["o3"]}, 3.5))
        models += [(f"reference-seed-{seed}", {"id": f"ws-{short}-cnn-o3-deployed-s{seed}", "sha256": "b" * 64,
                                               "chain": "cusense_like", "model": "cusense_cnn", "conditioning": None,
                                               "role": "reference", "seed": seed, "trained_on": STAGES["o3"]}, 4.0)
                   for seed in SEEDS]
        for role in EPISODES:
            for pattern in SEEN + (HELD if role == "held_out" else ()):
                for name, artifact, quality in models:
                    reference = artifact["role"] == "reference"
                    low = 0.0
                    if reference and "inner" in pattern or reference and pattern in ("narrow", "low_high", "random"):
                        low = 4.0 if pattern in ("inner", "narrow", "inner_skip1") else 0.9
                    self.scores(unit, cell, "context", name, artifact, pattern, role, episodes_of(role, short), 8,
                                quality, lines=lines, low=low,
                                extra={"pattern": pattern, "pattern_held_out": pattern in HELD,
                                       "eligible_windows": 16 * EPISODES[role]})
        self.close(unit, cell, "context", lines)
        self.replay(unit, cell, short, decodes=1200)

    # ---------------------------------------------------------------- what a stage of a unit left
    def replay(self, unit, cell, short, decodes=600):
        job = self.spark / unit / "job" / cell
        rows = []
        for group in ("training", "validation", "held_out"):
            names = episodes_of(group, short) if group in EPISODES else [f"ws-pusch-{short}-training-{i:03d}" for i in range(4)]
            rows += [{"episode_id": name, "group": group, "periods": 8, "condition": condition_of(index)}
                     for index, name in enumerate(names)]
        write(job / "split.json", {"set_id": f"ws_pusch_{short}", "assignment_sha256": "3" * 64, "episodes": rows,
                                   "labels": {"present": 1, "absent": 0}, "counts": {}})
        captures = [{"name": f"{group}-00", "role": group, "episodes": [], "opportunities": decodes // 6,
                     "decodes": {"decoded": decodes // 3, "planned": decodes // 3}} for group in ("training", "validation",
                                                                                                 "held_out")]
        write(job / "replay.json", {
            "schema": "domain-replay/v1", "cell": cell, "captures": captures,
            "decodes": {"decoded": decodes, "planned": decodes},
            "control": {"what": "the least squares of the grid at ingress against the record of the observer",
                        "found": {"opportunities": decodes // 2, "elements": 2448 * (decodes // 2), "valid_in_both": 0,
                                  "validity_differs": 0, "bit_identical": 2448 * (decodes // 2), "beyond_tolerance": 0}},
            "exports": {"grid_over_comb": 7.0},
            "service_us": {"cpu": {"count": decodes // 2, "mean_us": 570.0 if short == "20" else 1160.0},
                           "cuda": {"count": decodes // 2, "mean_us": 237.0}}})

    def fidelity(self, short):
        def facts(error2, error3):
            return {"opportunities": 300, "elements": 734400,
                    "o2_pilot_ls": {"error_db": error2, "factor": {"db": 0.010, "phase_deg": 0.0012}},
                    "o3_executed": {"error_db": error3, "factor": {"db": 0.012, "phase_deg": -0.0031}}}
        shift = 0.0 if short == "20" else 0.2
        self.index.append((f"controls-{short}", write(
            self.spark / f"controls-{short}" / "job" / CELLS[short] / "stage_fidelity.json",
            {"by": {"all": facts(-22.9, -30.3 - shift), "snr_db=30.0": facts(-32.8, -40.2), "snr_db=10.0": facts(-12.9, -20.4)},
             "motion": {"target_present": {"members": 36, "inside_one_period": {"count": 36, "median_db": -59.7 + shift},
                                           "across_the_periods_of_an_entry": {"count": 36, "median_db": -33.1 + shift}},
                        "target_absent": {"members": 36}}, "group": ["training", "validation"]}), "fidelity"))

    def framework(self):
        cell, unit = "ota_100mhz", "framework-100"
        for label in FILTERS:
            self.cnn("100", unit, label, arms=("o2", "o3"))
            self.linear("100", unit, label, arms=("o2", "o3"))
            self.statistics("100", unit, label, arms=("o2", "o3"))
        self.index.append((unit, write(self.spark / unit / "job" / cell / "framework.json", {
            "schema": "ws-framework-unit/v1", "unit": unit, "cell": cell, "filters": list(FILTERS), "arms": ["o2", "o3"],
            "label": ["functional", "tv_direct"],
            "captures": [{"name": "held_out-00", "role": "held_out", "opportunities": 1152,
                          "comparison": {"normalization": 0.99881, "elements": 628992}},
                         {"name": "validation-00", "role": "validation", "opportunities": 2304}]}),
                           "comparison of the receivers"))

    # ---------------------------------------------------------------- the timed units
    @staticmethod
    def distribution(median, tail, samples=384):
        return {"samples": samples, "median_us": median, "p99_us": tail, "mean_us": median + 2.0, "shortest_us": median - 20.0,
                "longest_us": tail * 1.2}

    def sharing_row(self, identifier, entry, phase, load, overlap, base, cell=None, staged=True, wobble=0.0):
        times = {"cusense_boundary": self.distribution(141.0 + wobble, 160.0 + 300.0 * overlap + wobble, 112),
                 "submission": self.distribution(121.0 + 240.0 * overlap + wobble, 140.0 + 700.0 * overlap + wobble,
                                                 112 * load),
                 # On the device a submission ends with its engine, some tens of microseconds before its decision.
                 "on_device": self.distribution(86.0 + 240.0 * overlap + wobble, 105.0 + 700.0 * overlap + wobble,
                                                112 * load),
                 "window_busy": self.distribution(150.0, 400.0, 112)}
        radio = {arm: {"offered": 384, "released": 384 - (3 if arm == "concurrent" and entry == "time_slicing"
                                                          and load == 4 else 0),
                       "skipped": 3 if arm == "concurrent" and entry == "time_slicing" and load == 4 else 0,
                       "decoded": 384 - (3 if arm == "concurrent" and entry == "time_slicing" and load == 4 else 0),
                       "service": self.distribution(base + wobble, base * (1.1 + (1.6 * overlap if arm == "concurrent"
                                                                                  and entry == "time_slicing" else
                                                                                  0.02 if arm == "concurrent" else 0.0))
                                                    + wobble)}
                 for arm in ("tap_off", "capture_only", "concurrent")}
        row = {"id": identifier, "entry": entry, "window_phase": phase, "sensor_load": load, "status": "executed",
               "reason": None, "overlap": {"submissions": 112 * load, "overlapping": int(112 * load * overlap),
                                           "fraction": int(112 * load * overlap) / (112 * load), "decodes": 384,
                                           "contention_cell": overlap > 0},
               "contention_cell": overlap > 0, "radio": radio,
               "sensor": {"beside_receiver": {"counts": {"windows": 112}, "times": times},
                          "alone": {"counts": {}, "times": times}} if staged else dict(times=times, counts={"windows": 112})}
        if cell:
            row["cell"] = cell
        return row

    def spark_timed(self):
        staged = [("mps_default", "third", 1, 0.0), ("mps_default", "first", 1, 0.0), ("mps_default", "third", 4, 0.0),
                  ("mps_default", "first", 4, 0.45), ("mps_priority", "third", 1, 0.0), ("mps_priority", "first", 4, 0.41),
                  ("mps_thread_pct", "third", 1, 0.0), ("mps_thread_pct", "first", 4, 0.44),
                  ("time_slicing", "third", 1, 0.0), ("time_slicing", "first", 4, 0.87)]
        gnb = [("mps_default", "third", 1, 0.0), ("mps_default", "first", 1, 0.3), ("mps_default", "first", 4, 0.6),
               ("mps_priority", "first", 4, 0.6), ("mps_thread_pct", "first", 4, 0.62), ("time_slicing", "first", 4, 0.8)]
        for number in (1, 2, 3):
            wobble = 2.0 * (number - 2)
            out = self.spark / "spark-staged-20" / "attempts" / f"r{number}-a1" / "out" / f"run-{number}" / "memory_paths"
            cells = [self.sharing_row(f"f7-20-{entry}:{phase}-x{load}", entry, phase, load, overlap, 179.0, wobble=wobble)
                     for entry, phase, load, overlap in staged]
            cells.append({"id": "f7-20-mps_static_sm:third-x1", "entry": "mps_static_sm", "window_phase": "third",
                          "sensor_load": 1, "status": "blocked", "reason": "Unrecognized option"})
            write(out / "sharing_matrix.json", {"schema": "sharing-matrix/v1", "cell": "demo_20mhz", "graded": False,
                                                "cells": cells})
            write(out / "arms" / "mps_default" / "first-x4" / "concurrent" / "radio" / "radio.jsonl",
                  "".join(json.dumps({"backend": "cuda", "timing": {"service_us": 170.0 + index, "first_use": False}}) + "\n"
                          for index in range(120)))
            write(out / "arms" / "mps_default" / "first-x4" / "concurrent" / "sensor" / "submissions.jsonl",
                  "".join(json.dumps({"repeat": 0, "status": "ok", "marks": {"t_ready_ns": 1000 * index,
                                                                           "t_decision_ns": 1000 * index + 140000 + 500 * index}})
                          + "\n" for index in range(110)))
            out = self.spark / "spark-gnb" / "attempts" / f"r{number}-a1" / "out" / f"run-{number}" / "split_profiles"
            cells = []
            for short, cell in CELLS.items():
                base = 257.0 if short == "20" else 351.0
                cells += [self.sharing_row(f"f7-{short}-monolithic-{entry}", entry, phase, load, overlap, base, cell, False,
                                           wobble) for entry, phase, load, overlap in gnb]
            write(out / "sharing_matrix.json", {"schema": "sharing-matrix/v1", "graded": False, "cells": cells})
            write(out / "scheduled_sources.json", {"schema": "scheduled-sources/v1", "cells": [
                {"cell": cell, "status": "counted", "rows": [
                    {"source": "pusch_dmrs", "state": "placed", "occasions_per_second": 600.2},
                    {"source": "csi_rs", "state": "placed", "occasions_per_second": 250.0},
                    {"source": "srs", "state": "not_placed", "occasions_per_second": None},
                    {"source": "prs", "state": "not_placed", "occasions_per_second": None}]} for cell in CELLS.values()]})
            write(out / "gnb100" / "radio.jsonl", "".join(json.dumps({"t_deliver_ns": 0, "t_complete_ns": 350000 + 900 * index})
                                                          + "\n" for index in range(130)))

    def station_timed(self):
        layout = {"mig_off": [("mps_default", "third", 1, 0.0), ("mps_default", "first", 1, 0.3),
                              ("mps_default", "first", 4, 0.66), ("time_slicing", "third", 1, 0.0),
                              ("time_slicing", "first", 4, 0.87)],
                  "mig_on": [("mig", "third", 1, 0.0), ("mig", "first", 1, 0.24), ("mig", "first", 4, 0.68)]}
        for state, settings in layout.items():
            for number in (1, 2, 3):
                out = self.station / f"station-{state}" / "attempts" / f"r{number}-a1" / "out"
                name = f"i13-session-{state}-ai-ran-foundry"
                write(out / "session.json", {"schema": "ws-station-session/v1", "session": name, "state": state,
                                             "kind": "session", "directory": f"results/runs/{name}"})
                directory, parts = out / "results" / "runs" / name, {}
                for part, receiver, cell, base in (("staged_harness-demo_20mhz", "staged_harness", "demo_20mhz", 200.0),
                                                   ("du_gnb-demo_20mhz", "du_gnb", "demo_20mhz", 282.0),
                                                   ("du_gnb-ota_100mhz", "du_gnb", "ota_100mhz", 376.0)):
                    rows = []
                    for entry, phase, load, overlap in settings:
                        source = self.sharing_row(f"f11-{cell}-{receiver}-{entry}:{phase}-x{load}", "time_slicing"
                                                  if entry == "time_slicing" else entry, phase, load, overlap, base,
                                                  wobble=2.0 * (number - 2))
                        times = source["sensor"]["beside_receiver"]["times"]
                        if entry == "mig":
                            times = dict(times, submission=self.distribution(160.0, 171.0 + number, 249 * load),
                                         on_device=self.distribution(125.0, 136.0 + number, 249 * load))
                        service = {arm: item["service"] for arm, item in source["radio"].items()}
                        rows.append({"id": source["id"], "receiver": receiver, "cell": cell, "gpu_sharing": entry,
                                     "window_phase": phase, "sensor_load": load, "status": "executed", "reason": None,
                                     "service": service, "sensor": {"beside_receiver": times, "alone": None},
                                     "overlap": source["overlap"], "contention_cell": overlap > 0,
                                     "control": {"arm": "tap_off", "service": service["tap_off"]},
                                     "slowdown": {"p99": {"ratio": service["concurrent"]["p99_us"] / service["tap_off"]["p99_us"]}}})
                    write(directory / "parts" / f"{part}.1" / "part.json", {"schema": "station-part/v1", "state": state,
                                                                            "rows": rows})
                    parts[part] = {"attempts": [{"number": 1, "status": "executed"}]}
                write(directory / "session.json", {"schema": "station-session/v1", "state": state, "parts": parts})

    def runtime(self):
        for number in (1, 2, 3):
            for short, cell in CELLS.items():
                out = self.spark / "spark-runtime" / "attempts" / f"r{number}-a1" / "out" / cell
                captures = []
                for role, count in (("validation", 2), ("held_out", 1)):
                    for index in range(count):
                        name = f"{role}-{index:02d}"

                        def latency(median):
                            return {"windows": 48, "cusense_boundary": {"p50_us": median + number, "p99_us": median * 1.25},
                                    "post_window": {"p50_us": median + 4.0}, "acquisition": {"p50_us": 1354.0},
                                    "end_to_end": {"p50_us": 1354.0 + median, "p99_us": 1354.0 + median * 1.3}}
                        base = 130.0 if short == "20" else 235.0
                        captures.append({"capture": name, "role": role, "offered": 144, "native": latency(base),
                                         "reference": latency(base * 4.8), "comparison": None})
                        for runtime in ("native", "reference"):
                            lines = [{"status": "scored", "window": {"id": f"{name}/{window}"},
                                      "decision": {"present": window % 2 == 0 or (runtime == "native" and short == "100"
                                                                                  and window == 7 and index == 0
                                                                                  and role == "held_out")},
                                      "score": {"logit": 1.0 if window % 2 == 0 else -1.0}} for window in range(48)]
                            write(out / name / runtime / "decisions.jsonl",
                                  "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))
                write(out / "runtime.json", {"schema": "ws-runtime-pair/v1", "unit": "spark-runtime", "cell": cell,
                                             "captures": captures, "problems": [], "graded": False})

    # ---------------------------------------------------------------- the sets, the kept jobs and the index
    def sets(self):
        for short in CELLS:
            for kind in ("srs", "sources"):
                rows = [{"episode_id": name, "group": group, "condition": condition_of(index)}
                        for group in EPISODES for index, name in enumerate(episodes_of(group, short, kind))]
                write(self.root / "data/episodes" / f"ws_{kind}_{short}" / "manifest.json", {"set_id": f"ws_{kind}_{short}",
                                                                                            "episodes": rows})

    def kept(self):
        lists = json.loads((self.root / RECORDS / "campaign/lists.json").read_text(encoding="ascii"))
        for job in lists["kept"].values():
            write(self.root / job["directory"] / job["record"], {"schema": "kept-job/v1", "index": job["index"]})

    def write_index(self):
        lines = []
        for unit, path, kind in self.index:
            lines.append({"schema": "ws-dataset/v1", "unit": unit, "file": path.relative_to(self.root).as_posix(),
                          "set": None, "group": None, "cell": None, "source": None, "stage": None, "receiver": None,
                          "pattern": None, "kind": kind, "commit": "0" * 40, "bytes": path.stat().st_size,
                          "sha256": sha256_of(path)})
        index = write(self.root / RECORDS / "dataset_index.jsonl",
                      "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))
        # The summary of the campaign names the index by hash: the copy of this tree names the index of this tree.
        path = self.root / RECORDS / "campaign_summary.json"
        summary = json.loads(path.read_text(encoding="ascii"))
        summary["content"]["dataset"].update(sha256=sha256_of(index), lines=len(lines),
                                             bytes=sum(line["bytes"] for line in lines))
        write(path, summary)
        return len(lines)

    def runs_of_record(self):
        """The runs of record that the tables of the accepted environment read, as files with a summary that ends
        ACCEPTED: the claim map binds its six entries of those tables to them."""
        tables = json.loads((self.root / RECORDS / "tables.json").read_text(encoding="ascii"))
        for spec in tables["tables"]:
            for key in spec["reads"]:
                entry = tables["runs"][key]
                write(self.root / "results/runs" / entry["run"] / "summary.txt",
                      f"Sprint {entry['ticket'].lstrip('S')}: ACCEPTED\n")
            for name, relative in sorted(spec["files"].items()):
                key = name[:3] if name[:3] in spec["reads"] else spec["reads"][0]
                path = self.root / "results/runs" / tables["runs"][key]["run"] / relative
                if "." in Path(relative).name:
                    write(path, {"schema": "stand-in/v1", "table": spec["id"], "file": relative})
                else:
                    path.mkdir(parents=True, exist_ok=True)
        # The gate runs of two build steps that left no kept job, as the Spark holds them. The run of I-12 is of the
        # station and is on no Spark: the reduction says so.
        for run in ("i03-spark-ecf8-20261210T125139Z", "i10-spark-ecf8-20261212T024328Z"):
            write(self.root / "results/runs" / run / "summary.txt", f"Workshop step: ACCEPTED on this host ({run})\n")


def collection(root, seed=17):
    """A whole stand-in collection below a tree that tree() made. Returns the Collection."""
    made = Collection(root, seed)
    for short in CELLS:
        made.cnn(short)
        made.replay(f"pusch-{short}", CELLS[short], short)
        made.linear(short)
        made.statistics(short)
        made.fidelity(short)
        made.sources(short)
        made.srs(short)
        made.context(short)
    made.framework()
    made.spark_timed()
    made.station_timed()
    made.runtime()
    made.sets()
    made.kept()
    made.runs_of_record()
    made.write_index()
    return made


class Git:
    """The answers of Git that the tool asks for, for a tree that holds none: a committed ledger and a clean tree."""

    def __init__(self, commit="c" * 40, changed=""):
        self.commit, self.changed, self.asked = commit, changed, []

    def __call__(self, root, *words):
        self.asked.append(words)
        if words[0] == "status":
            return 0, self.changed
        if words[0] in ("log", "rev-parse"):
            return 0, self.commit
        return 0, ""
