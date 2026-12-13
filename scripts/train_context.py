#!/usr/bin/env python3
"""Fit, calibrate and freeze one causal encoder of the receiver's context (implementation index I-14, selector causal_encoders).

    python scripts/train_context.py --training full.jsonl --training inner.jsonl \\
        --validation full.jsonl --validation inner.jsonl \\
        --spec spec.json --config training.json --output-dir build/context-001

The procedure is that of scripts/train_cusense.py, the tool that implementation index I-06
fitted its chains with, on another model entry: gru, one presence logit per history. A sample
set is the rows of some histories (context-sample/v1: the split, the scene, the matched pair,
the label and the allocation pattern that an evaluator joined to each) with their tensors beside
them. One set or more is named for each split, one per allocation pattern. The script reads the
sample sets, the window specification and the training configuration. It never reads a record,
a decision or an episode, and it takes no third split: a held-out history has no way in. A row
that was formed under a held-out allocation pattern is refused with the name of the pattern. In
this order it

  1. reads every set, verifies the tensors of every history against the hash its row names, and
     refuses a split that was not made before its histories: a row in the wrong file, a scene, a
     pair, an episode key or a history in both, two specifications, a held-out pattern;
  2. writes training_manifest.json and validation_manifest.json, with the hash of every file;
  3. fits the background template on the records of the target-absent training histories, the
     mean and the deviation of the z-score on every training record, and the model on the
     training frames with the conditioning input of its arm: the registered input under
     mask_time_state, zeros under none;
  4. scores every validation history with the arithmetic of the frozen model, one history at a
     time on the CPU, and sets the presence threshold on the target-absent validation histories;
  5. writes the artifact of four files, reads it back and requires the same scores from the
     tensors of the histories;
  6. writes fit.json and freeze.json, which names the hashes of the artifact and of both
     manifests.

The output directory must be new. Exit status 2 for a refused input, with one line.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MANIFEST_SCHEMA = "context-manifest/v1"
FREEZE_SCHEMA = "context-freeze/v1"
FIT_SCHEMA = "context-fit/v1"
ARTIFACT_DIR = "artifact"
RELOAD_TOLERANCE = 1e-5
RELOAD_TRAINING_ROWS = 512
USED_FOR = {"training": ["template, from the records of its target-absent histories", "normalizer", "weights"],
            "validation": ["threshold, from its target-absent histories", "monitor of the fit, which selects nothing"]}
TEST_ACCESS = ("none: this script read the sample sets that its manifests name and no record, decision, label or "
               "episode beside them")


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            hasher.update(block)
    return hasher.hexdigest()


def ids_sha256(values):
    return hashlib.sha256(json.dumps(sorted(values), separators=(",", ":")).encode("ascii")).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return path


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def area_under_curve(logits, labels):
    """The probability that a target-present history scores above a target-absent one. Ties count one half."""
    positives = sorted(value for value, label in zip(logits, labels) if label == 1)
    negatives = sorted(value for value, label in zip(logits, labels) if label == 0)
    if not positives or not negatives:
        return None
    wins, below = 0.0, 0
    for value in positives:
        while below < len(negatives) and negatives[below] < value:
            below += 1
        equal = below
        while equal < len(negatives) and negatives[equal] == value:
            equal += 1
        wins += below + 0.5 * (equal - below)
    return wins / (len(positives) * len(negatives))


def manifest_of(role, sets, facts):
    """What the sample sets of one split held, by identifiers and counts: a context-manifest/v1 object."""
    rows = [row for samples in sets for row in samples.rows]
    windows, keys, pairs = [row["window"] for row in rows], sorted({row["episode"] for row in rows}), \
        sorted({row["pair"] for row in rows})
    files = [{"file": str(Path(samples.path).resolve()), "sha256": samples.files[Path(samples.path).name]["sha256"],
              "rows": len(samples.rows), "files": samples.files,
              "patterns": sorted({row["pattern"] for row in samples.rows})} for samples in sets]
    return {"schema": MANIFEST_SCHEMA, "role": role, "used_for": USED_FOR[role], "samples": files,
            "samples_sha256": ids_sha256(item["sha256"] for item in files),
            "spec_sha256": facts["spec_sha256"], "shape": facts["shape"], "context": facts["context"],
            "elements": facts["elements"], "producer_steps": facts["producer_steps"], "windows": len(rows),
            "target_present": sum(row["label"] for row in rows), "target_absent": sum(1 - row["label"] for row in rows),
            "patterns": facts["patterns"][role],
            "by_pattern": {name: sum(row["pattern"] == name for row in rows) for name in facts["patterns"][role]},
            "by_records": {str(count): sum(row["records"] == count for row in rows)
                           for count in sorted({row["records"] for row in rows})},
            "scenes": facts["scenes"][role], "pairs": len(pairs), "pairs_sha256": ids_sha256(pairs),
            "episode_keys_sha256": ids_sha256(keys), "episode_keys": len(keys), "window_ids_sha256": ids_sha256(windows),
            "created_utc": utc_now()}


def train(training_paths, validation_paths, spec, settings, output_dir):
    """Run the six steps of this script. Returns the freeze record."""
    import numpy as np
    import torch

    from ocudu_cuda_isac.sensing import causal, cusense, presence
    from ocudu_cuda_isac.sensing.causal import CausalError
    from ocudu_cuda_isac.sensing.models import gru

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise CausalError(f"{output_dir} already exists. A training run is never overwritten.")
    phases, mark = {}, time.perf_counter()

    def phase(name):
        """What a part of this run took, so that a cost scales each part by what it grows with."""
        nonlocal mark
        phases[name], mark = time.perf_counter() - mark, time.perf_counter()
    cusense.check_spec(spec)
    causal.check_settings(settings)
    if not training_paths or not validation_paths:
        raise CausalError("a fit names one training and one validation sample set or more")
    sets = {"training": [causal.read_samples(path) for path in training_paths],
            "validation": [causal.read_samples(path) for path in validation_paths]}
    rows = {role: [row for samples in sets[role] for row in samples.rows] for role in sets}
    facts = causal.check_split(rows["training"], rows["validation"])
    if facts["spec_sha256"] != cusense.spec_sha256(spec) or facts["shape"] != causal.history_shape(spec):
        raise CausalError(f"the samples were computed with the specification {facts['spec_sha256']} on histories of the "
                          f"shape {facts['shape']}, and {spec['spec_id']} has the hash {cusense.spec_sha256(spec)} and "
                          f"the shape {causal.history_shape(spec)}")
    output_dir.mkdir(parents=True)
    phase("read")
    manifests = {role: manifest_of(role, sets[role], facts) for role in sets}
    for role, manifest in manifests.items():
        write_json(output_dir / f"{role}_manifest.json", manifest)

    # The background and the statistics of the z-score, on the training split and on no other history.
    parts = [(samples.rows, samples.tensors) for samples in sets["training"]]
    template = causal.fit_template(parts)
    normalizer = causal.fit_normalizer(parts, template)
    entry = settings["conditioning"]

    def tensors_of(role):
        frames = np.concatenate([causal.frames_of_set(samples.tensors, template, normalizer) for samples in sets[role]])
        mask = np.concatenate([np.asarray(samples.tensors["mask"]) for samples in sets[role]])
        context = np.concatenate([np.asarray(samples.tensors["context"]) for samples in sets[role]])
        present = np.concatenate([np.asarray(samples.tensors["present"]) for samples in sets[role]]).astype(np.float32)
        return (frames,) + causal.conditioned(entry, mask, context) + (present,)

    held = {role: tensors_of(role) for role in sets}
    phase("frames")
    device = causal.training_device(settings)
    net, history = causal.fit_model(rows["training"], *held["training"], settings, device,
                                    monitor=(rows["validation"],) + held["validation"])
    phase("fit")
    data, layout = gru.pack(net)
    # The scores of the frozen arithmetic: float32 on the CPU, one history at a time.
    scorer = causal.Scorer(net.config, data, layout, "cpu")
    logits = [scorer.predict(*(tensor[index:index + 1] for tensor in held["validation"]))[0]
              for index in range(len(rows["validation"]))]
    threshold = presence.calibrate_threshold(rows["validation"], logits, settings["threshold"]["target_false_alarm"],
                                             settings["threshold"]["min_negatives"])
    phase("score")
    made = causal.write_artifact(output_dir / ARTIFACT_DIR, settings["model_id"], entry, spec, facts["elements"],
                                 facts["producer_steps"], template, normalizer, net, threshold,
                                 facts["patterns"]["training"])
    # The artifact as it will be used: read back, on the CPU, from the tensors of the histories.
    loaded = causal.Model(causal.open_artifact(output_dir / ARTIFACT_DIR, made["sha256"]), "cpu")
    reload, checked, position = 0.0, {"training": 0, "validation": 0}, 0
    for samples in sets["validation"]:
        again = causal.scores_of(loaded, samples.tensors)
        for offset, value in enumerate(again):
            reload = max(reload, abs(value - logits[position + offset]))
        position += len(again)
        checked["validation"] += len(again)
    stride = max(1, math.ceil(len(rows["training"]) / RELOAD_TRAINING_ROWS))
    position = 0
    for samples in sets["training"]:
        chosen = [index for index in range(len(samples.rows)) if (position + index) % stride == 0]
        again = causal.scores_of(loaded, samples.tensors, chosen)
        for index, value in zip(chosen, again):
            direct = scorer.predict(*(tensor[position + index:position + index + 1] for tensor in held["training"]))[0]
            reload = max(reload, abs(value - direct))
        position += len(samples.rows)
        checked["training"] += len(chosen)
    if reload > RELOAD_TOLERANCE:
        raise CausalError(f"the artifact read back scores a history {reload:.3e} from the fit, above "
                          f"{RELOAD_TOLERANCE:g}")
    phase("reload")

    def rates(chosen):
        values = [logits[index] for index in chosen]
        labels = [rows["validation"][index]["label"] for index in chosen]
        positives = [value for value, label in zip(values, labels) if label == 1]
        negatives = [value for value, label in zip(values, labels) if label == 0]
        return {"target_present": len(positives), "detected": sum(value > threshold["logit"] for value in positives),
                "target_absent": len(negatives), "false_alarms": sum(value > threshold["logit"] for value in negatives),
                "area_under_curve": area_under_curve(values, labels)}

    everything = list(range(len(rows["validation"])))
    files = {path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
             for path in sorted((output_dir / ARTIFACT_DIR).iterdir())}
    fit = {"schema": FIT_SCHEMA, "history": history, "conditioning": entry,
           "normalizer_constant": normalizer["constant"], "normalizer_elements": normalizer["elements"],
           "template": {name: made["template"][name] for name in ("valid_elements", "records_min", "records_max",
                                                                  "fitted_on")},
           "parameters": made["model"]["parameters"], "graded": False,
           "at_the_frozen_threshold": {
               "validation": rates(everything),
               "by_pattern": {name: rates([index for index in everything if rows["validation"][index]["pattern"] == name])
                              for name in facts["patterns"]["validation"]},
               "by_records": {str(count): rates([index for index in everything
                                                 if rows["validation"][index]["records"] == count])
                              for count in sorted({row["records"] for row in rows["validation"]})}},
           "note": "the counts of the validation split are those of the histories the threshold was frozen on: they "
                   "describe the fit and are no result"}
    write_json(output_dir / "fit.json", fit)
    freeze = {"schema": FREEZE_SCHEMA, "model_id": settings["model_id"], "entry": gru.ENTRY, "conditioning": entry,
              "artifact": {"directory": ARTIFACT_DIR, "sha256": made["sha256"],
                           "weights_sha256": made["weights"]["sha256"], "template_sha256": made["template"]["sha256"],
                           "template_count_sha256": made["template"]["count_sha256"],
                           "normalizer_sha256": made["normalizer"]["sha256"],
                           "conditioning_sha256": made["conditioning"]["definition_sha256"],
                           "threshold_sha256": made["threshold"]["sha256"], "files": files},
              "input": {"entry": spec["input"]["entry"], "spec_id": spec["spec_id"], "spec_sha256": facts["spec_sha256"],
                        "history": made["input"]["history"], "shapes": made["input"]["shapes"],
                        "elements": facts["elements"]},
              "patterns": facts["patterns"],
              "threshold": made["threshold"], "settings": settings, "settings_sha256": causal.settings_sha256(settings),
              "manifests": {role: {"file": f"{role}_manifest.json",
                                   "sha256": sha256_file(output_dir / f"{role}_manifest.json"),
                                   "samples_sha256": manifests[role]["samples_sha256"],
                                   "windows": manifests[role]["windows"]} for role in manifests},
              "fit": {"file": "fit.json", "sha256": sha256_file(output_dir / "fit.json"),
                      "initial_loss": history["initial_loss"], "final_loss": history["final_loss"],
                      "epochs": history["epochs"], "device": history["device"], "seconds": history["seconds"],
                      "steps": history["steps"], "steady": history["steady"]},
              "phases": dict(phases, grows_with={"read": "the histories of both splits", "frames": "the histories of "
                                                 "both splits", "fit": "the steps of the optimizer",
                                                 "score": "the validation histories", "reload": "the validation "
                                                 "histories and a fixed count of training histories"}),
              "reload": {"largest_logit_difference": reload, "tolerance": RELOAD_TOLERANCE, "device": "cpu",
                         "rows": checked, "training_stride": stride},
              "test_access": TEST_ACCESS, "frozen_utc": utc_now(), "frozen_monotonic_ns": time.monotonic_ns(),
              "software": {"python": platform.python_version(), "torch": torch.__version__,
                           "numpy": np.__version__, "machine": platform.machine(),
                           "script_sha256": sha256_file(__file__), "module_sha256": sha256_file(causal.__file__),
                           "model_sha256": sha256_file(gru.__file__)}}
    write_json(output_dir / "freeze.json", freeze)
    return freeze


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--training", required=True, type=Path, action="append",
                        help="context-sample/v1 rows of the training split (repeatable: one set per allocation pattern)")
    parser.add_argument("--validation", required=True, type=Path, action="append",
                        help="context-sample/v1 rows of the validation split (repeatable)")
    parser.add_argument("--spec", required=True, type=Path, help="cusense-spec/v1 file the histories were cut with")
    parser.add_argument("--config", required=True, type=Path, help="context-train-config/v1 file")
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for the artifact and its records")
    args = parser.parse_args(argv)
    try:
        from ocudu_cuda_isac.sensing import causal, cusense, presence
    except ImportError as error:
        parser.exit(2, f"train_context: the model needs NumPy and PyTorch in this interpreter: {error}\n")
    try:
        try:
            settings = json.loads(args.config.read_text(encoding="ascii"))
        except (OSError, ValueError) as error:
            raise causal.CausalError(f"cannot read the training configuration: {error}") from None
        freeze = train(args.training, args.validation, cusense.load_spec(args.spec), settings, args.output_dir)
    except (causal.CausalError, cusense.CuSenseError, presence.PresenceError) as error:
        parser.exit(2, f"train_context: {error}\n")
    threshold = freeze["threshold"]
    print(f"train_context: model {freeze['model_id']} {freeze['artifact']['sha256'][:12]}, arm {freeze['conditioning']}, on "
          f"histories of {freeze['input']['history']} places under {', '.join(freeze['patterns']['training'])}, from "
          f"{freeze['manifests']['training']['windows']} training histories, {freeze['fit']['epochs']} epochs on "
          f"{freeze['fit']['device']}, loss {freeze['fit']['initial_loss']:.4f} to {freeze['fit']['final_loss']:.4f}; "
          f"threshold logit {threshold['logit']:.4f} from {threshold['negatives']} validation negatives, "
          f"{threshold['exceeding']} above it of {threshold['allowed']} allowed; frozen {freeze['frozen_utc']}")
    print(args.output_dir / "freeze.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
