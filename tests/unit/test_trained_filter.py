"""Unit gate of implementation index I-18 (selector trained_filter): python tests/unit/test_trained_filter.py

The records of the trained channel filter of the pinned Aerial Framework
(src/ocudu_cuda_isac/evaluation/trained_filter.py) and the channels of the room as its trainer
reads them (src/ocudu_cuda_isac/episodes/filter_channels.py). Every refusal of the card of the
step that a record makes is asked here on a record that the case builds: the channels of a fit
and the group that a gain is formed from, a key of a configuration that the study does not
list, a fit with fewer steps than the package, a file of channels in another order of axes,
model files that are not those of the list of their host, an entry and a row without what
names them, a point from a positive or from the scores of another filter, a capture of another
group, and a timed pair of two sessions or with an engine below level 5.

Turned off by these cases, each with the case that holds it elsewhere: the reader of a research
set and the level of an entry, which the cases of the channel writer answer with a set of two
entries that they write (the quick check of the step reads the set of the host, and its reader
is held by the unit modules of I-04); and the library of the file format, which is no part of
the environment of this repository (the case of the file holds the writer against the format
as its specification states it and, where the library is installed, against the library; the
quick check on the Spark reads a body back by the reader of the trainer).

No case reads a result of this checkout, a GPU or the state of the host it runs on.

    python tests/unit/test_trained_filter.py -v
"""

import copy
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the channels of the room and the file that the trainer reads are formed with NumPy"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# The hosted workflow runs the twin suite on two interpreters without NumPy, where this module loads, the cases
# of the channel writer skip and the cases of the records run: episodes/filter_channels.py is NumPy where it is
# imported, and evaluation/trained_filter.py is of the standard library. The cases of the driver take record_of
# from this module, so it loads on every host.
if np is not None:
    from ocudu_cuda_isac.episodes import filter_channels as fc  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as tf  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

STUDY = ROOT / "experiments/infocom_ws/addendum/filter/filter.json"
LIBRARY = importlib.util.find_spec("safetensors") is not None
A, B = "a" * 64, "b" * 64


def record_of(study, fit="site-a", **changes):
    """A record trained-filter/v1 of one fit of the study, as the tool of the step seals it."""
    item = next(entry for entry in study["fits"] if entry["id"] == fit)
    recipe = study["recipes"][item["recipe"]]
    epochs = changes.pop("epochs", recipe["epochs"])
    loss = changes.pop("val_loss", [1.0 / (index + 1) if index < epochs // 2 else 2.0 / epochs + 0.001 * index
                                    for index in range(epochs)])
    found, best, _ = tf.converged(loss, study["convergence"]["last_share"])
    differs = {key: [None, 1] for key in recipe["differs"]}
    gain = {"value": 1.0, "formed_from": None}
    if item["recipe"] == "package":
        gain = {"value": tf.gain_of(4.0, 1.0), "formed_from": {"group": "training", "room_power": 4.0, "fit_power": 1.0}}
    record = {"schema": tf.RECORD_SCHEMA, "label": tf.LABEL, "fit": fit, "entry": item["entry"], "recipe": item["recipe"],
              "pin": {"name": "aerial-framework", "commit": "ec862e6" + "0" * 33},
              "config": {"package": "file.yaml", "package_sha256": A, "fit_sha256": B, "differs": differs},
              "channels": {"body": recipe["channels"], "counts": {"train": recipe["training"], "val": 8}},
              "dmrs": {"route": "handed_over"}, "seeds": {"training": item["seed"], "validation_noise": item["seed"] + 1},
              "epochs": epochs, "steps": tf.steps_of(recipe["training"], study["pin"]["package_recipe"]["batch"], epochs),
              "history": {"train_loss": list(loss), "val_loss": list(loss)}, "model_epoch": best,
              "converged": {"converged": found, "last_share": study["convergence"]["last_share"]},
              "attempts": [{"attempt": 1}], "memory": {"peak_bytes": 1}, "seconds": {"fit": 1.0},
              "host": {"name": "station-a", "protocol_host": "station", "jax": {"platform": "cpu", "devices": ["TFRT_CPU_0"]}},
              "model": {"files": {"model_params.flax": A, "model_config.yaml": B}}, "gain": gain,
              "trained_by": study["trained_by"]}
    for key, value in changes.items():
        record[key] = value
    return tf.sealed(record)


class Recipes(unittest.TestCase):
    """The arithmetic of a recipe and the study as the tree holds it."""

    @classmethod
    def setUpClass(cls):
        cls.study = tf.load_study(STUDY)

    def test_the_counts_of_the_package_are_those_that_the_generator_and_the_trainer_of_the_pin_make(self):
        package = self.study["pin"]["package_recipe"]
        self.assertEqual(tf.split_counts(package["channels"], package["validation_frac"]), (55706, 9830))
        self.assertEqual(tf.steps_of(55706, package["batch"], package["epochs"]), 8710)
        self.assertEqual(self.study["recipes"]["package"]["steps"], 8710)
        self.assertEqual(tf.epochs_for(8710, 8640, 64), 65)
        self.assertEqual(self.study["recipes"]["site"]["steps"], tf.steps_of(8640, 64, 65))
        training, _ = tf.split_counts(16384, package["validation_frac"])
        self.assertEqual(tf.epochs_for(8710, training, 64), 40)
        self.assertEqual(tf.split_counts(2, 0.15), (1, 1))
        with self.assertRaisesRegex(tf.FilterRecordError, "at least two channels"):
            tf.split_counts(1, 0.15)

    def test_a_study_with_fewer_steps_than_the_package_is_refused(self):
        study = copy.deepcopy(self.study)
        study["recipes"]["site"].update(epochs=30, warmup_epochs=15, steps=tf.steps_of(8640, 64, 30))
        with self.assertRaisesRegex(tf.FilterRecordError, "fewer than the 8710 of the recipe of the package"):
            tf.check_study(study)
        study = copy.deepcopy(self.study)
        study["recipes"]["site"]["steps"] += 1
        with self.assertRaisesRegex(tf.FilterRecordError, "the steps of the recipe site are those of its training channels"):
            tf.check_study(study)

    def test_a_study_is_refused_for_one_seed_two_fits_of_one_entry_a_gain_of_another_group_and_a_point_elsewhere(self):
        for change, said in (
                (lambda s: s["fits"].__setitem__(3, dict(s["fits"][3], seed=42)), "fitted on two seeds"),
                (lambda s: s["fits"].__setitem__(1, dict(s["fits"][1], entry="ai_tukey_filter")), "two fits become one entry"),
                (lambda s: s["fits"].__setitem__(2, dict(s["fits"][2], entry="ai_tukey_filter_b")), "is of the recipe package"),
                (lambda s: s["gain"].update(group="validation"), "formed from the group training alone"),
                (lambda s: s["points"].update(group="held_out"), "frozen on validation negatives"),
                (lambda s: s["timed"].update(level=0), "builder level 5"),
                (lambda s: s["hosts"].update(rows="station"), "the Spark as the host of every engine"),
                (lambda s: s["hosts"].pop("platform"), "declares the platforms of JAX in the order cuda, cpu"),
                (lambda s: s["hosts"]["platform"].update(order=["cpu", "cuda"]), "in the order cuda, cpu"),
                (lambda s: s["hosts"]["platform"].update(relative_tolerance=0), "the tolerance to which an operation"),
                (lambda s: s["proof"].pop("inputs_noise"), "against which power the trainer is given its noise level"),
                (lambda s: s["proof"]["inputs_noise"].update(power="set"), "inputs_noise.power is 'grid'"),
                (lambda s: s["proof"]["inputs_noise"].update(rule=" "), "with its rule"),
                (lambda s: s.update(more=1), "exactly its fields: more")):
            study = copy.deepcopy(self.study)
            change(study)
            with self.assertRaisesRegex(tf.FilterRecordError, said):
                tf.check_study(study)

    def test_a_fit_has_converged_where_its_best_epoch_is_not_among_its_last_tenth(self):
        self.assertEqual(tf.converged([5, 4, 3, 2, 1, 1.5, 1.6, 1.7, 1.8, 1.9]), (True, 5, 10))
        self.assertEqual(tf.converged([5, 4, 3, 2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4]), (False, 10, 10))
        self.assertEqual(tf.converged([3, 1, 1, 2] * 5)[1], 2)             # the first of equal losses, as the trainer keeps it
        self.assertEqual(tf.converged(list(range(65, 0, -1)))[2], 59)       # the last tenth of 65 epochs is 7 epochs
        with self.assertRaisesRegex(tf.FilterRecordError, "a number for every epoch"):
            tf.converged([1.0, float("nan")])

    def test_the_count_of_a_fallback_is_the_largest_power_of_two_under_the_share_of_the_free_memory(self):
        peak = lambda count: 1000 + 10 * count  # noqa: E731
        self.assertEqual(tf.fallback_count(peak, 400000, 0.6, 16384), 16384)
        self.assertEqual(tf.fallback_count(peak, 100000, 0.6, 16384), 4096)
        with self.assertRaisesRegex(tf.FilterRecordError, "no body of generated channels"):
            tf.fallback_count(peak, 1000, 0.6, 16384)

    def test_a_fit_sets_the_seed_and_what_its_recipe_declares_and_nothing_else(self):
        fits = {fit["id"]: fit for fit in self.study["fits"]}
        self.assertEqual(tf.fit_overrides(self.study, fits["package-a"]), {"training.seed": 42})
        self.assertEqual(tf.fit_overrides(self.study, fits["package-b"]), {"training.seed": 43})
        site = tf.fit_overrides(self.study, fits["site-b"])
        self.assertEqual(site, {"training.seed": 43, "training.num_epochs": 65, "training.warmup_epochs": 32,
                                "training.snr_min_db": -25.0, "training.snr_max_db": 35.0})
        self.assertEqual(tf.fit_overrides(self.study, fits["package-a"], 20)["training.warmup_epochs"], 10)


class Fits(unittest.TestCase):
    """The record of a fit: what it names, and what it is refused for."""

    @classmethod
    def setUpClass(cls):
        cls.study = tf.load_study(STUDY)

    def test_a_record_of_each_fit_of_the_study_passes_on_its_own_and_against_the_study(self):
        for fit in self.study["fits"]:
            record = record_of(self.study, fit["id"])
            self.assertIs(tf.check_record(record, self.study), record)

    def test_a_configuration_that_differs_in_a_key_that_the_study_does_not_list_is_refused_by_name(self):
        package = {"training": {"seed": 0, "num_epochs": 10, "learning_rate": 5e-05}, "model": {"num_layers": 2},
                   "paths": {"output_dir": "x"}}
        fit = copy.deepcopy(package)
        fit["training"].update(seed=42, learning_rate=1e-4)
        found = tf.differences(package, fit)
        self.assertEqual(found, {"training.learning_rate": [5e-05, 1e-4], "training.seed": [0, 42]})
        said = tf.fit_refusal(found, self.study["recipes"]["package"])
        self.assertIn("differs from the file of the package in training.learning_rate", said)
        self.assertIsNone(tf.fit_refusal({"training.seed": [0, 42]}, self.study["recipes"]["package"]))
        record = record_of(self.study, "package-a")
        record["config"]["differs"]["model.num_layers"] = [2, 4]
        with self.assertRaisesRegex(tf.FilterRecordError, "model.num_layers, which the study does not list"):
            tf.check_record(tf.sealed(record), self.study)

    def test_more_epochs_are_allowed_to_a_second_attempt_and_to_a_fit_that_fell_back_and_to_no_other(self):
        record = record_of(self.study, "package-a")
        record["config"]["differs"]["training.num_epochs"] = [10, 20]
        with self.assertRaisesRegex(tf.FilterRecordError, "training.num_epochs, which the study does not list"):
            tf.check_record(tf.sealed(record), self.study)
        again = dict(record, attempts=[{"attempt": 1}, {"attempt": 2}])
        tf.check_record(tf.sealed(again), self.study)
        fell_back = dict(record, host={"name": "spark-a", "protocol_host": "spark", "jax": {"platform": "cuda"}})
        tf.check_record(tf.sealed(fell_back), self.study)

    def test_a_fit_with_fewer_steps_than_the_package_is_refused(self):
        record = record_of(self.study, "site-a", epochs=40)
        tf.check_record(record)
        with self.assertRaisesRegex(tf.FilterRecordError, "5400 steps of the optimizer, fewer than the 8710"):
            tf.check_record(record, self.study)

    def test_the_model_of_record_is_the_best_epoch_of_the_trainer_and_no_other(self):
        record = record_of(self.study, "site-a")
        other = dict(record, model_epoch=record["model_epoch"] + 1)
        with self.assertRaisesRegex(tf.FilterRecordError, "no row, detection or decode chooses a model"):
            tf.check_record(tf.sealed(other), self.study)
        with self.assertRaisesRegex(tf.FilterRecordError, "does not have the hash it names"):
            tf.check_record(other, self.study)
        said = dict(record, converged={"converged": not record["converged"]["converged"], "last_share": 0.1})
        with self.assertRaisesRegex(tf.FilterRecordError, "whether the fit converged"):
            tf.check_record(tf.sealed(said), self.study)

    def test_a_record_names_its_host_the_route_of_its_dmrs_its_model_and_who_trained_it(self):
        record = record_of(self.study, "site-a")
        for change, said in ((dict(host={"name": "x", "protocol_host": "laptop"}), "names its host"),
                             (dict(host={"name": "x", "protocol_host": "station"}), "names the platform of JAX that made it"),
                             (dict(host={"name": "x", "protocol_host": "station", "jax": {"platform": "tpu"}}),
                              "names the platform of JAX that made it: cuda or cpu"),
                             (dict(dmrs={"route": "copied"}), "plugin or handed_over"),
                             (dict(model={"files": {"model_params.flax": A}}), "the two files of its model by hash"),
                             (dict(trained_by=" "), "who trained it"),
                             (dict(label="primary"), "carries the label addendum")):
            with self.assertRaisesRegex(tf.FilterRecordError, said):
                tf.check_record(tf.sealed(dict(record, **change)), self.study)

    def test_a_gain_is_formed_from_training_entries_and_from_no_other_group(self):
        self.assertAlmostEqual(tf.gain_of(4.0, 1.0), 0.5)
        formed = {"group": "training", "room_power": 4.0, "fit_power": 1.0}
        self.assertEqual(tf.check_gain({"value": 0.5, "formed_from": formed})["value"], 0.5)
        self.assertEqual(tf.check_gain({"value": 1.0, "formed_from": None})["value"], 1.0)
        for group in ("validation", "held_out", "reserve"):
            with self.assertRaisesRegex(tf.FilterRecordError, f"formed from the group '{group}'.*training entries alone"):
                tf.check_gain({"value": 0.5, "formed_from": dict(formed, group=group)})
        with self.assertRaisesRegex(tf.FilterRecordError, "not the ratio of the two mean powers"):
            tf.check_gain({"value": 0.7, "formed_from": formed})
        with self.assertRaisesRegex(tf.FilterRecordError, "names nothing that it was formed from"):
            tf.check_gain({"value": 0.5, "formed_from": None})
        record = record_of(self.study, "package-a")
        record["gain"]["formed_from"]["group"] = "validation"
        with self.assertRaisesRegex(tf.FilterRecordError, "the gain of the fit package-a was formed from the group"):
            tf.check_record(tf.sealed(record), self.study)


class Handover(unittest.TestCase):
    """What one host hands the other: the files of a fit against the list that their host wrote."""

    def test_model_files_that_are_not_those_of_the_list_of_their_host_are_refused_by_name(self):
        with tempfile.TemporaryDirectory() as scratch:
            there, here = Path(scratch) / "there", Path(scratch) / "here"
            for where in (there, here):
                (where / "models" / "ai_tukey_filter").mkdir(parents=True)
                (where / "models" / "ai_tukey_filter" / "model_params.flax").write_bytes(b"weights")
                (where / "models" / "ai_tukey_filter" / "model_config.yaml").write_text("d_model: 64\n")
            names = ["models/ai_tukey_filter/model_params.flax", "models/ai_tukey_filter/model_config.yaml"]
            listed = tf.files_record(there, "station-a", names)
            self.assertEqual(tf.check_taken(listed, here), 2)
            (here / names[0]).write_bytes(b"other weights")
            with self.assertRaisesRegex(tf.FilterRecordError, "model_params.flax has the hash .* no entry is made of it"):
                tf.check_taken(listed, here)
            (here / names[0]).unlink()
            with self.assertRaisesRegex(tf.FilterRecordError, "model_params.flax of the list of station-a is not below"):
                tf.check_taken(listed, here)
            with self.assertRaisesRegex(tf.FilterRecordError, "with the hash it names"):
                tf.check_taken(dict(listed, host="another"), there)
            with self.assertRaisesRegex(tf.FilterRecordError, "names every file that it hands over"):
                tf.files_record(there, "station-a", names + ["models/ai_tukey_filter/absent"])


class Entries(unittest.TestCase):
    """An entry of the adapter as the records name it, and a row of it."""

    @classmethod
    def setUpClass(cls):
        cls.study = tf.load_study(STUDY)

    def entry(self, fit="site-a", name=None, supplied_by=None):
        record = record_of(self.study, fit)
        return tf.entry_record(name or record["entry"], record, record["sha256"], supplied_by)

    def row(self, entry, **changes):
        row = {"schema": tf.ROW_SCHEMA, "label": tf.LABEL, "labels": [tf.LABEL, "functional"], "cell": "f9-x",
               "channel_filter": entry["entry"], "trained_configuration": tf.configuration_of(entry), "group": "validation"}
        row.update(changes)
        return row

    def test_an_entry_names_its_model_by_hash_its_gain_and_its_fit(self):
        entry = self.entry("package-a")
        self.assertEqual(entry["model"]["files"], {"model_params.flax": A, "model_config.yaml": B})
        self.assertEqual((entry["fit"]["id"], entry["fit"]["host"]["name"], entry["fit"]["dmrs_route"],
                          entry["fit"]["jax_platform"]), ("package-a", "station-a", "handed_over", "cpu"))
        self.assertEqual(entry["gain"]["value"], 0.5)
        for change, said in ((dict(model={"files": {"model_params.flax": A}}), "names the two files of its model by hash"),
                             (dict(gain={"value": 0.0}), "names its gain"),
                             (dict(entry="free_energy_filter"), "no filter-entry/v1 object of an entry"),
                             (dict(fit={"host": {}}), "names the host of its fit")):
            with self.assertRaisesRegex(tf.FilterRecordError, said):
                tf.check_entry(dict(entry, **change))

    def test_the_entry_of_a_supplied_model_says_who_supplied_it(self):
        with self.assertRaisesRegex(tf.FilterRecordError, "does not say by whom"):
            self.entry("package-a", tf.RELEASED)
        entry = self.entry("package-a", tf.RELEASED, "NVIDIA, by a named release")
        self.assertEqual(entry["supplied_by"], "NVIDIA, by a named release")

    def test_a_row_without_its_trained_configuration_or_its_label_is_refused(self):
        entry = self.entry("site-a")
        self.assertEqual(tf.check_row(self.row(entry))["channel_filter"], "ai_tukey_filter_site")
        configuration = tf.configuration_of(entry)
        self.assertEqual((configuration["model"], configuration["gain"], configuration["fit"]["host"],
                          configuration["fit"]["platform"]),
                         ({"model_params.flax": A, "model_config.yaml": B}, 1.0, "station-a", "cpu"))
        for change, said in (
                (dict(trained_configuration=None), "does not name its trained configuration by the hashes of its model"),
                (dict(trained_configuration=dict(configuration, model={"model_params.flax": A})), "by the hashes of its model"),
                (dict(trained_configuration=dict(configuration, gain=None)), "does not name the gain of its entry"),
                (dict(trained_configuration=dict(configuration, fit={"host": ""})), "the host of its fit"),
                (dict(labels=["functional"]), "carries the label addendum"),
                (dict(label="primary"), "carries the label addendum"),
                (dict(channel_filter="free_energy_filter"), "names its entry of the adapter as its channel filter"),
                (dict(group="reserve"), "validation or on held-out windows")):
            with self.assertRaisesRegex(tf.FilterRecordError, said):
                tf.check_row(self.row(entry, **change))

    def test_the_cells_of_the_entries_are_cells_that_the_step_planned(self):
        cells = [json.loads(text) for text in (STUDY.parent / "cells.jsonl").read_text(encoding="ascii").splitlines()]
        ids = {cell["id"] for cell in cells}
        self.assertEqual(len(cells), 40)
        self.assertTrue(set(tf.cell_ids(tuple(tf.ENTRIES)).values()) <= ids)
        self.assertTrue(all(cell["schema"] == tf.CELL_SCHEMA and tf.LABEL in cell["labels"] for cell in cells))
        self.assertEqual({cell["run"]["axes"]["host"] for cell in cells}, {"aerial_framework"})
        self.assertEqual(sorted({fit["entry"] for fit in self.study["fits"]}), sorted(tf.ENTRIES))


class Points(unittest.TestCase):
    """A point of a filter of its own, and the decisions at a threshold."""

    SCORES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 5.0, 0.05]
    LABELS = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    ARTIFACT = {"seed": "seed-1", "id": "ws-100-cnn-o2-s1", "sha256": A}

    def test_the_threshold_is_that_of_the_rule_of_the_study_on_the_negatives_alone(self):
        found = tf.threshold_at(self.SCORES, self.LABELS, 0.01)
        self.assertEqual((found["logit"], found["negatives"], found["allowed"], found["exceeding"]), (1.0, 10, 0, 0))
        self.assertEqual(tf.threshold_at(self.SCORES, self.LABELS, 0.2)["logit"], 0.8)
        moved = tf.threshold_at(self.SCORES[:10] + [50.0, -50.0], self.LABELS, 0.01)
        self.assertEqual(moved["logit"], 1.0)                                 # a positive moves no threshold
        with self.assertRaisesRegex(tf.FilterRecordError, "there is none"):
            tf.threshold_at([1.0, 2.0], [1, 1], 0.01)

    def test_a_point_from_another_group_or_from_the_scores_of_another_filter_is_refused(self):
        point = tf.own_point("ai_tukey_filter", self.ARTIFACT, self.SCORES, self.LABELS, "validation", "ai_tukey_filter", 0.01)
        self.assertEqual((point["read"], point["threshold"]["logit"]), ({"negatives": 10, "positives": 0}, 1.0))
        self.assertIs(tf.check_point(point, "ai_tukey_filter"), point)
        for group in ("held_out", "training", "reserve"):
            with self.assertRaisesRegex(tf.FilterRecordError, "nothing is thresholded on another group"):
                tf.own_point("ai_tukey_filter", self.ARTIFACT, self.SCORES, self.LABELS, group, "ai_tukey_filter", 0.01)
        with self.assertRaisesRegex(tf.FilterRecordError, "asked of the scores of free_energy_filter"):
            tf.own_point("ai_tukey_filter", self.ARTIFACT, self.SCORES, self.LABELS, "validation", "free_energy_filter", 0.01)
        with self.assertRaisesRegex(tf.FilterRecordError, "the row is of ai_tukey_filter_site"):
            tf.check_point(point, "ai_tukey_filter_site")

    def test_a_point_that_was_formed_from_a_positive_is_refused(self):
        point = tf.own_point("ai_tukey_filter", self.ARTIFACT, self.SCORES, self.LABELS, "validation", "ai_tukey_filter", 0.01)
        with self.assertRaisesRegex(tf.FilterRecordError, "formed from 2 target-present scores"):
            tf.check_point(dict(point, read={"negatives": 10, "positives": 2}))
        with self.assertRaisesRegex(tf.FilterRecordError, "frozen on validation negatives"):
            tf.check_point(dict(point, group="held_out"))
        above = dict(point, threshold=dict(point["threshold"], exceeding=3))
        with self.assertRaisesRegex(tf.FilterRecordError, "no more negatives above it than its rule allows"):
            tf.check_point(above)
        with self.assertRaisesRegex(tf.FilterRecordError, "one score and one label"):
            tf.own_point("ai_tukey_filter", self.ARTIFACT, self.SCORES, self.LABELS[:-1] + [2], "validation",
                         "ai_tukey_filter", 0.01)

    def test_a_score_equal_to_its_threshold_is_no_alert_and_the_area_counts_a_tie_as_one_half(self):
        found = tf.decisions(self.SCORES, self.LABELS, 1.0)
        self.assertEqual(found["target_present"], {"of": 2, "detected": 1})
        self.assertEqual(found["target_absent"], {"of": 10, "alerts": 0})
        self.assertEqual(found["ties"], 1)
        self.assertEqual(tf.decisions(self.SCORES, self.LABELS, 0.85)["target_absent"]["alerts"], 2)
        self.assertEqual(tf.area_under_curve([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1]), 1.0)
        self.assertEqual(tf.area_under_curve([1.0, 1.0], [0, 1]), 0.5)
        self.assertEqual(tf.area_under_curve(self.SCORES, self.LABELS), 0.5)
        self.assertIsNone(tf.area_under_curve([1.0], [1]))

    def test_a_capture_of_another_group_than_validation_is_replayed_by_no_stage_of_the_job(self):
        captures = [{"name": f"{role}-{index:02d}", "role": role}
                    for role in ("training", "validation", "held_out", "reserve") for index in range(2)]
        self.assertEqual([item["name"] for item in tf.captures_of(captures)], ["validation-00", "validation-01"])
        self.assertIsNone(tf.capture_refusal(captures[2]))
        for capture in captures[:2] + captures[4:]:
            self.assertIn("replays validation captures and no other", tf.capture_refusal(capture))


class Pair(unittest.TestCase):
    """The timed pair: the default filter of the pin and an entry in one session, with engines of level 5."""

    def pair(self):
        def arm(name, session="i18-filter-0123"):
            engine = {"name": f"module-{name}-s07-l5", "builder_level": 5, "kind": "module", "channel_filter": name}
            return {"session": session, "rows": [{"mode": mode, "labels": ["tv_direct", "call_timed", tf.LABEL],
                                                   "engines": [dict(engine)]} for mode in ("stream", "graph")]}
        return {"schema": tf.PAIR_SCHEMA, "label": tf.LABEL, "status": "executed", "session": "i18-filter-0123",
                "control": "free_energy_filter", "entry": "ai_tukey_filter_site",
                "arms": {"free_energy_filter": arm("free_energy_filter"), "ai_tukey_filter_site": arm("ai_tukey_filter_site")}}

    def test_a_pair_of_one_session_with_engines_of_the_kind_module_at_level_5_is_a_timed_pair(self):
        self.assertIsNone(tf.pair_refusal(self.pair()))

    def test_a_pair_of_two_sessions_is_refused(self):
        pair = self.pair()
        pair["arms"]["ai_tukey_filter_site"]["session"] = "i18-filter-4567"
        self.assertIn("a pair is timed in one session, so that the filter is its one factor", tf.pair_refusal(pair))

    def test_a_pair_with_an_engine_below_level_5_or_of_another_kind_or_filter_is_refused(self):
        pair = self.pair()
        pair["arms"]["ai_tukey_filter_site"]["rows"][1]["engines"][0]["builder_level"] = 0
        self.assertIn("was lowered at builder level 0: a timed row needs level 5", tf.pair_refusal(pair))
        pair = self.pair()
        pair["arms"]["ai_tukey_filter_site"]["rows"][0]["engines"][0]["kind"] = "tap"
        self.assertIn("timed with engines of the kind module of its own filter", tf.pair_refusal(pair))
        pair = self.pair()
        pair["arms"]["ai_tukey_filter_site"]["rows"][0]["engines"][0]["channel_filter"] = "free_energy_filter"
        self.assertIn("of its own filter", tf.pair_refusal(pair))
        pair = self.pair()
        pair["arms"]["free_energy_filter"]["rows"].pop()
        self.assertIn("one row for each of the modes stream and graph", tf.pair_refusal(pair))
        pair = self.pair()
        pair["arms"]["free_energy_filter"]["rows"][0]["labels"] = ["tv_direct"]
        self.assertIn("carries call_timed beside tv_direct", tf.pair_refusal(pair))
        pair = self.pair()
        del pair["arms"]["free_energy_filter"]
        self.assertIn("two arms, the control among them", tf.pair_refusal(pair))


class Approval(unittest.TestCase):
    """The approval of the cost binds the plan that the tree holds."""

    def test_an_approval_of_another_plan_or_without_its_route_starts_no_job(self):
        cost = {"schema": "filter-cost/v1", "plan_sha256": A, "hosts": {}}
        approval = tf.approval_of(A, cost, "Unit Gate", "2026-12-17T00:00:00Z", "station", "handed_over", 2,
                                  jax_platform="cpu")
        self.assertEqual(tf.check_approval(approval, A)["jobs"], 2)
        self.assertEqual(approval["jax_platform"], "cpu")
        with self.assertRaisesRegex(tf.FilterRecordError, "the platform of JAX and how many fits run side by side"):
            tf.approval_of(A, cost, "Unit Gate", "2026-12-17T00:00:00Z", "station", "handed_over", 2)
        older = {key: value for key, value in approval.items() if key not in ("jax_platform", "sha256")}
        with self.assertRaisesRegex(tf.FilterRecordError, "the route of the DM-RS and the platform of JAX"):
            tf.check_approval(tf.sealed(older), A)
        self.assertEqual(approval["cost_sha256"], tf.sha256_of(cost))
        with self.assertRaisesRegex(tf.FilterRecordError, "a changed plan is reviewed and approved again"):
            tf.check_approval(approval, B)
        with self.assertRaisesRegex(tf.FilterRecordError, "with the hash it names"):
            tf.check_approval(dict(approval, jobs=4), A)
        for change in (dict(fits_host="laptop"), dict(dmrs_route="copied"), dict(by=" "), dict(jobs=0),
                       dict(jax_platform="tpu")):
            arguments = dict(dict(fits_host="station", dmrs_route="plugin", by="Unit Gate", jobs=1, jax_platform="cuda"),
                             **change)
            with self.assertRaisesRegex(tf.FilterRecordError, "an approval names who gave it"):
                tf.approval_of(A, cost, arguments["by"], "2026-12-17T00:00:00Z", arguments["fits_host"],
                               arguments["dmrs_route"], arguments["jobs"], jax_platform=arguments["jax_platform"])


def strict_read(path):
    """A file of the safetensors format, read by the rules of its specification alone: eight bytes of header length,
    a JSON header of tensors with their type, shape and offsets, and a buffer that the tensors cover without a gap."""
    data = Path(path).read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + length].decode("utf-8"))
    header.pop("__metadata__", None)
    buffer = data[8 + length:]
    spans = sorted((item["data_offsets"][0], item["data_offsets"][1], name) for name, item in header.items())
    at = 0
    for begin, end, name in spans:
        assert begin == at, f"{name} begins at {begin}, behind a gap or an overlap"
        assert header[name]["dtype"] == "F32" and end - begin == 4 * int(np.prod(header[name]["shape"])), name
        at = end
    assert at == len(buffer), "the tensors do not cover the buffer"
    return {name: np.frombuffer(buffer[item["data_offsets"][0]:item["data_offsets"][1]], dtype="<f4").reshape(item["shape"])
            for name, item in header.items()}, length


@unittest.skipIf(np is None, NEEDS)
class Channels(unittest.TestCase):
    """The channels of the room in the file, the axes and the level that the trainer reads."""

    # The grid gain of each entry of the set of a case. The entries of a set hold more than one, as ws_pusch_100 does:
    # one for each target-absent case that they were calibrated on.
    GAINS = (2.0, 4.0, 2.0, 2.0, 2.0)

    def write_set(self, root, groups=("training", "training", "validation", "held_out", "reserve"), subcarriers=24):
        """A set of some entries, each of three opportunities: the manifest, the stored channel and the entry manifest."""
        root, rows, rng = Path(root), [], np.random.default_rng(18)
        for index, group in enumerate(groups):
            directory = root / "episodes" / f"ep-{index:03d}"
            directory.mkdir(parents=True)
            stored = (rng.standard_normal((3, 4, 1, 14, subcarriers)) + 1j * rng.standard_normal((3, 4, 1, 14, subcarriers)))
            np.save(directory / fc.CASE_FILE, stored.astype("<c8"))
            # The rule of a set: sigma^2 is the reference power over 10^(snr_db / 10), and the gain one over the root
            # of that power, so (gain sigma)^2 is 10^(-snr_db / 10): a sigma of 0.05 under a gain of 2 at 20 dB.
            gain = self.GAINS[index % len(self.GAINS)]
            (directory / "manifest.json").write_text(json.dumps({"episode_id": f"ep-{index:03d}", "gain": gain,
                                                                 "noise": {"snr_db": 20.0, "sigma": 0.1 / gain}}) + "\n")
            rows.append({"episode_id": f"ep-{index:03d}", "group": group, "trajectory": f"t{index}",
                         "directory": f"episodes/ep-{index:03d}",
                         "manifest_sha256": tf.file_sha256(directory / "manifest.json"), "files": {}})
        (root / "manifest.json").write_text(json.dumps({"set_id": "unit_set", "episodes": rows}) + "\n")
        return root

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.protocol = ws.Records(ROOT / "experiments/infocom_ws").protocol
        self.opened, kept = [], (fc.rs.load_manifest, fc.level_of, np.load)
        fc.rs.load_manifest = lambda directory: json.loads((Path(directory) / "manifest.json").read_text())
        fc.level_of = lambda manifest: {"grid_gain": manifest["gain"], "reference_power": 0.25, "declared_scale": 0.5,
                                        "factor": manifest["gain"] * 0.5}

        def load(path, *arguments, **named):
            self.opened.append(Path(path).parent.name)
            return kept[2](path, *arguments, **named)
        fc.np.load = load
        self.addCleanup(lambda: (setattr(fc.rs, "load_manifest", kept[0]), setattr(fc, "level_of", kept[1]),
                                 setattr(fc.np, "load", kept[2])))

    def test_a_file_of_the_writer_is_a_file_of_the_format_and_holds_what_was_written(self):
        path = self.root / "train_data.safetensors"
        real, imag = fc.create(path, 3, 24)
        rng = np.random.default_rng(1)
        first, second = (rng.standard_normal((3, 24, 14, 4)).astype("<f4") for _ in range(2))
        real[:], imag[:] = first, second
        real.flush()
        imag.flush()
        del real, imag
        found, length = strict_read(path)
        self.assertEqual(sorted(found), [f"{tf.CHANNEL_TENSOR}.imag", f"{tf.CHANNEL_TENSOR}.real"])
        self.assertEqual(length % 8, 0)
        self.assertTrue(np.array_equal(found[f"{tf.CHANNEL_TENSOR}.real"], first))
        self.assertTrue(np.array_equal(found[f"{tf.CHANNEL_TENSOR}.imag"], second))
        again = fc.open_parts(path, 2)
        self.assertTrue(np.array_equal(again[0], first) and np.array_equal(again[1], second))
        self.assertAlmostEqual(fc.mean_power(*again), float((first.astype(np.float64) ** 2
                                                             + second.astype(np.float64) ** 2).mean()), places=9)
        if LIBRARY:   # the reader of the trainer, where the library of the format is installed beside this module
            from safetensors.numpy import load_file
            raw = load_file(str(path))
            self.assertTrue(np.array_equal(raw[f"{tf.CHANNEL_TENSOR}.real"], first))
            self.assertTrue(np.array_equal(raw[f"{tf.CHANNEL_TENSOR}.imag"], second))
        with self.assertRaisesRegex(fc.ChannelsError, "written once"):
            fc.create(path, 3, 24)

    def test_a_file_in_another_order_of_axes_is_refused_by_its_shape(self):
        head = lambda shape, dtype="F32": {f"{tf.CHANNEL_TENSOR}.{part}": {"dtype": dtype, "shape": shape}  # noqa: E731
                                           for part in ("real", "imag")}
        self.assertIsNone(tf.tensor_refusal(head([7, 3276, 14, 4]), 273))
        for shape in ([7, 4, 14, 3276], [7, 14, 3276, 4], [7, 4, 1, 14, 3276], [3276, 14, 4]):
            self.assertIn("the trainer reads [channel][subcarrier][symbol][antenna], [N, 3276, 14, 4] at 273 blocks",
                          tf.tensor_refusal(head(shape), 273))
        self.assertIn("the trainer reads single precision", tf.tensor_refusal(head([7, 3276, 14, 4], "F64"), 273))
        self.assertIn("holds no tensor", tf.tensor_refusal({"H.real": {}}, 273))
        self.assertIn("[N, 24, 14, 4] at 2 blocks", tf.tensor_refusal(head([7, 3276, 14, 4]), 2))
        with self.assertRaisesRegex(fc.ChannelsError, "has the shape"):
            fc.to_trainer(np.zeros((14, 4, 24)))
        self.assertEqual(fc.to_trainer(np.zeros((4, 14, 24))).shape, (24, 14, 4))
        path = self.root / "val_data.safetensors"
        fc.create(path, 2, 24)
        with self.assertRaisesRegex(fc.ChannelsError, "at 273 blocks"):
            fc.open_parts(path, 273)

    def test_the_channels_of_the_room_are_the_training_and_the_validation_entries_in_the_axes_and_the_level_of_the_tap(self):
        set_dir = self.write_set(self.root / "set")
        record = fc.write_site(set_dir, self.protocol, self.root / "site", verify=False)
        self.assertEqual((record["counts"], record["tensor"]["blocks"]), ({"train": 6, "val": 3}, 2))
        self.assertEqual(record["source"]["groups"], {"train": "training", "val": "validation"})
        self.assertEqual([entry["episode_id"] for entry in record["source"]["entries"]["train"]], ["ep-000", "ep-001"])
        # Every channel at the level of its own entry: the grid gain of the entry times the declared scale of 0.5.
        level = record["source"]["level"]
        self.assertEqual((level["by"], level["entries"], level["distinct"]), ("entry", 3, 2))
        self.assertEqual((level["factor"], level["grid_gain"]), ({"min": 1.0, "max": 2.0}, {"min": 2.0, "max": 4.0}))
        self.assertAlmostEqual(level["spread_db"], 20.0 * math.log10(2.0), places=12)
        self.assertEqual(level["by_part"]["val"]["factor"], {"min": 1.0, "max": 1.0})
        self.assertEqual([(entry["grid_gain"], entry["factor"]) for entry in record["source"]["entries"]["train"]],
                         [(2.0, 1.0), (4.0, 2.0)])
        self.assertEqual(record["source"]["entries"]["val"][0]["factor"], 1.0)
        # No entry of the groups held_out and reserve was opened: the reader of an array was asked for three entries.
        self.assertEqual(sorted(set(self.opened)), ["ep-000", "ep-001", "ep-002"])
        real, imag = fc.open_parts(self.root / "site" / "train_data.safetensors", 2)
        first = np.load(set_dir / "episodes" / "ep-000" / fc.CASE_FILE)
        self.assertTrue(np.allclose(real[1] + 1j * imag[1], first[1, :, 0].transpose(2, 1, 0), atol=1e-6))
        stored = np.load(set_dir / "episodes" / "ep-001" / fc.CASE_FILE)
        wanted = 2.0 * stored[2, :, 0].transpose(2, 1, 0)                     # [subcarrier][symbol][antenna], at its level
        self.assertTrue(np.allclose(real[5] + 1j * imag[5], wanted, atol=1e-6))
        self.assertEqual((real[5][7, 3, 2], imag[5][7, 3, 2]), (np.float32(2.0 * stored[2, 2, 0, 3, 7].real),
                                                                np.float32(2.0 * stored[2, 2, 0, 3, 7].imag)))
        self.assertAlmostEqual(record["mean_power"]["train"], fc.mean_power(real, imag), places=12)
        self.assertEqual(record["files"]["train_data.safetensors"]["sha256"],
                         tf.file_sha256(self.root / "site" / "train_data.safetensors"))
        self.assertIn("num_prb: 2", (self.root / "site" / fc.CONFIG_FILE).read_text())
        self.assertEqual(json.loads((self.root / "site" / fc.RECORD_FILE).read_text()), record)
        with self.assertRaisesRegex(fc.ChannelsError, "written once"):
            fc.write_site(set_dir, self.protocol, self.root / "site", verify=False)
        # The channel that the level check of the quick check forms of one opportunity is the channel of the body.
        values, level = fc.stored_at_level(set_dir, "episodes/ep-001", "b", 2)
        self.assertTrue(np.allclose(values, wanted, atol=1e-6))
        self.assertTrue(np.array_equal(values.real.astype("<f4"), np.asarray(real[5])))
        self.assertEqual((level["factor"], level["snr_db"], level["episode_id"]), (2.0, 20.0, "ep-001"))
        # The noise that the entry holds on a resource element of its grid, from its gain and its sigma.
        self.assertAlmostEqual(level["noise_power"], 0.01, places=12)

    def test_the_levels_of_every_entry_of_a_set_are_formed_from_its_manifests_and_open_no_array(self):
        set_dir = self.write_set(self.root / "set")
        found = fc.site_levels(set_dir, self.protocol)
        self.assertEqual((found["set"], found["counts"]), ("unit_set", {"train": 2, "val": 1}))
        self.assertEqual((found["level"]["entries"], found["level"]["distinct"], found["level"]["factor"]),
                         (3, 2, {"min": 1.0, "max": 2.0}))
        self.assertEqual(found["by_part"]["train"]["distinct"], 2)
        self.assertEqual(self.opened, [])                                   # no array, and no entry of another group
        self.assertFalse((self.root / "site").exists())
        self.assertEqual(fc.site_levels(set_dir, self.protocol, limit=1)["level"]["distinct"], 1)

    def test_the_noise_power_of_a_grid_is_read_from_the_gain_and_the_sigma_of_its_entry_and_held_to_its_level(self):
        level = {"grid_gain": 2.0}
        entry = {"episode_id": "ep-009", "noise": {"snr_db": 10.0, "sigma": math.sqrt(0.1) / 2.0}}
        self.assertAlmostEqual(fc.grid_noise_power(entry, level), 0.1, places=12)
        # A level that the entry does not name is not held against anything: the two recorded numbers are the noise.
        self.assertAlmostEqual(fc.grid_noise_power({"episode_id": "ep-009", "noise": {"sigma": 0.25}}, level), 0.25)
        for noise in ({"snr_db": 10.0}, {"snr_db": 10.0, "sigma": 0.0}, {"snr_db": 10.0, "sigma": True}, None):
            with self.assertRaisesRegex(fc.ChannelsError, "ep-009 records no noise.sigma above zero"):
                fc.grid_noise_power({"episode_id": "ep-009", "noise": noise}, level)
        # A sigma that is not that of the named level under the gain of the entry: 13 dB where the entry says 10.
        with self.assertRaisesRegex(fc.ChannelsError, "names the noise level 10 dB.*hold 13.0103 dB"):
            fc.grid_noise_power(dict(entry, noise={"snr_db": 10.0, "sigma": math.sqrt(0.05) / 2.0}), level)

    def test_channels_of_the_groups_held_out_and_reserve_are_refused_before_a_file_is_opened(self):
        set_dir = self.write_set(self.root / "set")
        manifest = json.loads((set_dir / "manifest.json").read_text())
        for group in ("held_out", "reserve", "elsewhere"):
            with self.assertRaisesRegex(fc.ChannelsError, f"holds an entry of the group {group}.*and of no other"):
                fc.rows_of(manifest, group, self.protocol)
        self.assertEqual(self.opened, [])
        self.assertEqual(len(fc.rows_of(manifest, "training", self.protocol)), 2)
        self.assertIn("entry of the group held_out", tf.groups_refusal(["training", "held_out"]))
        self.assertIn("entry of the group reserve", tf.groups_refusal(["reserve"]))
        self.assertIsNone(tf.groups_refusal(["training", "validation"]))

    def test_a_record_of_channels_with_an_entry_of_another_group_or_the_groups_exchanged_is_refused(self):
        set_dir = self.write_set(self.root / "set")
        record = fc.write_site(set_dir, self.protocol, self.root / "site", verify=False)
        self.assertIs(tf.check_channels(record), record)
        other = copy.deepcopy(record)
        other["source"]["entries"]["train"][0]["group"] = "held_out"
        with self.assertRaisesRegex(tf.FilterRecordError, "holds an entry of the group held_out"):
            tf.check_channels(other)
        other = copy.deepcopy(record)
        other["source"]["groups"] = {"train": "validation", "val": "training"}
        with self.assertRaisesRegex(tf.FilterRecordError, "the training file holds training entries"):
            tf.check_channels(other)
        other = copy.deepcopy(record)
        other["source"]["groups"]["val"] = "reserve"
        with self.assertRaisesRegex(tf.FilterRecordError, "holds an entry of the group reserve"):
            tf.check_channels(other)
        other = copy.deepcopy(record)
        del other["files"]["val_data.safetensors"]
        with self.assertRaisesRegex(tf.FilterRecordError, "names its files by hash"):
            tf.check_channels(other)

    def test_an_entry_without_a_level_or_on_another_grid_is_refused_before_a_byte_is_written(self):
        set_dir = self.write_set(self.root / "set")
        path = set_dir / "episodes" / "ep-001" / "manifest.json"
        kept = path.read_text()
        for change, said in ((lambda entry: entry.pop("gain"), "the entry ep-001 of episodes/ep-001 gives no level"),
                             (lambda entry: entry.update(gain=0.0), "the entry ep-001 of episodes/ep-001 gives no level"),
                             (lambda entry: entry.update(gain=float("inf")), "gives no level at which the tap presents it")):
            entry = json.loads(kept)
            change(entry)
            path.write_text(json.dumps(entry) + "\n")
            with self.assertRaisesRegex(fc.ChannelsError, said):
                fc.write_site(set_dir, self.protocol, self.root / "site", verify=False)
            with self.assertRaisesRegex(fc.ChannelsError, said):
                fc.site_levels(set_dir, self.protocol)
            # Nothing was left behind: the job that is started again finds no directory of an interrupted attempt.
            self.assertFalse((self.root / "site").exists())
            self.assertFalse((self.root / "site.partial").exists())
        path.write_text(kept)
        stored = np.load(set_dir / "episodes" / "ep-001" / fc.CASE_FILE)
        np.save(set_dir / "episodes" / "ep-001" / fc.CASE_FILE, stored[..., :12])
        with self.assertRaisesRegex(fc.ChannelsError, r"the entries of the group training hold \[12, 24\] subcarriers"):
            fc.write_site(set_dir, self.protocol, self.root / "site", verify=False)
        self.assertFalse((self.root / "site.partial").exists())

    def test_what_an_attempt_that_did_not_end_left_is_removed_by_the_next_one_and_by_the_one_that_fails(self):
        set_dir = self.write_set(self.root / "set")
        # An attempt that was killed: a directory beside the place of the body, with a part of a file and no record.
        left = self.root / "site.partial"
        left.mkdir()
        (left / "train_data.safetensors").write_bytes(b"x" * 1000)
        said = []
        record = fc.write_site(set_dir, self.protocol, self.root / "site", verify=False, progress=said.append)
        self.assertEqual(said, ["site.partial held 1000 bytes of an attempt that did not end, with no record: removed, "
                                "and the body is written again"])
        self.assertFalse(left.exists())
        self.assertEqual(json.loads((self.root / "site" / fc.RECORD_FILE).read_text()), record)
        self.assertEqual(record["counts"], {"train": 6, "val": 3})
        # An attempt that fails while it writes: nothing is left for the next one to ask about, and the fault is told.
        kept = fc.mean_power

        def fault(real, imag):
            raise OSError("no space left on device")
        fc.mean_power = fault
        self.addCleanup(lambda: setattr(fc, "mean_power", kept))
        with self.assertRaisesRegex(OSError, "no space left on device"):
            fc.write_site(set_dir, self.protocol, self.root / "again", verify=False)
        self.assertFalse((self.root / "again.partial").exists())
        self.assertFalse((self.root / "again").exists())
        fc.mean_power = kept
        self.assertEqual(fc.write_site(set_dir, self.protocol, self.root / "again", verify=False)["counts"], record["counts"])
        # A body that is whole is written once, and nothing removes it.
        with self.assertRaisesRegex(fc.ChannelsError, "written once"):
            fc.write_site(set_dir, self.protocol, self.root / "site", verify=False)
        self.assertTrue((self.root / "site" / fc.RECORD_FILE).is_file())

    def test_a_record_of_channels_of_a_set_names_the_level_of_each_entry_inside_those_of_the_body(self):
        set_dir = self.write_set(self.root / "set")
        record = fc.write_site(set_dir, self.protocol, self.root / "site", verify=False)
        for change, said in (
                (lambda source: source.update(level={"factor": 1.0, "grid_gain": 2.0}), "that of each entry"),
                (lambda source: source["level"].update(by="set"), "that of each entry"),
                (lambda source: source["level"].update(factor={"min": 2.0, "max": 1.0}), "the smallest and the largest"),
                (lambda source: source["entries"]["train"][1].update(factor=3.0), "the entry ep-001 of a body"),
                (lambda source: source["entries"]["val"][0].pop("factor"), "the entry ep-002 of a body")):
            other = copy.deepcopy(record)
            change(other["source"])
            with self.assertRaisesRegex(tf.FilterRecordError, said):
                tf.check_channels(other)


if __name__ == "__main__":
    unittest.main()
