"""The addendum to protocol W version 1: its frozen record, its rows and what it states (implementation index I-20).

The last step of the review addendum of the workshop paper (docs/dev/DEVELOPMENT_PEER_REVIEW.md),
selector study_metrics. Two learned stages of another party were built by I-18 and I-19 on
validation entries: the trained channel filter of the pinned Aerial Framework and the learned
clutter suppressor of the pinned Aerial ISAC SDK. This step freezes what they are, reads the
held-out entries once and reduces them. scripts/ws_addendum.py freezes and collects,
scripts/ws_addendum_reduce.py reduces, and this module holds what both decide without a file,
a process or a clock:

  ws-addendum-study/v1     the declared study of the step: what is compared and by which rule,
                           and what the validation rows led the owner to expect, each with the
                           criterion that a held-out row is read against. It is written before
                           the freeze and bound by it, so that no criterion follows a result
  ws-addendum/v1           experiments/infocom_ws/addendum/addendum.json: the seal of version 1
                           that it stands behind, the decision on the grading group, the cells
                           and the lists by hash, every trained configuration, checkpoint, set,
                           profile and study of the two steps by hash, the frozen operating
                           points, the comparisons, the blocked cells, the hashes of the tools
                           and a seal of its own. Frozen once, before a held-out entry is read
  baseline-row/v1          a row of F15 on held-out entries, formed here from the decisions of
                           the unit and held to the checker of I-19. Its operating point is the
                           one that was frozen on validation negatives: nothing is searched
  ws-addendum-findings/v1  every frozen comparison, null and adverse beside the others, with
                           its interval, and every expectation of the study with its verdict:
                           confirmed, refined, not confirmed or not measured

Nothing here is a claim that a learned stage is better or worse: each is a stage of another
party, run as released, and what is stated is what it does to the rows that the paper holds.
Every record of this module carries the label addendum. Standard library only. ASCII only.
"""

import copy
import hashlib
import json
import math
import re

from . import reduction as rd
from . import srs_baseline as sb
from . import srs_suppressor as sp
from . import trained_filter as tf
from . import workshop as ws

INDEX, SELECTOR, LABEL = "I-20", "study_metrics", "addendum"
TICKETS = ("S9.1", "S9.4", "S9.2", "S9.3")
STUDY_SCHEMA = "ws-addendum-study/v1"
RECORD_SCHEMA = "ws-addendum/v1"
UNIT_SCHEMA = "ws-addendum-unit/v1"
PROBE_SCHEMA = "suppressor-map-probe/v1"
METRICS_SCHEMA = "ws-addendum-metrics/v1"
FINDINGS_SCHEMA = "ws-addendum-findings/v1"
NOTES_SCHEMA = "ws-addendum-notes/v1"
ARCHIVES_SCHEMA = "ws-addendum-archives/v1"
MAP_SCHEMA = "ws-addendum-map/v1"
SEAL_OF_VERSION_1 = "bbea9c4d8c3cad00"
STEPS = ("I-18", "I-19")
UNITS = {"I-18": "framework-tukey-100", "I-19": "neuralmti-100"}
GROUP = "held_out"
POINT_GROUP = "validation"
# The two operating points at which a filter is read. No pair mixes them.
POINTS = ("version_1", "own_point")
VERDICTS = ("confirmed", "refined", "not confirmed", "not measured")
KINDS = ("radio_comparable", "cost", "sensing_after_recalibration", "recipes_consistent", "threshold_sensitivity",
         "suppressor_null", "classical_competitive", "path_before_geometry", "detector_window", "map_separability",
         "classical_under_drift")
# What a probe of the map behind the network can say of one interval, in the order in which each is asked.
PROBE_READINGS = ("no_numbers", "blank", "above_the_threshold", "outside_the_evaluated_band", "below_the_threshold")
STUDY_FIELDS = ("schema", "index", "selector", "label", "tickets", "decided", "records", "protocol", "grading_group",
                "steps", "lists", "filter", "suppressor", "decision", "expectations", "question", "archives", "tools",
                "not_in", "readings", "note")
RECORD_FIELDS = ("schema", "index", "label", "protocol", "protocol_seal", "grading_group", "study", "steps", "accepted",
                 "cells", "lists", "filter", "suppressor", "comparisons", "decision", "blocked", "probe", "tools",
                 "not_in", "frozen_by", "frozen_utc", "commit", "seal")
HEX = re.compile(r"^[0-9a-f]{64}$")


class AddendumRecordError(ValueError):
    """A record of the addendum is refused. The message says why, with the rule."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _text(value):
    return isinstance(value, str) and bool(value) and value.isascii()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _fields(value, fields, name):
    if not isinstance(value, dict) or sorted(value) != sorted(fields):
        found = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise AddendumRecordError(f"{name} holds the fields {', '.join(sorted(fields))}; found {found}")
    return value


# ---------------------------------------------------------------- the declared study
def check_study(study):
    """Check a ws-addendum-study/v1 record and return it. Every refusal is made before anything is frozen."""
    _fields(study, STUDY_FIELDS, "the study of the addendum")
    if study["schema"] != STUDY_SCHEMA or study["index"] != INDEX or study["selector"] != SELECTOR \
            or study["label"] != LABEL or list(study["tickets"]) != list(TICKETS):
        raise AddendumRecordError(f"the study is no {STUDY_SCHEMA} record of {INDEX}, selector {SELECTOR}, under the "
                                  f"label {LABEL}")
    protocol = _fields(study["protocol"], ("protocol", "version", "seal_16"), "protocol")
    if protocol["protocol"] != ws.PROTOCOL_NAME or protocol["version"] != 1 or protocol["seal_16"] != SEAL_OF_VERSION_1:
        raise AddendumRecordError(f"the addendum stands behind protocol {ws.PROTOCOL_NAME} version 1, whose seal begins "
                                  f"{SEAL_OF_VERSION_1}: it changes no field of the protocol (rule 1 of the plan)")
    group = _fields(study["grading_group"], ("group", "decided", "reason"), "grading_group")
    if group["group"] != GROUP or not _text(group["decided"]) or not _text(group["reason"]):
        raise AddendumRecordError(f"the addendum is graded on the group {GROUP}, by the decision of 2026-12-16, and the "
                                  "study says so with its day and its reason: the group reserve is read by no run")
    steps = study["steps"]
    if not isinstance(steps, dict) or sorted(steps) != sorted(STEPS):
        raise AddendumRecordError("steps names the two steps of stage R1, " + " and ".join(STEPS))
    for index, step in steps.items():
        _fields(step, ("study", "cells", "kept", "record", "unit", "gate"), f"the step {index}")
        if any(not _text(step[key]) for key in step) or step["unit"] != UNITS[index]:
            raise AddendumRecordError(f"the step {index} names its study, its cells, its kept job with the record that "
                                      f"proves it, its gate and its unit, {UNITS[index]}")
    if not _text(study["lists"]):
        raise AddendumRecordError("lists names the lists of the addendum")
    held = _fields(study["filter"], ("cell", "short", "default", "version_1", "artifacts", "points", "parity", "radio",
                                    "mirror"), "filter")
    if held["default"] not in held["version_1"]["filters"] or list(held["artifacts"]) != list(POINTS):
        raise AddendumRecordError("filter names the default filter of the pin among the three of version 1, and the "
                                  "frozen artifact that is read at each of the two points, " + " and ".join(POINTS))
    for name, artifact in held["artifacts"].items():
        _fields(artifact, ("trained_on", "arm", "what"), f"filter.artifacts.{name}")
        if artifact["trained_on"] not in ws.AXES["stage"] or artifact["arm"] not in ("o2", "o3") \
                or not _text(artifact["what"]):
            raise AddendumRecordError(f"filter.artifacts.{name} names the stage that its frozen artifact was fitted on, "
                                      "the arm of the second receiver that it reads and what it is")
    points = _fields(held["points"], ("group", "target", "rule"), "filter.points")
    if points["group"] != POINT_GROUP or not _number(points["target"]) or not 0 < points["target"] < 1:
        raise AddendumRecordError(f"a point of a filter of its own is frozen on {POINT_GROUP} negatives at the target of "
                                  "the study (rule 3 of the plan)")
    decision = _fields(study["decision"], ("rule", "resampling", "fits", "pairs"), "decision")
    if decision["resampling"] != "protocol" or any(not _text(decision[key]) for key in ("rule", "fits", "pairs")):
        raise AddendumRecordError("decision states the rule of the protocol, its resampling, the rule of two fits and "
                                  "how a pair of the released chain is read")
    seen = set()
    if not isinstance(study["expectations"], list) or not study["expectations"]:
        raise AddendumRecordError("the study lists what the validation rows led to expect, each with its criterion")
    for item in study["expectations"]:
        _fields(item, ("id", "kind", "statement", "preliminary", "criterion"), "an expectation")
        if not ws.NAME.match(str(item["id"])) or item["id"] in seen or item["kind"] not in KINDS \
                or not _text(item["statement"]) or not isinstance(item["preliminary"], dict) \
                or not isinstance(item["criterion"], dict) or not _text(item["criterion"].get("said")):
            raise AddendumRecordError("an expectation has a name of its own, a kind of " + ", ".join(KINDS) + ", its "
                                      "statement, the validation figures that it was read from and the criterion that "
                                      "a held-out row is held to, in words and in numbers")
        seen.add(item["id"])
    if sorted(item["kind"] for item in study["expectations"]) != sorted(KINDS):
        raise AddendumRecordError("the study holds one expectation of each kind: " + ", ".join(KINDS))
    question = _fields(study["question"], ("statement", "axes", "starting_points", "carried", "left_to"), "question")
    if not _text(question["statement"]) or not isinstance(question["axes"], list) or len(question["axes"]) < 2:
        raise AddendumRecordError("question states what the addendum hands to the longer study, with its axes")
    points = question["starting_points"]
    if not isinstance(points, list) or not points \
            or any(not isinstance(item, dict) or sorted(item) != ["axis", "from", "what"] or item["axis"] not in question["axes"]
                   or item["from"] not in seen or not _text(item["what"]) for item in points) \
            or {item["axis"] for item in points} != set(question["axes"]):
        raise AddendumRecordError("question names a starting point on each of its axes, each with the expectation of "
                                  "this study that it is read from: the question is asked from what was measured")
    archives = _fields(study["archives"], ("limit_bytes", "records", "roots", "set", "set_id", "never"), "archives")
    if type(archives["limit_bytes"]) is not int or archives["limit_bytes"] <= 0 or not isinstance(archives["never"], list):
        raise AddendumRecordError("archives states the largest size of one archive, as the owner stated it, and what is "
                                  "in no archive")
    names = [item.get("archive") if isinstance(item, dict) else None for item in archives["roots"] or [None]]
    if any(not isinstance(item, dict) or sorted(item) != ["archive", "path", "what"] or not ws.NAME.match(str(item["archive"]))
           or not _text(item["path"]) or item["path"].startswith("/") or ".." in item["path"] for item in archives["roots"]) \
            or len(set(names)) != len(names) or not _text(archives["set_id"]):
        raise AddendumRecordError("archives names every directory of the records of the addendum with the archive that "
                                  "it goes into, by a path below the tree, and the set that is packed whole")
    if not isinstance(study["tools"], list) or not study["tools"] or any(not _text(name) for name in study["tools"]):
        raise AddendumRecordError("tools names the files of this step, which the freeze holds by hash")
    return study


def entry_of_cell(cell_id):
    """The entry of the adapter that the identifier of a cell of the trained filter ends with, or None."""
    for name, short in sorted(tf.ENTRY_SHORT.items(), key=lambda pair: -len(pair[1])):
        if cell_id.endswith("-" + short):
            return name
    return None


# ---------------------------------------------------------------- the comparisons, frozen before a held-out read
def comparisons_of(study, entries, suppressor_points):
    """The comparisons of the addendum as the plan states them, for the entries that have a row.

    entries maps an entry of the trained filter to (recipe, fit). suppressor_points is the frozen
    record of the points of I-19. A comparison whose arm has no point is frozen as blocked with
    what the run showed, and the pair as shipped stands beside it. Nothing is ranked between the
    two receivers.
    """
    held, short = study["filter"], study["filter"]["short"]
    default = tf_short(held["default"], held)
    made = []
    for name in entries:
        mine = f"f9-{short}-framework-o3-{tf.ENTRY_SHORT[name]}"
        made.append({"id": f"c1-{tf.ENTRY_SHORT[name]}", "kind": 1, "family": "F9", "row": mine,
                     "control": f"f9-{short}-deepsig-o3", "varies": ["host"], "point": "version_1", "entry": name,
                     "state": "planned", "reason": None, "fitted": ["cnn", "filter"],
                     "what": "a trained configuration against DeepSig-OCUDU, as the three rows of the Framework are in "
                             "version 1: the host is the factor, and nothing is ranked"})
        for point in POINTS:
            made.append({"id": f"c2-{tf.ENTRY_SHORT[name]}-{point}", "kind": 2, "family": "F9", "row": mine,
                         "control": f"f9-{short}-framework-o3-{default}", "varies": ["channel_filter"], "point": point,
                         "entry": name, "state": "planned", "reason": None, "fitted": ["cnn", "filter"],
                         "what": "a trained configuration against the default filter of the pin on the same windows: "
                                 "the channel filter is the one factor"})
    by_fit = {}
    for name, (recipe, fit) in entries.items():
        by_fit.setdefault(fit, {})[recipe] = name
    for fit, recipes in sorted(by_fit.items()):
        if sorted(recipes) != sorted(tf.RECIPES):
            continue
        for point in POINTS:
            made.append({"id": f"c3-{fit}-{point}", "kind": 3, "family": "F9",
                         "row": f"f9-{short}-framework-o3-{tf.ENTRY_SHORT[recipes['site']]}",
                         "control": f"f9-{short}-framework-o3-{tf.ENTRY_SHORT[recipes['package']]}",
                         "varies": ["channels_of_the_fit"], "point": point, "entry": recipes["site"],
                         "state": "planned", "reason": None, "fitted": ["cnn", "filter"],
                         "what": "the configuration of the room against that of the package, under one seed of a fit: "
                                 "the channels of the fit are the one factor"})
    cell = sp.row_id
    for kind, condition in ((4, "rx_drift"), (5, "as_estimated")):
        for point in ("at_point", "as_shipped"):
            first, second = (cell(study["suppressor"]["short"], arm, condition, point) for arm in (sp.ARMS[1], sp.BASE_ARM))
            state, reason = "planned", None
            if point == "at_point":
                blocked = [arm for arm in sp.ARMS if suppressor_points["conditions"][condition][arm]["state"] != "decided"]
                if blocked:
                    state = "blocked"
                    reason = (f"the arm {blocked[0]} holds no operating point under {condition}: "
                              + str(suppressor_points["conditions"][condition][blocked[0]]["reason"]))
            made.append({"id": f"c{kind}-{sp.CONDITION_SHORT[condition]}-{sp.POINT_SHORT[point]}", "kind": kind,
                         "family": sp.FAMILY, "row": first, "control": second, "varies": ["suppressor"], "point": point,
                         "entry": None, "state": state, "reason": reason, "fitted": [],
                         "what": f"the released chain with the checkpoint against the same chain without it under "
                                 f"{condition}, " + ("each at the value of cfar.pfa that was frozen for it on the "
                                                      "validation negatives of that condition" if point == "at_point"
                                                      else "as the pin ships its detection file")})
    if len({item["id"] for item in made}) != len(made):
        raise AddendumRecordError("two comparisons of the addendum share an identifier")
    return made


def tf_short(name, held):
    """The short name of a filter in the identifier of a cell: that of version 1, or that of an entry."""
    return held["version_1"]["filters"].get(name) or tf.ENTRY_SHORT[name]


# ---------------------------------------------------------------- the frozen record
def freeze_refusal(frozen, lines, jobs):
    """Why a freeze is refused, or None. A freeze behind a held-out read is refused: nothing enters behind it."""
    if frozen:
        return ("the addendum is frozen already: its record is written once, and what did not exist at the freeze is "
                "out of the addendum")
    if lines or jobs:
        return (f"a unit of the addendum was started before the freeze: {lines} line(s) of its campaign"
                + (f" and the job directory {jobs[0]}" if jobs else "") + ". A held-out entry of the addendum is read "
                "only behind the frozen record, and a freeze behind a held-out read is refused (rule 3 of the plan)")
    return None


def record_of(body, by, utc, commit):
    """The ws-addendum/v1 record with its seal over everything else. Checked before it is returned."""
    if not _text(by) or not by.strip():
        raise AddendumRecordError("a freeze names who froze the addendum, in ASCII: freeze --by NAME")
    made = dict(body, schema=RECORD_SCHEMA, index=INDEX, label=LABEL, frozen_by=by.strip(), frozen_utc=utc, commit=commit)
    made.pop("seal", None)
    made["seal"] = {"sha256": sha256_of(made), "of": "every other field of this record, as canonical JSON",
                    "stands_behind": made["protocol_seal"]}
    return check_record(made)


def check_record(record):
    """Check a ws-addendum/v1 record and return it. A record whose seal is not the one it names is no freeze."""
    _fields(record, RECORD_FIELDS, "the record of the addendum")
    seal = (record.get("seal") or {}).get("sha256")
    body = {key: value for key, value in record.items() if key != "seal"}
    if record["schema"] != RECORD_SCHEMA or record["index"] != INDEX or record["label"] != LABEL or seal != sha256_of(body):
        raise AddendumRecordError(f"the record is no {RECORD_SCHEMA} record of {INDEX} under the label {LABEL} with the "
                                  "seal that it names")
    if not HEX.match(str(record["protocol_seal"])) or not record["protocol_seal"].startswith(SEAL_OF_VERSION_1):
        raise AddendumRecordError(f"the record stands behind the seal {str(record['protocol_seal'])[:16]}, and not behind "
                                  f"that of version 1, {SEAL_OF_VERSION_1}")
    if record["grading_group"].get("group") != GROUP:
        raise AddendumRecordError(f"the addendum is graded on the group {GROUP}")
    if list(record["steps"]) != list(STEPS) or sorted(record["accepted"]) != sorted(STEPS):
        raise AddendumRecordError("the addendum is frozen behind both steps of stage R1, each with the run that accepted it")
    for index in STEPS:
        if not HEX.match(str(record["cells"][index]["sha256"])):
            raise AddendumRecordError(f"the record holds the cells of {index} by hash")
    try:
        for name, entry in record["filter"]["entries"].items():
            if name not in tf.ENTRY_NAMES or sorted(entry["model"]) != sorted(tf.MODEL_FILES) \
                    or any(not HEX.match(str(value)) for value in entry["model"].values()):
                raise AddendumRecordError(f"the entry {name} is named by the hashes of the two files of its model")
            for seed, point in record["filter"]["points"][name].items():
                tf.check_point(point, name)
        for name, seeds in record["filter"]["points_of_version_1"].items():
            for seed, point in seeds.items():
                tf.check_point(point, name)
        points = record["suppressor"]["points"]
        for condition in sp.CONDITIONS:
            for arm in sp.ARMS:
                item = points["conditions"][condition][arm]
                if item["state"] not in sp.STATES or (item["state"] == "decided" and not _text(item["pfa"])):
                    raise AddendumRecordError(f"the point of {arm} under {condition} is decided with its value of "
                                              "cfar.pfa, or blocked with its reason")
        if not HEX.match(str(points["sha256"])) or not HEX.match(str(record["suppressor"]["checkpoint"]["sha256"])):
            raise AddendumRecordError("the record names the frozen points and the checkpoint of the suppressor by hash")
    except tf.FilterRecordError as error:
        raise AddendumRecordError(f"a frozen point of the record is refused: {error}") from None
    except (KeyError, TypeError) as error:
        raise AddendumRecordError(f"the record of the addendum is incomplete: {error!r}") from None
    ids = [item["id"] for item in record["comparisons"]]
    if len(set(ids)) != len(ids) or not ids:
        raise AddendumRecordError("the record freezes its comparisons, each with an identifier of its own")
    for item in record["comparisons"]:
        if item["state"] not in ("planned", "blocked") or (item["state"] == "blocked") != _text(item.get("reason")) \
                or item["point"] not in POINTS + sp.POINTS:
            raise AddendumRecordError(f"the comparison {item['id']} is planned, or blocked with what a run showed, at one "
                                      "operating point")
    if not isinstance(record["tools"], dict) or any(not HEX.match(str(value)) for value in record["tools"].values()):
        raise AddendumRecordError("the record holds the tools of this document by hash")
    return record


def frozen_threshold(record, name, seed):
    """The frozen point of a filter of its own for one seed of the frozen artifact: (logit, the point). A row of the
    addendum that names another threshold is refused by threshold_refusal."""
    held = record["filter"]["points"].get(name) or record["filter"]["points_of_version_1"].get(name)
    if held is None or seed not in held:
        raise AddendumRecordError(f"the record of the addendum freezes no point of {name} for {seed}: a row is read at "
                                  "a threshold that version 1 froze or that was frozen on validation negatives before "
                                  "the freeze, and at no other (rule 3 of the plan)")
    return float(held[seed]["threshold"]["logit"]), held[seed]


def threshold_refusal(row, record):
    """Why a row of a filter at a point of its own is refused, or None: it names the frozen threshold of its filter."""
    try:
        frozen, _ = frozen_threshold(record, row["channel_filter"], row["seed"])
    except AddendumRecordError as error:
        return str(error)
    if row["point"] != "own_point":
        return None
    if float(row["threshold"]) != frozen:
        return (f"the row of {row['channel_filter']} for {row['seed']} names the threshold {row['threshold']!r}, and the "
                f"record of the addendum froze {frozen!r}: nothing is thresholded behind the freeze")
    return None


def mixed_points(first, second):
    """Why two rows are no pair, or None: no pair mixes a row at the thresholds of version 1 with one at a point of
    its own."""
    if first["point"] != second["point"]:
        return (f"the rows {first['id']} and {second['id']} are read at {first['point']} and at {second['point']}: no "
                "pair mixes the thresholds of version 1 with a point of a filter of its own")
    return None


# ---------------------------------------------------------------- decisions of a comparison of filters
def fits_spread(first, second):
    """The spread of two fits of one recipe on a share: the largest difference over the seeds of the frozen chain.

    first and second are the rows of the two fits, seed by seed. None where one fit was made.
    """
    if not first or not second or len(first) != len(second):
        return None
    values = [abs(one["detected"] / one["target_present"] - two["detected"] / two["target_present"])
              for one, two in zip(first, second) if one["target_present"] and two["target_present"]]
    return max(values) if values else None


def claim_with_fits(found, differences, spread_of_fits, fits):
    """The decision of a comparison of two filters under the rule of two fits (rule 15 of the study).

    found is the decision of the protocol on the pair, as the reduction of version 1 forms it. A
    difference of two filters is the difference of a fitted component, so it is claimed only
    where it is also larger than the spread of two fits of its recipe, in every seed, and is
    stated without a claim where one fit was made.
    """
    made = dict(found, fits=fits, spread_of_two_fits=spread_of_fits)
    if found.get("decision") != "difference":
        return made
    if spread_of_fits is None:
        return dict(made, decision="stated, one fit",
                    why="one fit of this recipe has a row: the difference is stated and not claimed")
    if spread_of_fits <= 0 or any(abs(value) <= spread_of_fits for value in differences):
        return dict(made, decision="none",
                    why="not larger than the spread of two fits of its recipe in every seed of the frozen chain: a "
                        "difference of two filters is that of one fit")
    return dict(made, why=str(found.get("why")) + "; and larger than the spread of two fits of its recipe in every seed")


# ---------------------------------------------------------------- the rows of F15 on held-out entries
def tallies_of(decisions):
    """The decided intervals of one arm by entry: {entry: [detected, target-present, alerts, target-absent]}.

    An interval that the SDK skipped stays in its denominator and decides nothing. A decision on
    an interval that fills the history of the stage is in no count.
    """
    made = {}
    for item in decisions:
        if not item["decided"]:
            continue
        tally = made.setdefault(item["episode_id"], [0, 0, 0, 0])
        tally[1 if item["label"] else 3] += 1
        if item["eligible"] and item["alert"]:
            tally[0 if item["label"] else 2] += 1
    return made


def checker_view(row):
    """A held-out row as the checker of I-19 reads one.

    That checker holds the alerts of a row against the count that the rule of its point allowed,
    and the rule is a statement about validation negatives. On held-out negatives the count of
    alerts is a measurement and no condition: a frozen point is never searched again because a
    held-out count passed it. The view caps the alerts at the allowed count; the row keeps its
    own, and made_of.alerts_beyond_the_rule says by how many.
    """
    view = copy.deepcopy(row)
    if view["state"] == "decided" and view["group"] == GROUP:
        absent, allowed = view["detection"]["target_absent"], view["operating_point"]["allowed"]
        if view["operating_point"]["met"] and absent["alerts"] > allowed:
            absent["quiet"] += absent["alerts"] - allowed
            absent["alerts"] = allowed
    return view


def check_row(row, cell=None):
    """A row of F15 of the addendum under the checker of I-19, and held to the frozen statement of its point."""
    sp.check_row(checker_view(row), cell)
    if row["group"] != GROUP or row["graded"] is not False:
        raise AddendumRecordError(f"the row {row['id']} is a row of the group {GROUP} under the label {LABEL}: a row of "
                                  "the addendum is stated, and its family grades no claim of version 1")
    if row["state"] == "decided" and row["operating_point"].get("frozen_on") != POINT_GROUP:
        raise AddendumRecordError(f"the row {row['id']} does not say that its operating point was frozen on "
                                  f"{POINT_GROUP} negatives: nothing is searched on a held-out entry")
    return row


def check_pair(first, second):
    """A pair of two held-out rows of the released chain under the pair checker of I-19."""
    return sp.check_pair(checker_view(first), checker_view(second))


def suppressor_rows(facts, decisions_of):
    """The rows of F15 on the held-out entries, the pairs and the refusals: (rows, pairs, not paired).

    facts holds what the unit left and what the freeze holds: the study of I-19, the cell, the
    set, the cadence, the search region, the records shipped, detect, oracle, export and traces
    of the unit with their hashes, the frozen points, the checkpoint, and the validation rows of
    record by identifier. A row has the fields of baseline-row/v1. Its operating point is the
    statement of its validation row: the group validation, the negatives, the alerts allowed
    and whether the rule was met there. decisions_of(file) returns the decision lines of a row.
    """
    study, points, found, shipped = facts["study"], facts["points"], facts["detect"], facts["shipped"]
    cadence, record, floor, traces = facts["cadence"], facts["checkpoint"], facts["oracle"], facts["traces"]
    kept = facts["validation_rows"]
    period_ms = facts["occasion_period_ns"] / 1e6
    interval = {"occasions": cadence["interval_occasions"], "step_occasions": cadence["step_occasions"],
                "snapshot_interval_s": cadence["snapshot_interval_s"], "intervals_per_member": cadence["intervals"],
                "decided_per_member": cadence["decided"], "period_ms": period_ms,
                "duration_ms": cadence["interval_occasions"] * period_ms}
    acquisition = {"window_ms": interval["duration_ms"], "occasions": interval["occasions"],
                   "windows_per_member": cadence["decided"],
                   "what": "from the first occasion of a decided interval to its last, by the period of the resource; the "
                           f"stage of the checkpoint holds the {len(cadence['history_intervals'])} intervals before it"}
    held = {"early_access": True, "trained_on": record["trained_on"], "sha256": record["weights"]["sha256"],
            "revision": record["weights"]["revision"], "file": record["weights"]["file"]}
    reads = ("the stored grid of the SRS symbol in an E3 trace, in half precision at the one scale of the cell, each "
             "member a UE of its own; the SDK despreads it with its own pilot")

    def base(identifier, role, chain, arm, stage, said, state, reason, rule, detection, by, made, acquired, cells=()):
        return check_row({
            "schema": sp.ROW_SCHEMA, "id": identifier, "role": role, "family": sp.FAMILY, "cells": list(cells),
            "cell": facts["cell"], "set": facts["set"], "group": GROUP, "chain": chain, "arm": arm, "stage": stage,
            "reads": said, "state": state, "reason": reason, "interval": interval, "search_region": facts["region"],
            "antennas": facts["antennas"], "occasions": facts["export"]["occasions"], "operating_point": rule,
            "detection": detection, "by_condition": by, "acquisition": acquired,
            "baseline_record_sha256": points["sha256"] if chain == sp.CHAIN_SDK else None, "made_of": made,
            "label": LABEL, "graded": False}, facts["cell"])

    def rule_of(identifier, tally):
        """The operating point of a held-out row: the statement of its validation row, and nothing of this group."""
        before = kept.get(identifier)
        if before is None or before["state"] != "decided":
            raise AddendumRecordError(f"the validation rows of record hold no decided row {identifier}: a held-out row "
                                      "is read at the point of its validation row and at no other")
        rule = dict(before["operating_point"], frozen_on=POINT_GROUP, frozen_in=points["sha256"],
                    of_the_validation_row=identifier)
        beyond = max(0, tally["alerts"] - rule["allowed"]) if rule["met"] else 0
        return rule, {"alerts_beyond_the_rule": beyond,
                      "validation": {"detection": before["detection"], "group": before["group"]}}

    def made_of(condition, arm, point, entry, stage, more=None):
        trace = traces["traces"][condition]
        drift = trace["negatives"]["impairments"]
        made = {"suppressor": arm, "condition": condition, "point": point, "checkpoint": held,
                "impairments": None if drift is None else {"function": drift["function"], "seed": drift["seed"],
                                                           "values": drift["values"], "file_sha256": drift["sha256"]},
                "detection_file_sha256": points["detection_file"]["sha256"],
                "flags": entry["flags"] if entry else list(facts["flags"][arm]),
                "record": facts["records"][stage]["file"], "sha256": facts["records"][stage]["sha256"],
                "sdk": facts["sdk_commit"], "traces": {case: trace[case]["sha256"] for case in ("negatives", "positives")},
                "history": entry["history"] if entry else None, "predecessors": entry["predecessors"] if entry else None,
                "corrections": entry["corrections"] if entry else None, "decisions": entry["decisions"] if entry else None,
                "searched": "nothing: the point is that of the frozen record of the addendum"}
        made.update(more or {})
        return made

    rows, pairs, refusals = [], [], []
    for condition in sp.CONDITIONS:
        for arm in sp.ARMS:
            decided, frozen = found["conditions"][condition][arm], points["conditions"][condition][arm]
            base_run = shipped["conditions"][condition][arm]
            identifier = sp.row_id(facts["short"], arm, condition, "as_shipped")
            entry = decided["as_shipped"]
            if entry is None:
                rows.append(base(identifier, sp.FAMILY, sp.CHAIN_SDK, arm, sp.STAGE, reads, "blocked", base_run["reason"]
                                 or "the arm as shipped decided on no interval of this group", None, None, None,
                                 made_of(condition, arm, "as_shipped", None, "shipped"), None, [identifier]))
            else:
                rule, more = rule_of(identifier, entry["detection"]["target_absent"])
                rows.append(base(identifier, sp.FAMILY, sp.CHAIN_SDK, arm, sp.STAGE, reads, "decided", None, rule,
                                 entry["detection"], entry["by_condition"],
                                 made_of(condition, arm, "as_shipped", entry, "detect", more), acquisition, [identifier]))
            identifier = sp.row_id(facts["short"], arm, condition, "at_point")
            entry = decided["at_point"]
            if entry is None:
                rows.append(base(identifier, sp.FAMILY, sp.CHAIN_SDK, arm, sp.STAGE, reads, "blocked",
                                 frozen["reason"] or "the frozen record holds no point of this arm", None, None, None,
                                 made_of(condition, arm, "at_point", None, "points"), None, [identifier]))
            else:
                rule, more = rule_of(identifier, entry["detection"]["target_absent"])
                rows.append(base(identifier, sp.FAMILY, sp.CHAIN_SDK, arm, sp.STAGE, reads, "decided", None, rule,
                                 entry["detection"], entry["by_condition"],
                                 made_of(condition, arm, "at_point", entry, "detect", more), acquisition, [identifier]))
            for name, entry in decided["controls"].items():
                identifier = sp.row_id(facts["short"], arm, condition, role="control", name=name)
                rule, more = rule_of(identifier, entry["detection"]["target_absent"])
                rows.append(base(identifier, "control", sp.CHAIN_SDK, arm, sp.STAGE, reads, "decided", None, rule,
                                 entry["detection"], entry["by_condition"],
                                 made_of(condition, arm, "at_point", entry, "detect",
                                         dict(more, control=name, what=entry["what"], added_flags=entry["added_flags"],
                                              arm_of_a_pair=False)), acquisition))
    counted = floor["detection"]
    rows.append(base(sp.row_id(facts["short"], role="oracle"), "oracle", sp.CHAIN_PROJECT, None, study["oracle"]["stage"],
                     "the stored channel g H on the comb, on the decided intervals: nothing is fitted, and an interval "
                     "with moving power is an alert", "decided", None,
                     {"group": POINT_GROUP, "negatives": counted["target_absent"]["of"], "allowed": 0, "target": None,
                      "met": False, "alerts": counted["target_absent"]["alerts"], "frozen_on": POINT_GROUP},
                     counted, None,
                     {"oracle": True, "answers_sha256": floor["answers"]["sha256"], "truth": floor["truth"],
                      "record": facts["records"]["oracle"]["file"], "sha256": facts["records"]["oracle"]["sha256"]},
                     acquisition))
    by_id = {row["id"]: row for row in rows}
    members = facts["export"]["occasions"]["members"]
    for condition in sp.CONDITIONS:
        for point in sp.POINTS:
            first, second = (by_id[sp.row_id(facts["short"], arm, condition, point)] for arm in (sp.ARMS[1], sp.BASE_ARM))
            try:
                pair = check_pair(first, second)
            except sp.SuppressorError as error:
                refusals.append({"first": first["id"], "second": second["id"], "reason": str(error)})
                continue
            both = []
            for row in (first, second):
                lines = decisions_of(row["made_of"]["decisions"]["file"])
                both.append(lines)
            keyed = [{(item["episode_id"], item["case"], item["interval"]): (item["eligible"], bool(item["alert"]))
                      for item in lines if item["decided"]} for lines in both]
            table = {label: sb.pair_table({key: value for key, value in keyed[0].items() if key[1] == case},
                                          {key: value for key, value in keyed[1].items() if key[1] == case})
                     for label, case in (("target_absent", "a"), ("target_present", "b"))}
            pairs.append(dict(pair, table=table, members=members, of_record=condition == study["pair_of_record"],
                              tallies=[tallies_of(lines) for lines in both]))
    return rows, pairs, refusals


def pair_finding(comparison, pair, sampling):
    """One frozen comparison of F15 from a pair of held-out rows: the paired difference over entries of the detected
    share and of the alert share, each with its interval, by the resampling of the protocol."""
    first, second = pair["tallies"]
    detected = rd.paired_difference(first, second, sampling, "detected")
    alerts = rd.paired_difference(first, second, sampling, "alerts")
    return {"id": comparison["id"], "kind": comparison["kind"], "family": comparison["family"], "row": comparison["row"],
            "control": comparison["control"], "varies": comparison["varies"], "point": comparison["point"],
            "decision": rd.decision_of(detected["interval"]), "decision_alerts": rd.decision_of(alerts["interval"]),
            "detected": detected, "alerts": alerts, "table": pair["table"], "members": pair["members"],
            "of_record": pair["of_record"],
            "why": "the released chain is fitted by nothing here, so the decision is that of the interval of the "
                   "protocol: the paired difference over entries, claimed where its interval excludes zero",
            "label": LABEL}


# ---------------------------------------------------------------- the probe of the map behind the network
def probe_reading(interval, blank_below_db=0.0):
    """What a probe says of one interval with the network: the first of PROBE_READINGS that holds.

    interval holds what the observers of the pin's functions read of one interval: of the map
    behind the network the cells that are no numbers and its peak over its median, and of the
    detector of the pin on that map its observations and whether it evaluates the strongest
    cell at all. A map of no numbers, a blank map, a strongest cell that the detector leaves
    unevaluated and a level under the threshold would each give the count of zero that the rows
    of I-19 state, and each is another finding.
    """
    after = interval.get("after")
    if after is not None:
        if after["not_numbers"] > 0:
            return PROBE_READINGS[0]
        if after["peak_over_median_db"] is None or after["peak_over_median_db"] <= blank_below_db:
            return PROBE_READINGS[1]
    if interval["observations"]["whole_map"] > 0:
        return PROBE_READINGS[2]
    cell = (interval.get("detector") or {}).get("strongest_cell")
    if cell is not None and not cell["evaluated"]:
        return PROBE_READINGS[3]
    return PROBE_READINGS[4]


def probe_separation(present, absent):
    """How far a statistic of the probe separates the decided intervals with a target from those without one: the
    area under the curve, which asks for no threshold, with both counts. None where a class holds no number."""
    scores = [value for value in present if value is not None] + [value for value in absent if value is not None]
    labels = [1] * sum(value is not None for value in present) + [0] * sum(value is not None for value in absent)
    area, held, without = rd.area_under_curve(scores, labels)
    return {"area_under_curve": area, "target_present": held, "target_absent": without,
            "median_present": rd.middle([value for value in present if value is not None]),
            "median_absent": rd.middle([value for value in absent if value is not None])}


def map_separation(lines, sampling):
    """What the network leaves of a mover, with no detector, on the decided intervals of one condition.

    lines are those of probe_run: each with its entry, its label and the peak of the search
    region over the floor before the network and behind it. The area under the curve of each
    statistic asks for no threshold; the difference, behind minus before, is formed on the same
    intervals, and each has its interval by the resampling of the protocol over the entries
    that hold both classes, as a row of the reduction has.
    """
    def area(found, key):
        scores = [line[key] for line in found]
        return rd.area_under_curve(scores, [line["label"] for line in found])[0]

    made = {"before_the_network": probe_separation([line["region_before_db"] for line in lines if line["label"]],
                                                   [line["region_before_db"] for line in lines if not line["label"]]),
            "behind_the_network": probe_separation([line["region_after_db"] for line in lines if line["label"]],
                                                   [line["region_after_db"] for line in lines if not line["label"]])}
    by_entry = {}
    for line in lines:
        by_entry.setdefault(line["episode_id"], []).append(line)
    names = sorted(name for name, found in by_entry.items() if {bool(line["label"]) for line in found} == {True, False})
    before, behind, apart = [], [], []
    for picks in rd.draws(len(names), sampling["count"], sampling["seed"]) if names else []:
        found = [line for index in picks for line in by_entry[names[index]]]
        one, two = area(found, "region_before_db"), area(found, "region_after_db")
        if one is not None and two is not None:
            before.append(one)
            behind.append(two)
            apart.append(two - one)
    # The interval rule is that of the reduction of version 1, as it is.
    made["before_the_network"]["interval"] = rd._interval(before, sampling["confidence"])
    made["behind_the_network"]["interval"] = rd._interval(behind, sampling["confidence"])
    first, second = made["before_the_network"]["area_under_curve"], made["behind_the_network"]["area_under_curve"]
    made["behind_minus_before"] = {"difference": None if first is None or second is None else second - first,
                                   "interval": rd._interval(apart, sampling["confidence"]), "entries": len(names),
                                   "paired": True}
    made["decision"] = rd.decision_of(made["behind_minus_before"]["interval"])
    return made


def check_map(record, checkpoint_sha256=None):
    """Check a ws-addendum-map/v1 record and return it: the readings of the map behind the network on the held-out
    entries of the unit. It is stated under the label addendum, and it is no arm and no row of F15."""
    if not isinstance(record, dict) or record.get("schema") != MAP_SCHEMA or record.get("label") != LABEL \
            or record.get("graded") is not False or record.get("group") != GROUP:
        raise AddendumRecordError(f"the record is no {MAP_SCHEMA} record of {GROUP} entries under the label {LABEL} that "
                                  "grades nothing")
    if record.get("sha256") != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise AddendumRecordError("the record of the map does not have the hash it names")
    try:
        if checkpoint_sha256 is not None and record["checkpoint_sha256"] != checkpoint_sha256:
            raise AddendumRecordError("the map was read behind another checkpoint than the addendum froze")
        for name, run in record["runs"].items():
            if run["state"] not in ("ran", "blocked") or (run["state"] == "blocked") != _text(run.get("reason")):
                raise AddendumRecordError(f"the run {name} of the map ran, or is blocked with what the run showed")
            if run["state"] == "ran" and (sum(run["readings"].values()) != run["intervals"]
                                          or sorted(run["readings"]) != sorted(PROBE_READINGS)
                                          or len(run["lines"]) != run["intervals"]):
                raise AddendumRecordError(f"the run {name} of the map gives one reading of "
                                          + ", ".join(PROBE_READINGS) + " to every decided interval, with its line")
    except (KeyError, TypeError) as error:
        raise AddendumRecordError(f"the record of the map is incomplete: {error!r}") from None
    return record


def probe_run(notes, members, cadence, blank_below_db=0.0):
    """One run of the probe as its record holds it: a reading for every decided interval, and what the detector and
    the network did there.

    notes are the intervals that the observers of baselines/aerial_isac_sdk/map_probe.py noted,
    members the members of the trace in its order, each with its IMSI, its entry, its case and
    its label. An interval that fills the history of the stage is counted apart.
    """
    by = {str(item["imsi"]): item for item in members}
    decided = set(cadence["decided_intervals"])
    readings, every, lines, detectors = {name: 0 for name in PROBE_READINGS}, {name: 0 for name in PROBE_READINGS}, [], []
    skipped = 0
    for note in notes:
        member = by.get(str(note["imsi"]))
        if member is None:
            raise AddendumRecordError(f"the probe noted the UE {note['imsi']}, which is no member of the trace")
        if "observations" not in note or "detector" not in note:
            # The application decided on nothing there, as it does where an interval holds too few occasions: the
            # interval is counted and read by nothing.
            skipped += 1
            continue
        reading = probe_reading(note, blank_below_db)
        every[reading] += 1
        detector = note["detector"]
        detectors.append(canonical({key: detector[key] for key in ("wrap", "guard_bins", "training_bins", "map",
                                                                   "evaluated_range_bins", "pfa", "n_integrated")}))
        if note["order"] not in decided:
            continue
        readings[reading] += 1
        cell, region = note.get("strongest_cell") or {}, note.get("region") or {}
        lines.append({"episode_id": member["episode_id"], "case": member["case"], "label": member["label"],
                      "interval": note["order"], "reading": reading, "observations": note["observations"],
                      "strongest_cell_of_the_detector": detector["strongest_cell"],
                      "attenuation_db": cell.get("attenuation_db"), "before_over_floor_db": cell.get("before_over_floor_db"),
                      "after_over_floor_db": cell.get("after_over_floor_db"), "path_m": cell.get("path_m"),
                      "region_before_db": region.get("before_peak_over_floor_db"),
                      "region_after_db": region.get("after_peak_over_floor_db"),
                      "not_numbers": None if note.get("after") is None else note["after"]["not_numbers"],
                      "raised_cells": note.get("raised_cells")})
    seen = [note for note in notes if "detector" in note]
    if not seen:
        raise AddendumRecordError("the probe noted no interval on which the detector of the pin was called")
    first = seen[0]["detector"]
    paths = [line["strongest_cell_of_the_detector"]["path_m"] for line in lines if line["strongest_cell_of_the_detector"]]

    def middle_of(name):
        return rd.middle([line[name] for line in lines if line[name] is not None])

    return {"intervals": len(lines), "intervals_of_every_history": len(notes), "skipped_by_the_application": skipped,
            "readings": readings, "readings_of_every_interval": every,
            "detector": dict({key: first[key] for key in ("wrap", "guard_bins", "training_bins", "map", "bin_m", "map_path_m",
                                                          "evaluated_range_bins", "evaluated_path_m",
                                                          "evaluated_cells_share", "reported_window_m", "pfa",
                                                          "n_integrated")}, same_in_every_interval=len(set(detectors)) == 1),
            "strongest_cell": {"evaluated": sum(1 for line in lines if (line["strongest_cell_of_the_detector"] or {})
                                                .get("evaluated")), "of": len(lines),
                               "path_m": [min(paths), rd.middle(paths), max(paths)] if paths else None},
            "network": {"attenuation_db_median": middle_of("attenuation_db"),
                        "before_over_floor_db_median": middle_of("before_over_floor_db"),
                        "after_over_floor_db_median": middle_of("after_over_floor_db"),
                        "region_before_db_median": middle_of("region_before_db"),
                        "region_after_db_median": middle_of("region_after_db"),
                        "not_numbers": sum(line["not_numbers"] or 0 for line in lines),
                        "raised_cells": sum(line["raised_cells"] or 0 for line in lines)},
            "lines": lines}


def timed_summary(pair):
    """The timed pair of I-18 as the addendum states it: the median service time of both arms in each mode and what
    the entry adds, in microseconds, with the count of calls. A blocked or planned pair is said as that."""
    if not isinstance(pair, dict) or pair.get("status") != "executed":
        return {"status": (pair or {}).get("status"), "reason": (pair or {}).get("reason")}
    control, entry, modes, calls = pair["control"], pair["entry"], {}, []
    for mode in tf.TIMED_MODES:
        one = next(row for row in pair["arms"][control]["rows"] if row["mode"] == mode)
        two = next(row for row in pair["arms"][entry]["rows"] if row["mode"] == mode)
        first, second = one["calls"]["service_ns"], two["calls"]["service_ns"]
        modes[mode] = {"control_median_us": first["p50"] / 1e3, "entry_median_us": second["p50"] / 1e3,
                       "added_median_us": (second["p50"] - first["p50"]) / 1e3,
                       "control_p99_us": None if first.get("p99") is None else first["p99"] / 1e3,
                       "entry_p99_us": None if second.get("p99") is None else second["p99"] / 1e3,
                       "samples": [one["calls"]["samples"], two["calls"]["samples"]],
                       "crc_failed": [one["calls"].get("crc_failed"), two["calls"].get("crc_failed")]}
        calls += [one["calls"]["samples"], two["calls"]["samples"]]
    return {"status": "executed", "control": control, "entry": entry, "session": pair.get("session"), "modes": modes,
            "calls": min(calls), "labels": ["tv_direct", "call_timed", LABEL],
            "what": "the figure of a build acceptance of I-18, in one session: no cell of a timed list, no slot timing "
                    "of the Framework, read against no deadline, and measured by nothing of this step"}


def check_probe(record, checkpoint_sha256=None):
    """Check a suppressor-map-probe/v1 record and return it. A probe is no arm, no row and no result."""
    if not isinstance(record, dict) or record.get("schema") != PROBE_SCHEMA or record.get("label") != LABEL \
            or record.get("graded") is not False or record.get("group") != POINT_GROUP:
        raise AddendumRecordError(f"the probe is no {PROBE_SCHEMA} record of {POINT_GROUP} entries under the label {LABEL}: "
                                  "it reads no held-out entry and grades nothing")
    if record.get("sha256") != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise AddendumRecordError("the record of the probe does not have the hash it names")
    try:
        if checkpoint_sha256 is not None and record["checkpoint_sha256"] != checkpoint_sha256:
            raise AddendumRecordError("the probe read another checkpoint than the record of the preflight holds")
        for name, run in record["runs"].items():
            if run["state"] not in ("ran", "blocked") or (run["state"] == "blocked") != _text(run.get("reason")):
                raise AddendumRecordError(f"the run {name} of the probe ran, or is blocked with what the run showed")
            if run["state"] == "ran" and (sum(run["readings"].values()) != run["intervals"]
                                          or sorted(run["readings"]) != sorted(PROBE_READINGS)):
                raise AddendumRecordError(f"the run {name} of the probe gives one reading of "
                                          + ", ".join(PROBE_READINGS) + " to every interval")
    except (KeyError, TypeError) as error:
        raise AddendumRecordError(f"the record of the probe is incomplete: {error!r}") from None
    return record


# ---------------------------------------------------------------- what was expected, against what was measured
def _verdict(item, verdict, measured, why):
    if verdict not in VERDICTS:
        raise AddendumRecordError(f"{verdict!r} is no verdict of an expectation")
    return {"id": item["id"], "kind": item["kind"], "statement": item["statement"], "preliminary": item["preliminary"],
            "criterion": item["criterion"], "measured": measured, "verdict": verdict, "why": why, "label": LABEL,
            "group": GROUP}


def _radio(item, metrics):
    held, default = metrics["filter"]["radio"], metrics["filter"]["default"]
    entries = metrics["filter"]["entries"]
    if any(name not in held or held[name].get(GROUP) is None for name in list(entries) + [default]):
        return _verdict(item, "not measured", None, "the radio side of an entry or of the default filter was not formed "
                                                    "on held-out captures")
    measured, lost, apart = {}, 0, 0.0
    for name in entries:
        levels = {}
        for level, mine in sorted(held[name][GROUP].items()):
            theirs = held[default][GROUP].get(level) or {}
            difference = None if mine["post_eq_sinr_db_mean"] is None or theirs.get("post_eq_sinr_db_mean") is None \
                else mine["post_eq_sinr_db_mean"] - theirs["post_eq_sinr_db_mean"]
            levels[level] = {"grids": mine["grids"], "decoded": mine["decoded"],
                             "post_eq_sinr_db_mean": mine["post_eq_sinr_db_mean"], "minus_the_default_db": difference}
            lost += mine["grids"] - mine["decoded"]
            if difference is not None and level != "all":
                apart = max(apart, abs(difference))
        measured[name] = levels
    within = item["criterion"]["sinr_db_within"]
    summary = {"by_entry": measured, "blocks_not_returned": lost, "largest_sinr_difference_db": apart}
    if lost:
        return _verdict(item, "not confirmed", summary, f"{lost} transport block(s) of the held-out captures did not come "
                                                        "back under a trained configuration")
    if apart <= within:
        return _verdict(item, "confirmed", summary, f"every transport block came back, and the SINR behind the equalizer "
                                                    f"lies within {apart:.2f} dB of the default filter at every noise "
                                                    f"level, where {within:g} dB was declared")
    return _verdict(item, "refined", summary, f"every transport block came back, and the SINR behind the equalizer lies "
                                              f"up to {apart:.2f} dB from the default filter, beyond the declared "
                                              f"{within:g} dB")


def _cost(item, metrics):
    pair = metrics["filter"].get("timed_pair")
    if not pair or pair.get("status") != "executed":
        return _verdict(item, "not measured", pair, "the timed pair of I-18 is a blocked or planned cell")
    low, high = item["criterion"]["added_median_us"]
    added = {mode: row["added_median_us"] for mode, row in pair["modes"].items()}
    inside = all(low <= value <= high for value in added.values())
    return _verdict(item, "confirmed" if inside else "refined", {"added_median_us": added, "calls": pair["calls"],
                                                                 "of": "the timed pair of I-18, one session"},
                    "the pipeline of the pin with the filter serves a call "
                    + " and ".join(f"{value:.0f} us slower in the mode {mode}" for mode, value in sorted(added.items()))
                    + " in the median, the figure of a build acceptance on its count of calls: no slot timing of the "
                      "Framework, read against no deadline, and not measured again by this step")


def _findings_of(findings, kind, point):
    return [item for item in findings if item["kind"] == kind and item["point"] == point]


def _sensing(item, metrics, findings):
    mine = _findings_of(findings, 2, "own_point")
    formed = [found for found in mine if found.get("effect") is not None]
    if not formed:
        return _verdict(item, "not measured", None, "no comparison of a trained configuration with the default filter was "
                                                    "formed at a point of its own")
    effects = {found["entry"]: {"detected_share": found["effect"]["detected_share"],
                                "alert_share": found["effect"]["alert_share"], "decision": found["decision"]}
               for found in formed}
    claimed = [name for name, effect in effects.items() if effect["decision"] == "difference"]
    gains = [name for name in claimed if effects[name]["detected_share"] > 0]
    if not claimed:
        return _verdict(item, "confirmed", effects, "at a point of its own no trained configuration differs from the "
                                                    "default filter of the pin by more than the rule of the protocol and "
                                                    "the spread of two fits claim")
    return _verdict(item, "refined", effects, "claimed against the default filter at a point of its own: "
                    + ", ".join(f"{name} ({'more' if name in gains else 'fewer'} detections)" for name in claimed))


def _recipes(item, metrics, findings):
    mine = [found for found in findings if found["kind"] == 3 and found.get("effect") is not None]
    if not mine:
        return _verdict(item, "not measured", None, "no comparison of the two recipes was formed")
    effects = {found["id"]: {"detected_share": found["effect"]["detected_share"], "decision": found["decision"]}
               for found in mine}
    claimed = [name for name, effect in effects.items() if effect["decision"] == "difference"]
    return _verdict(item, "refined" if claimed else "confirmed", effects,
                    "the configuration of the room and that of the package differ in " + ", ".join(claimed) if claimed else
                    "the configuration of the room and that of the package differ in no comparison by more than the rule "
                    "of the protocol and the spread of two fits claim")


def _apart(groups):
    """The differences of the alerts of the two members of each group of two, seed by seed of the frozen chain."""
    made = []
    for group in groups.values():
        if len(group) == 2:
            one, two = list(group.values())
            made += [abs(a - b) for a, b in zip(one, two)]
    return made


def _sensitivity(item, metrics):
    held = metrics["filter"]["carried"]
    if not held or any(value.get(GROUP) is None for value in held.values()):
        return _verdict(item, "not measured", None, "the rows of the frozen artifact at its carried threshold were not "
                                                    "formed on held-out windows")
    alerts = {name: [row["alerts"] for row in value[GROUP]] for name, value in held.items()}
    entries = metrics["filter"]["entries"]
    by_recipe, by_fit = {}, {}
    for name, entry in entries.items():
        by_recipe.setdefault(entry["recipe"], {})[entry["fit"]] = alerts[name]
        by_fit.setdefault(entry["fit"], {})[entry["recipe"]] = alerts[name]
    over_fits, over_recipes = _apart(by_recipe), _apart(by_fit)
    summary = {"alerts_at_the_carried_threshold": alerts, "of": next(iter(held.values()))[GROUP][0]["target_absent"],
               "between_two_fits_of_a_recipe": over_fits, "between_two_recipes_of_a_fit": over_recipes,
               "allowed_by_the_rule": metrics["filter"]["allowed_alerts"]}
    if not over_fits or not over_recipes:
        return _verdict(item, "not measured", summary, "one fit of a recipe, or one recipe of a fit, has a row")
    if rd.middle(over_fits) > rd.middle(over_recipes):
        return _verdict(item, "confirmed", summary, "at a threshold that was carried from the other receiver, the alerts "
                        f"of two fits of one recipe lie {rd.middle(over_fits)} apart in the median over the seeds of the "
                        f"frozen chain, and those of two recipes under one seed of a fit {rd.middle(over_recipes)}: the "
                        "seed of a fit moves the alerts more than its recipe does. It is stated and not explained")
    return _verdict(item, "refined", summary, "on held-out windows the alerts of two fits of one recipe lie "
                    f"{rd.middle(over_fits)} apart in the median and those of two recipes {rd.middle(over_recipes)}: the "
                    "seed of a fit does not move them more than the recipe does")


def _null(item, metrics):
    rows = [row for row in metrics["suppressor"]["rows"] if row["arm"] == sp.ARMS[1] and row["state"] == "decided"]
    if not rows:
        return _verdict(item, "not measured", None, "no row of the arm with the checkpoint was decided on held-out entries")
    counts = {row["id"]: [row["detection"]["target_present"]["detected"], row["detection"]["target_present"]["of"],
                          row["detection"]["target_absent"]["alerts"], row["detection"]["target_absent"]["of"]]
              for row in rows}
    silent = all(found[0] == 0 and found[2] == 0 for found in counts.values())
    return _verdict(item, "confirmed" if silent else "refined", {"detected_of_alerts_of": counts},
                    "with checkpoint v0.1.0 the released chain reports no observation on any decided held-out interval, "
                    "with a target or without one, in every row" if silent else
                    "with checkpoint v0.1.0 the released chain reports an observation on a held-out interval: the "
                    "counts of its rows are stated")


def _classical(item, metrics):
    wanted = item["criterion"]
    row = next((row for row in metrics["suppressor"]["rows"] if row["id"] == wanted["row"]), None)
    if row is None or row["state"] != "decided":
        return _verdict(item, "not measured", None, f"the row {wanted['row']} was not decided on held-out entries")
    present, absent = row["detection"]["target_present"], row["detection"]["target_absent"]
    floor = metrics["suppressor"]["floor"]["detection"]["target_present"]
    measured = {"detected": present["detected"], "of": present["of"], "alerts": absent["alerts"],
                "alerts_of": absent["of"], "floor_detected": floor["detected"], "floor_of": floor["of"]}
    share = present["detected"] / present["of"] if present["of"] else 0.0
    alert_share = absent["alerts"] / absent["of"] if absent["of"] else 0.0
    held = share >= wanted["detected_share_at_least"] and alert_share <= wanted["alert_share_at_most"]
    return _verdict(item, "confirmed" if held else "refined", measured,
                    f"without the network the released chain detects {present['detected']} of {present['of']} decided "
                    f"held-out intervals with {absent['alerts']} of {absent['of']} alerts at the point that was frozen "
                    f"on validation, where {wanted['detected_share_at_least']:g} and at most "
                    f"{wanted['alert_share_at_most']:g} were declared as shares, and the floor of the stored channel "
                    f"holds {floor['detected']} of {floor['of']}")


def _path(item, metrics):
    probe = metrics["suppressor"].get("probe")
    if not probe:
        return _verdict(item, "not measured", None, "the probe of the map behind the network was not run before the "
                                                    "freeze: why the chain with the checkpoint reports nothing stays "
                                                    "not established, and no cause is stated")
    ran = {name: run for name, run in probe["runs"].items() if run["state"] == "ran"}
    if not ran:
        return _verdict(item, "not measured", {"runs": {name: run["reason"] for name, run in probe["runs"].items()}},
                        "every run of the probe is a blocked cell")
    readings = {name: run["readings"] for name, run in ran.items()}
    first = next(iter(ran.values()))
    detector = first["detector"]
    measured = {"group": probe["group"], "readings": readings, "detector": detector,
                "strongest_cell": {name: run["strongest_cell"] for name, run in ran.items()},
                "network": {name: run["network"] for name, run in ran.items()},
                "separation": probe.get("separation"), "not_varied": probe.get("not_varied")}
    said = "; ".join(f"{name}: " + ", ".join(f"{count} {reading}" for reading, count in sorted(found.items()) if count)
                     for name, found in sorted(readings.items()))
    band = detector.get("evaluated_path_m")
    where = ("the detector of the pin evaluates no cell of the map behind the network" if band is None else
             f"the detector of the pin evaluates path lengths from {band[0]:.1f} to {band[1]:.1f} m of the "
             f"{detector['map_path_m'][0]:.0f} to {detector['map_path_m'][1]:.0f} m that the stage hands it, "
             f"{100.0 * detector['evaluated_cells_share']:.0f} percent of its cells")
    return _verdict(item, "confirmed", measured,
                    f"the probe gives every decided validation interval one reading: {said}. With the stage on, {where}, "
                    "under the detection file that the pin ships. A count of zero is read against that before a cause "
                    "is named. What this step states is where the detector looks and where the returns of the room lie; "
                    "the propagation of the room is named as a cause by no record of this step, and what the probe did "
                    "not vary is listed")


def _window(item, metrics):
    held = metrics["suppressor"].get("map")
    ran = {name: run for name, run in ((held or {}).get("runs") or {}).items() if run["state"] == "ran"}
    if not ran:
        return _verdict(item, "not measured", None if not held else {name: run["reason"] for name, run in held["runs"].items()},
                        "the map behind the network was not read on the held-out entries of the unit")
    wanted, measured, least, above = item["criterion"], {}, 1.0, 0
    for name, run in sorted(ran.items()):
        share = run["readings"]["outside_the_evaluated_band"] / run["intervals"] if run["intervals"] else 0.0
        measured[name] = {"intervals": run["intervals"], "readings": run["readings"], "outside_the_evaluated_band_share": share,
                          "evaluated_path_m": run["detector"]["evaluated_path_m"],
                          "strongest_cell_path_m": run["strongest_cell"]["path_m"],
                          "strongest_cell_evaluated": run["strongest_cell"]["evaluated"]}
        least, above = min(least, share), above + run["readings"]["above_the_threshold"]
    first = next(iter(ran.values()))
    band = first["detector"]["evaluated_path_m"]
    said = "; ".join(f"{name}: " + ", ".join(f"{count} {reading}" for reading, count in sorted(run["readings"].items()) if count)
                     + f" of {run['intervals']}" for name, run in sorted(ran.items()))
    where = "no cell" if band is None else f"path lengths of {band[0]:.1f} to {band[1]:.1f} m"
    reach = first["strongest_cell"]["path_m"]
    text = (f"on the decided held-out intervals, {said}; the detector of the pin evaluates {where}"
            + ("" if not reach else f", and the strongest cell outside zero Doppler lies at {reach[0]:.1f} to {reach[2]:.1f} m"))
    if least >= wanted["outside_share_at_least"] and not above:
        return _verdict(item, "confirmed", measured, text + ": the count of zero of the arm with the checkpoint is that of "
                        "a detector that evaluates no cell where a return of the room lies, under the detection file that "
                        "the pin ships")
    return _verdict(item, "refined", measured, text + f", where a share of {wanted['outside_share_at_least']:g} outside the "
                    "evaluated band and no observation were declared")


def _separability(item, metrics):
    held = metrics["suppressor"].get("map")
    run = ((held or {}).get("runs") or {}).get(item["criterion"]["run"])
    if not run or run["state"] != "ran" or not run.get("separation"):
        return _verdict(item, "not measured", None, "the map behind the network was not read on the held-out entries of "
                                                    "the unit, or its run of record is a blocked cell")
    wanted, found = item["criterion"], run["separation"]
    measured = {condition: {key: {name: part[key].get(name) for name in ("area_under_curve", "interval", "difference",
                                                                         "target_present", "target_absent", "entries")
                                  if name in part[key]}
                            for key in ("before_the_network", "behind_the_network", "behind_minus_before")}
                for condition, part in sorted(found.items())}
    clean, drift = found[wanted["clean"]], found[wanted["drift"]]
    lowered = clean["behind_minus_before"]["interval"]
    raised = drift["behind_minus_before"]["interval"]
    if lowered is None or raised is None:
        return _verdict(item, "not measured", measured, "a condition holds no entry with both classes")
    said = "; ".join(
        f"under {name} the peak of the search region over the floor separates the intervals with a target from those "
        f"without one with an area of {part['before_the_network']['area_under_curve']:.3f} before the network and "
        f"{part['behind_the_network']['area_under_curve']:.3f} behind it, a difference of "
        f"{part['behind_minus_before']['difference']:+.3f} [{part['behind_minus_before']['interval'][0]:+.3f}, "
        f"{part['behind_minus_before']['interval'][1]:+.3f}]" for name, part in sorted(found.items()))
    gains = [name for name, part in sorted(found.items()) if part["behind_minus_before"]["interval"][0] > 0]
    if gains:
        return _verdict(item, "not confirmed", measured, said + ". Behind the network the statistic separates better under "
                        + " and ".join(gains) + ": the network gives the room a separability that the chain without it "
                        "lacks there")
    held_clean = clean["before_the_network"]["area_under_curve"] >= wanted["clean_before_at_least"] and lowered[1] < 0
    held_drift = max(drift["before_the_network"]["area_under_curve"],
                     drift["behind_the_network"]["area_under_curve"]) <= wanted["drift_at_most"] and raised[0] <= 0 <= raised[1]
    return _verdict(item, "confirmed" if held_clean and held_drift else "refined", measured,
                    said + ". It asks nothing of a detector, and it is no detection: by it the network gives the room no "
                    "separability that the chain without it lacks" + ("" if held_clean and held_drift else
                                                                    ", and the declared bounds are not all met"))


def _under_drift(item, metrics):
    wanted = item["criterion"]
    row = next((row for row in metrics["suppressor"]["rows"] if row["id"] == wanted["row"]), None)
    if row is None or row["state"] != "decided":
        return _verdict(item, "not measured", None, f"the row {wanted['row']} was not decided on held-out entries")
    present, absent = row["detection"]["target_present"], row["detection"]["target_absent"]
    point = next((entry for entry in metrics["suppressor"]["rows"] if entry["id"] == wanted["blocked_row"]), None)
    measured = {"detected": present["detected"], "of": present["of"], "alerts": absent["alerts"], "alerts_of": absent["of"],
                "row_at_its_point": None if point is None else point["state"]}
    share = absent["alerts"] / absent["of"] if absent["of"] else 0.0
    said = (f"under the drift of the file of the pin the chain without the network, as shipped, alerts on "
            f"{absent['alerts']} of {absent['of']} decided held-out intervals without a target and detects "
            f"{present['detected']} of {present['of']} with one; its row at a point of its own is "
            f"{measured['row_at_its_point']}, since validation gave it none")
    return _verdict(item, "confirmed" if share >= wanted["alert_share_at_least"] else "refined", measured,
                    said + (": the classical chain is a detector of the room on the estimates as they are, and has no "
                            "operating point under that drift" if share >= wanted["alert_share_at_least"] else
                            f", where an alert share of at least {wanted['alert_share_at_least']:g} was declared"))


def expectations_of(study, metrics, findings):
    """Every expectation of the study with its verdict, in the order of the study. The criterion of each was
    declared before the freeze, so a verdict follows the rows and no row follows a verdict."""
    readers = {"radio_comparable": lambda item: _radio(item, metrics), "cost": lambda item: _cost(item, metrics),
               "sensing_after_recalibration": lambda item: _sensing(item, metrics, findings),
               "recipes_consistent": lambda item: _recipes(item, metrics, findings),
               "threshold_sensitivity": lambda item: _sensitivity(item, metrics),
               "suppressor_null": lambda item: _null(item, metrics),
               "classical_competitive": lambda item: _classical(item, metrics),
               "path_before_geometry": lambda item: _path(item, metrics),
               "detector_window": lambda item: _window(item, metrics),
               "map_separability": lambda item: _separability(item, metrics),
               "classical_under_drift": lambda item: _under_drift(item, metrics)}
    made = []
    for item in study["expectations"]:
        try:
            made.append(readers[item["kind"]](item))
        except (KeyError, TypeError, ZeroDivisionError, IndexError) as error:
            made.append(_verdict(item, "not measured", None, f"the rows that this expectation reads were not formed "
                                                             f"({type(error).__name__}: {error})"))
    return made


def carried_forward(study, metrics, expectations):
    """What the addendum hands to the longer study: the question, its axes, and the configurations that are carried.

    The configurations are named by rules of the study and by no ranking of a learned stage
    against a classical one: the default filter of the pin and the trained entry whose held-out
    area under the curve is the largest, the released chain without the network at its frozen
    point, and the checkpoint as the learned arm that is read again in the scene of its training.
    """
    question = study["question"]
    best, area = None, None
    for name, value in sorted((metrics["filter"].get("own_point") or {}).items()):
        rows = value.get(GROUP) or []
        if name in metrics["filter"]["entries"] and rows:
            mine = rd.middle([row["area_under_curve"] for row in rows])
            if mine is not None and (area is None or mine > area):
                best, area = name, mine
    verdicts = {item["id"]: item["verdict"] for item in expectations}
    said = {item["id"]: item.get("why") for item in expectations}
    return {"statement": question["statement"], "axes": question["axes"], "left_to": question["left_to"],
            # A starting point is read from an expectation, so it stands with the verdict that the held-out rows
            # gave that expectation: one that was not confirmed is handed on as that.
            "starting_points": [dict(item, verdict=verdicts.get(item["from"]), measured=said.get(item["from"]))
                                for item in question["starting_points"]],
            "carried": {"channel_filter": {"control": metrics["filter"]["default"], "trained": best,
                                           "by": "the largest median area under the curve of the frozen artifact on "
                                                 "held-out windows, which asks for no threshold; stated, and no claim",
                                           "area_under_curve": area},
                        "suppressor": {"control": sp.BASE_ARM, "learned": sp.ARMS[1],
                                       "by": question["carried"]}},
            "rests_on": verdicts, "label": LABEL,
            "not_said": "that a learned stage is better or worse than a classical one in general, that the propagation "
                        "of the room is the cause of a null, what the network would report under a detection file "
                        "that was fitted to the room, or anything of another scene: the question is asked, and this "
                        "record answers none of it"}


# ---------------------------------------------------------------- the archives
def archive_names(lines, limit_bytes, name_of):
    """Which archive each line of an index goes into: {archive: [lines]}. An archive that would pass the size that
    the owner states is split by the key that name_of gives, and one file larger than the limit is refused."""
    made, sizes = {}, {}
    for line in lines:
        if line["bytes"] > limit_bytes:
            raise AddendumRecordError(f"{line['file']} holds {line['bytes']} bytes, more than the {limit_bytes} of one "
                                      "archive: the limit is the owner's, and a file is never split")
        base = name_of(line)
        number = 1
        name = base
        while sizes.get(name, 0) + line["bytes"] > limit_bytes:
            number += 1
            name = f"{base}-part{number}"
        made.setdefault(name, []).append(line)
        sizes[name] = sizes.get(name, 0) + line["bytes"]
    return made


def archive_problems(lines, files, never=()):
    """Why the check of the archives fails, as text: a file that the index does not hold, a line without its file,
    a file whose size is not that of its line, and a file that is in no archive by rule, the checkpoint among them.

    files maps a path to its size on the host. never holds the SHA-256 of every file that no
    archive may hold, and the suffixes of such files.
    """
    hashes, suffixes = {item for item in never if HEX.match(str(item))}, tuple(item for item in never if not HEX.match(str(item)))
    named = {line["file"]: line for line in lines}
    made = []
    if len(named) != len(lines):
        made.append("the index names a file twice")
    for name in sorted(set(files) - set(named)):
        made.append(f"{name} lies in the directory of an archive and the index holds no line of it")
    for name, line in sorted(named.items()):
        if name not in files:
            made.append(f"the index holds a line of {name}, and the file is not on this host")
        elif files[name] != line["bytes"]:
            made.append(f"{name} holds {files[name]} bytes on this host and {line['bytes']} in the index")
        if line["sha256"] in hashes or (suffixes and name.endswith(suffixes)):
            made.append(f"{name} is in no archive: the checkpoint of the suppressor and the engines are named by hash "
                        "and are no file of a dataset")
    return made


__all__ = ["AddendumRecordError", "check_study", "comparisons_of", "freeze_refusal", "record_of", "check_record",
           "frozen_threshold", "threshold_refusal", "mixed_points", "fits_spread", "claim_with_fits", "tallies_of",
           "checker_view", "check_row", "check_pair", "suppressor_rows", "pair_finding", "probe_reading",
           "probe_separation", "probe_run", "map_separation", "check_probe", "check_map", "timed_summary",
           "expectations_of", "carried_forward",
           "archive_names", "archive_problems"]
