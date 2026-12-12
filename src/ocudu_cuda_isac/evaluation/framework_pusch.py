"""The records of the Framework's receiver in the workshop paper, and what refuses them (implementation index I-10).

  ws-framework/v1     the study of the step: experiments/infocom_ws/framework/framework.json. The cell, the
                      uplink slot indices, the channel filters, the builder levels, the declared tolerances,
                      the stimulus of each comparison and the two workloads of the timed runner
  framework-run/v1    framework_run.json of a run: the revision of the Framework, the patch by hash, what was
                      fetched, the engines by hash with the host that lowered them, the decode of the unity
                      vector on every slot index, the control, and the label functional
  receiver-parity/v1  receiver_parity.json: the paired identifiers, the coverage with its denominators, the
                      error between the estimates of each pair of rows, and the revision of each stack
  framework-timed/v1  the record of one run of the timed runner, with its lines framework-call/v1

A run of the untimed replay supports no latency statement, and a record of it that carries one
is refused. A row of the timed runner carries call_timed beside tv_direct: it is refused with
timing_valid, with another fronthaul layout, and with an engine below TensorRT builder level 5.

The Python standard library alone: a checker of records runs on any host.
"""

import hashlib
import json
from pathlib import Path

STUDY_SCHEMA = "ws-framework/v1"
RUN_SCHEMA = "framework-run/v1"
PARITY_SCHEMA = "receiver-parity/v1"
TIMED_SCHEMA = "framework-timed/v1"
CALL_SCHEMA = "framework-call/v1"
SCHEDULE_SCHEMA = "framework-schedule/v1"
ENGINE_SCHEMA = "framework-engine/v1"
LABEL = "functional"
LAYOUT = "tv_direct"
TIMED_LABEL = "call_timed"
REFUSED_LABEL = "timing_valid"
TIMED_LEVEL = 5
FILTERS = ("free_energy_filter", "weighted_threshold_filter", "identity_filter")
TIMED_FILTER = "free_energy_filter"
MODES = ("stream", "graph")
WORKLOADS = ("vector", "grant")
MODULE_KIND = "module"
HOSTS = ("deepsig_ocudu", "aerial_framework")
STUDY_FIELDS = ("schema", "study", "step", "cell", "set", "slots", "filters", "default_filter", "levels", "tolerance",
                "framework", "stimuli", "timed", "frozen", "labels", "states")
RUN_FIELDS = ("schema", "run_id", "host", "label", "labels", "framework", "container", "engines", "stimuli", "unity",
              "control", "comparisons", "timed", "timing", "notes", "sha256")
PARITY_FIELDS = ("schema", "run_id", "host", "label", "labels", "stacks", "pairs", "fidelity", "rows", "timing", "sha256")
LATENCY_WORDS = ("latency", "service_ns", "deadline", "slack_ns", REFUSED_LABEL)


class FrameworkRecordError(ValueError):
    """A record of the Framework's receiver is refused. The message says why."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sealed(record):
    """A record with the hash of everything else in it."""
    record = {key: value for key, value in record.items() if key != "sha256"}
    return dict(record, sha256=sha256_of(record))


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and not set(value) - set("0123456789abcdef")


def _tolerance(value, name):
    if not isinstance(value, dict) or set(value) != {"absolute", "relative"} \
            or any(type(value[key]) not in (int, float) or value[key] < 0 for key in value):
        raise FrameworkRecordError(f"the tolerance {name} declares an absolute and a relative part, both at least zero")


# ---------------------------------------------------------------- the study
def check_study(study):
    """The study of the step on its own. Returns it."""
    if not isinstance(study, dict) or set(study) != set(STUDY_FIELDS) or study["schema"] != STUDY_SCHEMA:
        raise FrameworkRecordError(f"the study is no {STUDY_SCHEMA} object with exactly its fields")
    slots = study["slots"]
    if not isinstance(slots, list) or not slots or any(type(slot) is not int or not 0 <= slot < 20 for slot in slots) \
            or sorted(set(slots)) != slots:
        raise FrameworkRecordError("the study names its uplink slot indices once each, in order")
    if list(study["filters"]) != list(FILTERS) or study["default_filter"] != TIMED_FILTER:
        raise FrameworkRecordError(f"the channel filters of the rows are {', '.join(FILTERS)}, with {TIMED_FILTER} as the "
                                   "default of the pin")
    levels = study["levels"]
    if not isinstance(levels, dict) or set(levels) != {"tap", "timed"} or levels["timed"] != TIMED_LEVEL \
            or type(levels["tap"]) is not int or not 0 <= levels["tap"] <= 5:
        raise FrameworkRecordError(f"the study names the builder level of the tap and level {TIMED_LEVEL} for a timed engine")
    tolerance = study["tolerance"]
    if not isinstance(tolerance, dict) or set(tolerance) != {"control", "engine", "platforms"}:
        raise FrameworkRecordError("the study declares the tolerance of the control, of an engine against its reference "
                                   "and of two platforms")
    _tolerance(tolerance["control"], "control")
    _tolerance(tolerance["platforms"], "platforms")
    for name in ("estimates", "receiver"):
        _tolerance((tolerance["engine"] or {}).get(name), f"engine.{name}")
    if list(study["labels"]) != [LABEL, LAYOUT]:
        raise FrameworkRecordError(f"a run of this step carries the labels {LABEL} and {LAYOUT}")
    timed = study["timed"]
    if not isinstance(timed, dict) or list(timed.get("workloads", [])) != list(WORKLOADS) \
            or list(timed.get("modes", [])) != list(MODES) or timed.get("labels") != [LAYOUT, TIMED_LABEL] \
            or type(timed.get("warmup_calls")) is not int or timed["warmup_calls"] < 1 \
            or type(timed.get("releases")) is not int or timed["releases"] < 1:
        raise FrameworkRecordError("the timed runner names its two workloads in their order, both execution modes, its "
                                   f"warm-up calls, its releases and the labels {LAYOUT} and {TIMED_LABEL}")
    stimuli = study["stimuli"]
    if not isinstance(stimuli, dict) or "unity" not in stimuli or (stimuli["unity"] or {}).get("noise") is not None \
            or set((stimuli.get("unity_floor") or {}).get("noise") or {}) != {"snr_db", "seed"}:
        raise FrameworkRecordError("the study names its stimuli: the unity vector without noise among them, and the unity "
                                   "channel with a noise floor at a declared level and seed")
    return study


def load_study(path):
    try:
        return check_study(json.loads(Path(path).read_text(encoding="ascii")))
    except (OSError, ValueError) as error:
        if isinstance(error, FrameworkRecordError):
            raise
        raise FrameworkRecordError(f"{path} is no readable study: {error}") from None


# ---------------------------------------------------------------- engines and timed rows
def module_engine_refusal(engine):
    """Why an engine of the kind module cannot stand in a timed row of a grant, or None.

    Such an engine is the Framework's pusch_inner_rx with its soft bits filled up, with zeros, to
    the layout that the inner-receiver module of the pin declares. Its record proves that on the
    grid it was lowered on: it returned the declared shape, nothing that was added is other than
    zero, and the soft bits of the grant inside it decode to the transport block of the grant by
    the outer receiver of the pin. An engine without that proof is the receiver with something
    else behind it.
    """
    layout = engine.get("soft_bit_layout")
    if not isinstance(layout, dict) or not isinstance(layout.get("declared"), dict) \
            or not isinstance(layout.get("of_grant"), dict):
        return "an engine of the kind module names the layout that the module of the pin declares and that of its grant"
    declared, grant = layout["declared"], layout["of_grant"]
    wanted = [declared.get("data_symbols"), grant.get("subcarriers"), declared.get("layers"), declared.get("qam_bits")]
    if layout.get("returned") != wanted:
        return (f"the engine returned soft bits of the shape {layout.get('returned')} where the module of the pin "
                f"declares {wanted}")
    if layout.get("values_added_that_are_not_zero") != 0:
        return "what the engine adds behind the soft bits of its grant is not zero: it is not the receiver, unchanged"
    if not (layout.get("reference_decode") or {}).get("payload_equal"):
        return ("the soft bits of the grant inside the layout did not decode to its transport block on the grid the "
                "engine was lowered on")
    return None


def engine_refusal(engine, timed=False, workload=None):
    """Why an engine record cannot stand in a row, or None. A timed row needs TensorRT builder level 5.

    The engine of a timed row is the Framework's pusch_inner_rx, unchanged. On the workload grant
    it may be that receiver in the layout of the module of the pin, the kind module, with the
    proof that its record holds (module_engine_refusal): the module of the pin declares one shape
    of soft bits for every grant, and the receiver returns the shape of its grant.
    """
    if not isinstance(engine, dict) or engine.get("schema") != ENGINE_SCHEMA:
        return f"the engine is no {ENGINE_SCHEMA} record"
    files = engine.get("files")
    if not isinstance(files, dict) or not files or any(not _hash(item) for item in files.values()):
        return "the engine names no file by hash"
    if not isinstance(engine.get("gpu"), dict) or not engine["gpu"].get("name"):
        return "the engine does not name the GPU that it was lowered on"
    level = engine.get("builder_level")
    if not timed:
        return None if type(level) is int else "the engine names no builder level"
    if type(level) is not int:
        return "a timed row names the builder level of its engine, and this engine names none"
    if level < TIMED_LEVEL:
        return (f"the engine was lowered at builder level {level}, which the pin calls its debug level where it is 0: a "
                f"timed row needs level {TIMED_LEVEL}")
    kinds = ("receiver", MODULE_KIND) if workload == "grant" else ("receiver",)
    if engine.get("kind") not in kinds or engine.get("channel_filter") != TIMED_FILTER:
        return (f"a timed engine is the Framework's pusch_inner_rx, unchanged, with {TIMED_FILTER}: this one is the "
                f"{engine.get('kind')} with {engine.get('channel_filter')}")
    return module_engine_refusal(engine) if engine.get("kind") == MODULE_KIND else None


def timed_row_refusal(row):
    """Why a row of the timed runner is refused, or None.

    A row under call_timed carries tv_direct beside it and nothing of a fronthaul: the label
    timing_valid, or a fronthaul layout other than tv_direct, is refused, and so is an engine
    that names no builder level or one below 5.
    """
    labels = row.get("labels")
    if not isinstance(labels, list) or TIMED_LABEL not in labels:
        return f"a row of the timed runner carries the label {TIMED_LABEL}"
    if REFUSED_LABEL in labels:
        return (f"a row under {TIMED_LABEL} carries {REFUSED_LABEL}: the driver, the task scheduler and the fronthaul of "
                "the Framework did not execute")
    layout = (row.get("fronthaul") or {}).get("layout")
    if LAYOUT not in labels or layout != LAYOUT:
        return f"a row under {TIMED_LABEL} is fed at the input tensor, {LAYOUT}: this one names the fronthaul layout {layout!r}"
    if row.get("mode") not in MODES or row.get("workload") not in WORKLOADS:
        return "a row of the timed runner names its workload and its execution mode"
    engines = row.get("engines")
    if not isinstance(engines, list) or not engines:
        return "a row of the timed runner names its engine with the builder level"
    for engine in engines:
        refusal = engine_refusal(engine, timed=True, workload=row.get("workload"))
        if refusal:
            return refusal
    return None


# ---------------------------------------------------------------- the schedule and the calls of the runner
def schedule_text(releases):
    """The offered schedule as the runner reads it: the schema, then "index release_ns slot grid" per release."""
    lines = [SCHEDULE_SCHEMA]
    last = None
    for expected, item in enumerate(releases):
        index, release_ns, slot, grid = (item[name] for name in ("index", "release_ns", "slot", "grid"))
        if index != expected or (last is not None and release_ns < last) or min(release_ns, slot, grid) < 0:
            raise FrameworkRecordError("the releases of a schedule are numbered from zero and their times do not fall")
        last = release_ns
        lines.append(f"{index} {release_ns} {slot} {grid}")
    if len(lines) == 1:
        raise FrameworkRecordError("a schedule holds at least one release")
    return "\n".join(lines) + "\n"


def offered(slots, frame_slots, slot_ns, count, grids=None):
    """count releases at the uplink slots of the frames of a schedule: the pacing of the staged harness, for the runner.

    slots are the uplink slot indices of one frame of frame_slots slots of slot_ns each, in their
    order: the slot number in the frame is what an engine is lowered for. grids maps a slot index
    to the grids that its releases read in turn; without it every release reads the grid 0.
    """
    if not slots or list(slots) != sorted(set(slots)) or slots[0] < 0 or slots[-1] >= frame_slots:
        raise FrameworkRecordError(f"the uplink slot indices of a frame of {frame_slots} slots are named once each, in order")
    made, frame, turn = [], 0, {}
    while len(made) < count:
        for slot in slots:
            if len(made) == count:
                break
            held = (grids or {}).get(slot) or [0]
            made.append({"index": len(made), "release_ns": (frame * frame_slots + slot) * slot_ns,
                         "slot": slot, "grid": held[turn.get(slot, 0) % len(held)]})
            turn[slot] = turn.get(slot, 0) + 1
        frame += 1
    return made


def read_calls(path, releases=None, late_ns=None):
    """The lines of one run of the runner, reduced: every call in the order of release, counts with denominators.

    Service time is stated for the samples alone: a call whose CRC failed is counted and
    excluded. A call that started late is a sample with its lateness, and is never dropped.

    The count late is the count of the runner: every call that started after its release, by
    any time. A call that waits for its release starts some tens of nanoseconds after it, so that
    count says nothing of a call that was held back. A reader that states lateness names a
    threshold in nanoseconds as late_ns: the reduction then holds, beside the count of the
    runner, the calls whose start lies more than that behind their release, the threshold, and
    the lateness of every call as a distribution. Without a threshold the reduction is the one
    that step I-10 accepted, key for key.
    """
    if late_ns is not None and (type(late_ns) is not int or late_ns < 0):
        raise FrameworkRecordError("a lateness threshold is a count of nanoseconds, zero or more")
    try:
        lines = [json.loads(text) for text in Path(path).read_text(encoding="ascii").splitlines() if text.strip()]
    except (OSError, ValueError) as error:
        raise FrameworkRecordError(f"{path} holds no readable calls: {error}") from None
    for expected, line in enumerate(lines):
        if line.get("schema") != CALL_SCHEMA or line.get("index") != expected:
            raise FrameworkRecordError(f"the line {expected} of {path} is not the call of the release {expected}")
        if line["t_start_ns"] < line["t_release_ns"] or line["t_complete_ns"] < line["t_start_ns"]:
            raise FrameworkRecordError(f"the call {expected} started before its release or completed before its start")
        if line["sample"] != line["crc_ok"]:
            raise FrameworkRecordError(f"the call {expected} is a sample exactly where its CRC passed")
    if releases is not None and len(lines) != releases:
        raise FrameworkRecordError(f"the schedule holds {releases} releases, and the runner wrote {len(lines)} calls")
    service = sorted(line["service_ns"] for line in lines if line["sample"])

    def at(share):
        return service[min(int(share * (len(service) - 1)), len(service) - 1)] if service else None
    made = {"calls": len(lines), "samples": len(service), "crc_failed": sum(not line["crc_ok"] for line in lines),
            "late": sum(line["lateness_ns"] > 0 for line in lines),
            "largest_lateness_ns": max((line["lateness_ns"] for line in lines), default=0),
            "service_ns": {"p50": at(0.5), "p99": at(0.99), "max": service[-1] if service else None,
                           "min": service[0] if service else None}}
    if late_ns is not None:
        behind = sorted(line["lateness_ns"] for line in lines)

        def of(share):
            return behind[min(int(share * (len(behind) - 1)), len(behind) - 1)] if behind else None
        made.update(late_threshold_ns=late_ns, late_beyond_threshold=sum(value > late_ns for value in behind),
                    first_late_call=next((line["index"] for line in lines if line["lateness_ns"] > late_ns), None),
                    lateness_ns={"p50": of(0.5), "p99": of(0.99), "max": behind[-1] if behind else None})
    return made


# ---------------------------------------------------------------- the records of a run
def _no_latency(value, where="the record"):
    """A record of the untimed replay names no latency: refused wherever one stands."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key != "timed" and any(word in str(key) for word in LATENCY_WORDS):
                raise FrameworkRecordError(f"{where} carries the field {key}: a run of this step supports no latency "
                                           "statement")
            if key != "timed":
                _no_latency(item, where)
    elif isinstance(value, list):
        for item in value:
            _no_latency(item, where)
    elif isinstance(value, str) and value == REFUSED_LABEL:
        raise FrameworkRecordError(f"{where} carries the label {REFUSED_LABEL}: no fronthaul was exercised")


def check_run(record, study=None):
    """framework_run.json on its own, and against the study where one is given. Returns it."""
    if not isinstance(record, dict) or set(record) != set(RUN_FIELDS) or record["schema"] != RUN_SCHEMA:
        raise FrameworkRecordError(f"the record is no {RUN_SCHEMA} object with exactly its fields")
    if record["sha256"] != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise FrameworkRecordError("the record does not have the hash it names")
    if record["label"] != LABEL or record["labels"] != [LABEL, LAYOUT]:
        raise FrameworkRecordError(f"a run of this step carries the label {LABEL}, with {LAYOUT}")
    _no_latency({key: value for key, value in record.items() if key != "timing"}, "framework_run.json")
    framework = record["framework"]
    if not isinstance(framework, dict) or not framework.get("revision") or not _hash((framework.get("patch") or {}).get("sha256")) \
            or not isinstance(framework.get("fetched"), list):
        raise FrameworkRecordError("the record names the revision of the Framework, the patch by hash and what was fetched")
    host = record["host"]
    if not isinstance(host, dict) or not host.get("name") or not isinstance(host.get("gpu"), dict):
        raise FrameworkRecordError("the record names its host and the GPU that computed")
    engines = record["engines"]
    if not isinstance(engines, list) or not engines:
        raise FrameworkRecordError("the record names its engines")
    for engine in engines:
        refusal = engine_refusal(engine)
        if refusal:
            raise FrameworkRecordError(f"the engine {engine.get('name')}: {refusal}")
    unity = record["unity"]
    slots = (study or {}).get("slots") or sorted(int(slot) for slot in (unity or {}).get("slots", {}))
    held = (unity or {}).get("slots")
    if not isinstance(held, dict) or sorted(int(slot) for slot in held) != list(slots):
        raise FrameworkRecordError(f"the record holds the decode of the unity vector on every slot index: {list(slots)}")
    for slot, item in held.items():
        if type(item.get("payload_equal")) is not bool or not item.get("engine"):
            raise FrameworkRecordError(f"the decode of the slot index {slot} names its engine and says whether the "
                                       "transport block returned")
    control = record["control"]
    if not isinstance(control, dict) or type(control.get("within")) is not bool or not isinstance(control.get("coverage"), dict):
        raise FrameworkRecordError("the record holds the control of the port with its coverage")
    if not isinstance(record["timing"], str) or "no latency" not in record["timing"]:
        raise FrameworkRecordError("the record states that it supports no latency statement")
    return record


def run_passed(record):
    """Does a checked run close the step? Every slot index decoded through its engine, and the control held."""
    return all(item["payload_equal"] for item in record["unity"]["slots"].values()) and record["control"]["within"]


def check_parity(record):
    """receiver_parity.json on its own. Returns it."""
    if not isinstance(record, dict) or set(record) != set(PARITY_FIELDS) or record["schema"] != PARITY_SCHEMA:
        raise FrameworkRecordError(f"the record is no {PARITY_SCHEMA} object with exactly its fields")
    if record["sha256"] != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise FrameworkRecordError("the record does not have the hash it names")
    if record["label"] != LABEL or record["labels"] != [LABEL, LAYOUT]:
        raise FrameworkRecordError(f"a comparison of this step carries the label {LABEL}, with {LAYOUT}")
    _no_latency({key: value for key, value in record.items() if key != "timing"}, "receiver_parity.json")
    stacks = record["stacks"]
    if not isinstance(stacks, dict) or set(stacks) != set(HOSTS) or any(not (stacks[name] or {}).get("revision")
                                                                         for name in HOSTS):
        raise FrameworkRecordError("the record names the revision of each stack")
    if not isinstance(record["pairs"], list) or not record["pairs"]:
        raise FrameworkRecordError("the record holds at least one pair of rows")
    for pair in record["pairs"]:
        coverage = (pair or {}).get("coverage")
        if not isinstance(pair.get("id"), str) or not isinstance(pair.get("rows"), list) or len(pair["rows"]) != 2 \
                or not isinstance(coverage, dict) or not isinstance(pair.get("error"), dict):
            raise FrameworkRecordError("a pair names itself and its two rows and holds its coverage and its error")
        for name in ("first", "second", "paired", "compared", "no_common_support"):
            if type(coverage.get(name)) is not int or coverage[name] < 0:
                raise FrameworkRecordError(f"the coverage of the pair {pair['id']} states {name} as a count")
        if coverage["paired"] > min(coverage["first"], coverage["second"]) \
                or coverage["compared"] + coverage["no_common_support"] != coverage["paired"]:
            raise FrameworkRecordError(f"the counts of the pair {pair['id']} do not add up to their denominators")
    return record
