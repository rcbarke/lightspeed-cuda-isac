#!/usr/bin/env python3
"""Double of an accepted Sprint 4.1 run for the rehearsal of the Sprint 4.2 driver, on a host without a GPU.

The stand-in is what the driver of Sprint 4.1 writes as a rehearsal
(tests/unit/test_mps_pacing_driver.py): every file of every launch verifies with the reader of
the sprint that defines it. One thing of it is no stand-in for a live run. Its receiver is paced
on the clock of one double, its records are stamped by the clock of another, and its sensor
replays an archive and stamps its decisions with the clock of this host. A latency between a
release and a decision of such a run means nothing.

reclock() puts the sensing side of a copy of such a run on the clock of its paced receiver: every
decision is stamped from the release of the slot that completed its window, by a fixed model of
the path behind it. No other file of a launch is changed, so every output still verifies, and
every latency of the scorecard has a known answer. The record of the run, mps_pacing.json, then
gets the interval that Sprint 4.1 reports for those decisions, from the release of the first slot
of a window to its decision, by the reducer of Sprint 4.1 itself, as its driver would have
written it for a run on one clock. The model of the path:

    job of the last slot starts              its release time, or what the receiver recorded
    estimate ready (O3)                      150.000 us after the job started
    pilot LS ready (O2)                        7.000 us after the job started
    published                                  0.800 us later (O3), 0.400 us (O2)
    native sensor notified                     0.400 us later
    submitted                                  1.000 us later
    ingest, kernels, engine                   13.000, 6.000 and 96.000 us
    decision collected and published          13.000 us later
    reference sensor (cuSense-like)          600.000 us to its window, 800.000 us to its decision
    delay-Doppler branch (reference)         700.000 us to its features, 300.000 us to its decision

A standalone replay has no receiver: a record of ring sequence n is ready 500 us after the one
before it, and the path behind it is the one above.

The functions below change one thing of a copy each, so that every check of the driver can be
shown to fail, or to count what it has to count:

    late_window        the decision of one window is published after its deadline
    early_decision     the decision of one window is published before its record was ready
    other_bytes        one decoded block has other bytes than the original, and the receiver calls it decoded
    stale_plan         a plan of the run was edited after the run
    other_record       the record of Sprint 4.1 names another count than its files give
    other_latency      the record of Sprint 4.1 names another latency than its files give
    swap_split         the entries of the run become held-out entries of their set
    not_accepted       the Sprint 4.1 driver graded the run as failed

It is not a test module: discovery skips it.
"""

import hashlib
import json
from pathlib import Path
import shutil

FEED_START_NS = 80_000_000_000
O3_READY_NS, O2_READY_NS = 150_000, 7_000
O3_PUBLISH_NS, O2_PUBLISH_NS = 800, 400
NOTIFY_NS, SUBMIT_NS, INGEST_NS, KERNELS_NS, ENGINE_NS, COLLECT_NS = 400, 1_000, 13_000, 6_000, 96_000, 13_000
REFERENCE_WINDOW_NS, REFERENCE_MODEL_NS = 600_000, 800_000
FEATURES_NS, HEAD_NS = 700_000, 300_000
# Behind the release of the last slot of a window, on the native runtime: the start of the job lies 40 ns
# after its release in the double of the receiver.
NATIVE_AFTER_START_NS = O3_READY_NS + O3_PUBLISH_NS + NOTIFY_NS + SUBMIT_NS + INGEST_NS + KERNELS_NS + ENGINE_NS + COLLECT_NS


def lines_of(path):
    return [json.loads(text) for text in Path(path).read_text(encoding="ascii").splitlines() if text.strip()]


def write_lines(path, lines):
    Path(path).write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")


def key_of(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def copy_run(run, where):
    """A copy of a stand-in run that a test may change. Its plans keep naming the stimulus where it was."""
    shutil.copytree(run, where, symlinks=True)
    return Path(where)


def _stamp(line, ready, publish_ns, native, extra=0):
    """Stamp one decision line from the time its last record was ready. Returns the publication time or None."""
    publish = ready + publish_ns
    line.update(t_ready_ns=ready, t_publish_ns=publish)
    scored = line["status"] == "ok"
    if "t_features_ns" in line:
        features = publish + FEATURES_NS
        line.update(t_features_ns=features, t_decision_ns=features + HEAD_NS + extra if scored else features)
    elif native:
        notify = publish + NOTIFY_NS
        line["t_window_ns"] = notify
        if scored:
            submit = notify + SUBMIT_NS
            ingest = submit + INGEST_NS
            kernels = ingest + KERNELS_NS
            engine = kernels + ENGINE_NS
            line["marks"] = {"t_notify_ns": notify, "t_submit_ns": submit, "t_ingest_ns": ingest, "t_kernels_ns": kernels,
                             "t_engine_ns": engine}
            line["t_decision_ns"] = engine + COLLECT_NS + extra
        else:
            line["t_decision_ns"] = notify
    else:
        window = publish + REFERENCE_WINDOW_NS
        line.update(t_window_ns=window, t_decision_ns=window + REFERENCE_MODEL_NS + extra if scored else window)
    return line["t_decision_ns"]


def reclock_launch(where, extra=None):
    """Put the decisions of one launch on the clock of its receiver, or of its feed. extra: {(file, scored index): ns}."""
    where, extra = Path(where), extra or {}
    releases = {}
    if (where / "native" / "pacing" / "releases.jsonl").is_file():
        releases = {key_of(line["opportunity_id"]): line for line in lines_of(where / "native" / "pacing" / "releases.jsonl")}
    for name, ready_ns, publish_ns in (("sensor", O3_READY_NS, O3_PUBLISH_NS), ("delay-doppler", O2_READY_NS, O2_PUBLISH_NS)):
        path = where / name / "decisions.jsonl"
        if not path.is_file():
            continue
        lines, scored = lines_of(path), 0
        for line in lines:
            trigger = line.get("trigger")
            if trigger is None:
                continue
            release = releases.get(trigger["opportunity"])
            if releases and (release is None or release["t_start_ns"] is None):
                continue
            ready = release["t_start_ns"] + ready_ns if releases else FEED_START_NS + 500_000 * trigger["sequence"]
            delay = extra.get((name, scored), 0) if line["status"] == "ok" else 0
            _stamp(line, ready, publish_ns, line.get("runtime") == "native", delay)
            scored += line["status"] == "ok"
        write_lines(path, lines)


def record_latency(run):
    """Write into the record of a run what the reducer of Sprint 4.1 gives for its decisions as they are now."""
    from ocudu_cuda_isac.episodes import mps_pacing as mp
    from ocudu_cuda_isac.sensing import cusense
    run = Path(run)
    record = json.loads((run / "mps_pacing.json").read_text(encoding="ascii"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="ascii"))
    whole = []
    for entry in manifest["launches"]:
        if entry["arm"] != "concurrent" or entry["control"] != "mps_default" or entry["fault"] is not None \
                or entry["warmup"] or entry["sharing"] != "mps" or entry["problems"]:
            continue
        where = run / entry["directory"]
        whole.append(mp.window_latency(mp.open_output(where / "native"), cusense.open_output(where / "sensor").scored))
    record["runtime"]["end_to_end"] = whole
    (run / "mps_pacing.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")


def reclock(run, extra=None):
    """Put the sensing side of every launch of a copy of a stand-in run on the clock of its receiver."""
    run, extra = Path(run), extra or {}
    for where in sorted((run / "arms").iterdir()):
        if where.is_dir():
            reclock_launch(where, extra.get(where.name))
    record_latency(run)
    return run


# ---------------------------------------------------------------- one change each
def late_window(run, launch="r0-concurrent", scored=1, late_ns=6_000_000):
    """Publish the decision of one scored window of one launch late_ns later than the model does."""
    reclock_launch(Path(run) / "arms" / launch, {("sensor", scored): late_ns})
    record_latency(run)


def early_decision(run, launch="r0-concurrent", scored=0):
    """Publish the decision of one scored window 1 ms before the record that completed it was ready."""
    reclock_launch(Path(run) / "arms" / launch, {("sensor", scored): -(NATIVE_AFTER_START_NS - O3_READY_NS) - 1_000_000})


def other_bytes(run, launch="r0-dsp_only", sequence=3):
    """One decoded block gets another first byte. The receiver's record still calls it decoded, with the new hash."""
    native = Path(run) / "arms" / launch / "native"
    records = lines_of(native / "radio" / "radio.jsonl")
    record = [item for item in records if item["opportunity_sequence"] == sequence][0]
    data = bytearray((native / "radio" / record["decoded_file"]).read_bytes())
    data[0] ^= 0xFF
    (native / "radio" / record["decoded_file"]).write_bytes(bytes(data))
    record["decoded_sha256"] = hashlib.sha256(bytes(data)).hexdigest()
    write_lines(native / "radio" / "radio.jsonl", records)
    report = json.loads((native / "native.json").read_text())
    for decode in report["opportunities"][sequence]["decodes"]:
        if decode["key"] == record["key"] and "decoded_sha256" in decode:
            decode["decoded_sha256"] = record["decoded_sha256"]
    (native / "native.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return record["key"]


def stale_plan(run):
    path = Path(run) / "plans" / "plan-tap.json"
    path.write_text(path.read_text(encoding="ascii") + "\n", encoding="ascii")


def other_record(run, arm="dsp_only"):
    path = Path(run) / "mps_pacing.json"
    record = json.loads(path.read_text(encoding="ascii"))
    record["arms"][arm][0]["radio"]["decoded"] += 1
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")


def other_latency(run, by_us=0.001):
    path = Path(run) / "mps_pacing.json"
    record = json.loads(path.read_text(encoding="ascii"))
    record["runtime"]["end_to_end"][0]["end_to_end"]["p99_us"] += by_us
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")


def not_accepted(run):
    path = Path(run) / "grade.json"
    grade = json.loads(path.read_text(encoding="ascii"))
    grade.update(judgment="fail", cases_passed=grade["cases"] - 1)
    path.write_text(json.dumps(grade, indent=2, sort_keys=True) + "\n", encoding="ascii")


def swap_split(run, scratch):
    """Make the entries of the run held-out entries: a copy of the split table with two groups exchanged."""
    path = Path(run) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="ascii"))
    scratch = Path(scratch)
    scratch.mkdir(parents=True)
    table = json.loads((Path(manifest["s35_run"]) / "split.json").read_text(encoding="ascii"))
    other = {"validation": "held_out", "held_out": "validation"}
    for row in table["episodes"]:
        row["group"] = other.get(row["group"], row["group"])
    table["groups"]["validation"], table["groups"]["held_out"] = table["groups"]["held_out"], table["groups"]["validation"]
    table["counts"]["validation"], table["counts"]["held_out"] = table["counts"]["held_out"], table["counts"]["validation"]
    (scratch / "split.json").write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="ascii")
    manifest["s35_run"] = str(scratch)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="ascii")
