"""The logic of the page: one gui-frame/v1 object per kpi/v1 record (Sprint 4.5, selector live_gui).

A frame holds every string and every mark that the page draws for one record, so the page itself
decides nothing: gui/index.html puts a frame on the screen as it is. What the page shows is
therefore decided here, where a unit case can read it:

  null     a metric without a value prints "n/a" with its reason while no visit of the deployment
           has been counted. After the first visit it prints what the reason says in a word
           ("not sampled", "none yet"), with the reason beside it: never zero, and never "n/a"
  held     a value of the kind "visit" is drawn with the visit it was reduced from and its age.
           One of the kind "off" is drawn muted, with the scenario that it is held from
  stale    a panel is greyed exactly when the record lists a fault of the feed that concerns it.
           A transition and a wrap are planned and grey nothing
  marks    the timeline of the last 60 s marks every change of scenario, every wrap, every change
           of the presence decision (the score crossed its frozen threshold), every visit that
           ended with jobs beyond the allowance or with lost observations, and every fault
  truth    the evaluator overlay exists only in a page that was started with it

  window   the latency of one sensing window by owner, from values the stream holds: the
           acquisition (air time), the PUSCH service of the same visit (RAN), the time from the
           notification of the last record to the decision (ISAC), and what is left of the time
           after the last sample, which the stream does not split. The stream holds the value of
           a branch from the newest visit that produced it, so the page keeps the split of each
           scenario from the record that showed it, with its visit and its age

A frame is a function of the records of the stream up to its own and of nothing else: no clock
and no file is read here. The one exception is the name of the repository under the title. No file
of the code holds it: it is read once, when this module loads, from the "Repository:" field at the
head of the top-level README. Standard library only, and the record contract of the stream.
"""

from collections import deque
from pathlib import Path
import re

from ..telemetry import kpi

SCHEMA = "gui-frame/v1"
MODES = ("live", "replay", "fixture")
TITLE = "Receiver-conditioned ISAC on CUDA-OCUDU"
README, README_HEAD = Path(__file__).resolve().parents[3] / "README.md", 8


def repository(readme=README):
    """The name of the repository as the head of the README gives it, or the name of the checkout directory."""
    try:
        with open(readme, encoding="utf-8") as stream:
            head = "".join(line for _, line in zip(range(README_HEAD), stream))
    except (OSError, ValueError):
        head = ""
    named = re.search(r"\*\*Repository:\*\*\s*`([A-Za-z0-9._-]+)`", head)
    return named.group(1) if named else Path(readme).resolve().parent.name


REPOSITORY = repository()
NULL = "n/a"
TIMELINE_S = 60.0
PANELS = ("radio", "estimate", "sensing", "system", "timeline")
# Which panels a fault of the feed greys. A value that is too old greys the panel that shows it,
# a deployment that does not advance greys what its visits feed, a sampler that stopped the system.
VISIT_PANELS = ("radio", "estimate", "sensing")
OWNERS = (
    ("air", "Air time", "first to last contributing sample of the window: set by the frame structure"),
    ("ran", "RAN", "PUSCH service of the same visit: the CUDA PUSCH processor, start of the decode to its callback"),
    ("isac", "ISAC", "notification of the last record to the decision: ingest, kernels, model, detector"),
    ("rest", "Not split", "what is left after the last sample: the rest of the last slot, release to decode start "
                           "and the publication on the ring"))
NOT_SPLIT = (
    "The PUSCH service is one figure: the tap delivers the estimate when the processor has returned, so the channel "
    "estimator inside it is not timed.",
    "The rest of the last slot, the release to the start of the decode and the transport between the two processes "
    "are one remainder here: the stream holds no mark between them.",
    "Each part is a median of its own, so the parts do not add up exactly to the median of the whole.")
BRANCH_TITLES = {"cusense_like": "cuSense-like presence and location", "delay_doppler": "Delay-Doppler presence",
                 "fixture_trace": "Publication trace of the smoke fixture"}
RUNTIMES = {"native": "native core: CUDA kernels and a TensorRT engine, no Python in the process",
            "reference": "Python reference runtime", "off": "off",
            "fixture": "no sensor: the outcomes are those of the synthetic trace"}
STAGES = {"o3_executed": "the receiver's own estimate (O3)", "o2_pilot_ls": "the observer's pilot LS (O2)", "off": "off",
          "fixture": "the four scheduled updates of the fixture grid"}
RINGS = {"o3": "Receiver estimate (O3), exported by the read-only tap",
         "o2": "Observer pilot LS (O2), the parity reference",
         "feed": "Kept estimates replayed to the sensor"}
ARMS = {"dsp_only": "Receiver alone: CUDA PUSCH decode, no tap, no sensor",
        "capture_only": "Receiver with the estimate tap, records kept, no sensor",
        "ai_only": "Sensor alone on the kept estimates, no receiver",
        "concurrent": "Receiver and sensor together",
        "concurrent_reference": "Receiver and sensor together",
        "fixture": "Smoke replay of Sprint 0.3: four scheduled updates against a synthetic trace"}
SHARING = {"mps_default": "two MPS clients", "mps_priority": "two MPS clients, sensor at a lower priority",
           "mps_thread_pct": "two MPS clients, sensor with a thread share", "time_slicing": "time slicing, no MPS"}
FAULTS = {"consumer_exit": "sensor ended while the receiver runs", "consumer_restart": "sensor ended and started again"}
ENDS = {"manifest": "its manifest is written", "no_manifest": "it left no manifest", "signal": "its stream was signalled",
        "parent": "its runner is gone", "fixture": "the fixture was played"}
# What a metric without a value prints once a visit has been counted: the reason in a word.
REASONS = (("the host is not sampled", "not sampled"), ("is not part of this feed", "not sampled"),
           ("has ended yet", "none yet"), ("no visit is in flight", "between visits"),
           ("has published no decision", "no decision yet"), ("carries a score", "no score"),
           ("is not shown as live", "none recent"), ("no scenario of this deployment produces", "not produced"),
           ("not found", "not on this host"), ("no sample", "no sample"))


# ---------------------------------------------------------------- words and numbers
def us(value):
    """A time in microseconds as the page prints it, or None."""
    return None if value is None else f"{value:,.1f} us"


def of(numerator, denominator):
    return f"{numerator:,} of {denominator:,}"


def ago(seconds):
    """An age as the page prints it."""
    if seconds is None:
        return None
    seconds = max(float(seconds), 0.0)
    return f"{seconds:.0f} s ago" if seconds < 120 else f"{seconds / 60.0:.1f} min ago"


def missing(reason, starting):
    """What a metric without a value prints: "n/a" before the first visit, afterwards its reason in a word."""
    if starting:
        return NULL
    text = str(reason or "")
    for mark, word in REASONS:
        if mark in text:
            return word
    return "no value"


def cell(label, text, sub=None, tone="value"):
    """One line of a panel. tone: value, null, off, warn or bad."""
    return {"label": label, "text": text, "sub": sub, "tone": tone}


def absent(label, reason, starting):
    return cell(label, missing(reason, starting), reason or "no value", "null")


def spread(summary, unit="us"):
    """The median and the 99th percentile of a summary with their count: (text, sub), or (None, reason)."""
    if not summary or not summary.get("count"):
        return None, (summary or {}).get("undefined") or "no sample"
    count = summary["count"]
    text = f"{summary['p50']:,.1f} / {summary['p99']:,.1f} {unit}"
    sub = f"median and 99th percentile of {count:,} sample(s), largest {summary['max']:,.1f} {unit}"
    if not summary["resolved"]["p99"]:
        sub += f"; {count:,} sample(s) do not resolve a 99th percentile"
    return text, sub


def held(item, current=None):
    """How a value says where it comes from: {"kind", "text", "visit", "scenario", "age_s"}."""
    kind = item.get("kind")
    made = {"kind": kind, "visit": item.get("visit"), "scenario": item.get("scenario"), "age_s": item.get("age_s"),
            "text": None}
    if item.get("value") is None:
        made["text"] = None
    elif kind == "live":
        made["text"] = "live: sampled in this window"
    elif kind == "off":
        made["text"] = (f"off in {current or 'the scenario in effect'}: held from {item['visit']}, "
                        f"{ago(item['age_s'])}")
    else:
        made["text"] = f"from {item['visit']}, {ago(item['age_s'])}"
    return made


def tone_of(item):
    if item.get("value") is None:
        return "null"
    return "off" if item.get("kind") == "off" else "value"


def flat(value, prefix=""):
    """A nested object as dotted names, for the comparison of two scenarios."""
    if not isinstance(value, dict):
        return {prefix: value}
    made = {}
    for key in sorted(value):
        made.update(flat(value[key], f"{prefix}.{key}" if prefix else key))
    return made


def what_of(entry):
    """What a scenario runs, in words, from its arm and its axes."""
    axes, arm = entry.get("axes") or {}, entry.get("arm")
    text = ARMS.get(arm, f"arm {arm}")
    runtime = (axes.get("runtime") or {}).get("cusense_like")
    if arm in ("concurrent", "concurrent_reference", "ai_only") and runtime in ("native", "reference"):
        text += ", native sensing core" if runtime == "native" else ", Python reference sensor"
    if arm in ("concurrent", "concurrent_reference"):
        text += ", " + SHARING.get(axes.get("gpu_sharing"), str(axes.get("gpu_sharing")))
    if axes.get("fault") in FAULTS:
        text += "; " + FAULTS[axes["fault"]]
    return text


# ---------------------------------------------------------------- the page
class Page:
    """The page of one stream. frame(record) returns the gui-frame/v1 object of one kpi/v1 record.

    evaluator says whether the evaluator overlay exists in this page. mode is what the server
    reads: a deployment as it runs, a recorded stream or the fixture.
    """

    def __init__(self, evaluator=False, mode="live", timeline_s=TIMELINE_S):
        if mode not in MODES:
            raise kpi.KpiError("a page shows a stream that is live, a replay or the fixture")
        self.evaluator, self.mode, self.timeline_ns = bool(evaluator), mode, int(timeline_s * 1e9)
        self.reset()

    def reset(self):
        """Forget the stream: a replay that wraps starts its recording again."""
        self.axes, self.entries, self.points, self.marks = None, {}, deque(), deque()
        self.splits, self.before, self.totals, self.frames = {}, None, None, 0

    # ---- what the page keeps from one record to the next
    def _learn(self, record):
        if record.get("axes") is not None:
            self.axes = record["axes"]
            self.entries = {entry["name"]: entry for entry in self.axes.get("scenarios") or []}
        now, before = record["t_host_ns"], self.before
        scenario = (record.get("scenario") or {}).get("name")
        live = (record["sensing"].get("live") or {}).get("value") or {}
        last = live.get("last")
        radio = record["radio"].get("value")
        service = None
        if radio is not None and radio["backends"]:
            found = sorted(radio["backends"].items())[0][1]["service"]
            service = found["p50"] if found["count"] else None
        ring = ((record["system"].get("ring") or {}).get("o3") or {}).get("value")
        point = {"t": now, "seq": record["seq"], "scenario": scenario, "loop": record.get("loop"),
                 "phase": record["phase"], "visit": live.get("visit"),
                 "score": None if last is None else last["logit"],
                 "present": None if last is None else bool(last["present"]),
                 "threshold": None if last is None else last["threshold_logit"],
                 "service": service, "drops": None if ring is None else ring["ended"].get("dropped", 0)}

        def mark(kind, text):
            self.marks.append({"t": now, "seq": record["seq"], "kind": kind, "text": text})

        if before is not None:
            if scenario is not None and scenario != before["scenario"]:
                mark("scenario", scenario)
            if record.get("loop") is not None and before["loop"] is not None and record["loop"] > before["loop"]:
                mark("wrap", f"loop {record['loop']}")
            if point["present"] is not None and before["present"] is not None and point["visit"] == before["visit"] \
                    and point["present"] != before["present"]:
                mark("crossing", "the score crossed its threshold " + ("upwards: present" if point["present"]
                                                                        else "downwards: absent"))
        elif scenario is not None:
            mark("scenario", scenario)
        if record["state"] == "stale" and (before is None or not before["stale"]):
            mark("stale", "; ".join(item["fault"] for item in record["stale"]))
        for item in record.get("reduced") or []:
            counts = item.get("counts")
            if not counts:
                continue
            lost = {"job(s) beyond the allowance": counts.get("radio.jobs.overrun", 0) + counts.get("radio.jobs.unfinished", 0),
                    "release(s) skipped": counts.get("radio.jobs.skipped", 0),
                    "estimate(s) dropped": counts.get("observations.o3.dropped", 0),
                    "window(s) late or lost": sum(value for name, value in counts.items()
                                                  if name.startswith("sensing.") and name.rsplit(".", 1)[-1]
                                                  in ("late", "dropped", "missing") and ".windows." in name
                                                  and not kpi.needs_truth(name))}
            said = ", ".join(f"{count:,} {name}" for name, count in lost.items() if count)
            if said:
                mark("overload", f"{item['visit']}: {said}")
        for item in record.get("visit_ended") or []:
            if item.get("deployment_counts") is not None:
                self.totals = {"visit": item["visit"], "counts": item["deployment_counts"]}
        point["stale"] = record["state"] == "stale"
        self.points.append(point)
        self.before = point
        for held_points in (self.points, self.marks):
            while held_points and now - held_points[0]["t"] > self.timeline_ns:
                held_points.popleft()
        # The split of a window by owner, per scenario: the value of a branch and the radio headline of one visit.
        rows = {row["scenario"]: row for row in record.get("scenarios") or []}
        for branch, item in record["sensing"].items():
            if branch == "live" or item.get("value") is None:
                continue
            row = rows.get(item["scenario"]) or {}
            newest = row.get("last") or {}
            radio_line = None
            if newest.get("visit") == item["visit"] and newest.get("headline"):
                radio_line = newest["headline"].get("radio")
            self.splits.setdefault(branch, {})[item["scenario"]] = {
                "visit": item["visit"], "t_end": now - int(round(item["age_s"] * 1e9)), "value": item["value"],
                "service": None if radio_line is None else radio_line.get("service_us")}

    # ---- the header and the program of scenarios
    def _header(self, record, replay_loop, final):
        axes = self.axes or {}
        scenario = record.get("scenario") or {}
        state = record["state"]
        if self.mode == "fixture":
            badge = {"text": "Fixture", "tone": "warning", "detail": "the smoke outputs of Sprint 0.3: synthetic times and "
                                                                    "inputs, no receiver, no GPU and no model"}
        elif state == "stale":
            badge = {"text": "Stale", "tone": "critical", "detail": "; ".join(item["detail"] for item in record["stale"])}
        elif self.mode == "replay" or record["source"] == "replay":
            badge = {"text": "Replay", "tone": "neutral",
                     "detail": ("a recorded stream, replayed" if self.mode == "replay" else
                                "a stream that was derived from a finished deployment")
                     + ("" if replay_loop is None else f": replay loop {replay_loop}")}
        else:
            badge = {"text": "Live", "tone": "good", "detail": "the stream of a deployment as it runs"}
        facts = [{"label": "Run", "text": str(record["run_id"])},
                 {"label": "Operation", "text": str(record["operation"])},
                 {"label": "Loop", "text": "none yet" if record.get("loop") is None else str(record["loop"])},
                 {"label": "Phase", "text": record["phase"]},
                 {"label": "Record", "text": f"{record['seq']:,}"}]
        if replay_loop is not None:
            facts.append({"label": "Replay loop", "text": str(replay_loop)})
        notes = []
        if self.axes is None:
            notes.append("The first record of the stream was not read: the list of scenarios, the levels and the model "
                         "are not shown.")
        if axes.get("rehearsal"):
            notes.append("Rehearsal on a development host: the launcher is a double and the core its host twin. "
                         "Nothing of it is a showing.")
        levels, model, runtime, engine = axes.get("levels") or {}, axes.get("model") or {}, axes.get("runtime") or {}, \
            axes.get("engine") or {}
        setup = []
        if axes.get("levels_status"):
            said = f"Service levels {axes['levels_status']}"
            if levels.get("radio"):
                said += f": allowance {levels['radio'].get('allowance_us')} us"
                for branch, found in sorted((levels.get("sensing") or {}).items()):
                    said += f", {branch} deadline {found.get('deadline_us'):,} us"
            setup.append(said + ("" if axes["levels_status"] == "calibrated" else ". Nothing is graded against them."))
        if model:
            said = f"Model {model.get('entry')}"
            if model.get("artifact_sha256"):
                said += f" {str(model['artifact_sha256'])[:12]}"
            if model.get("threshold_logit") is not None:
                said += f", frozen threshold {model['threshold_logit']:+.3f}"
            setup.append(said)
        if runtime:
            setup.append(f"Sensing runtime on {runtime.get('device')}, engine {runtime.get('engine')}"
                         + ("" if not engine.get("precision") else f" ({engine['precision']})"))
        differs = []
        if scenario and self.entries and scenario.get("name") in self.entries:
            first = next(iter(self.entries.values()))
            mine, theirs = flat(self.entries[scenario["name"]].get("axes") or {}), flat(first.get("axes") or {})
            differs = [f"{key}: {mine.get(key)} (first: {theirs.get(key)})" for key in sorted(set(mine) | set(theirs))
                       if mine.get(key) != theirs.get(key)]
        return {"title": TITLE, "repository": REPOSITORY,
                "subtitle": "One DGX Spark. The CUDA PUSCH receiver and a native sensing core run as two MPS clients, "
                            "and the core reads the receiver's own channel estimate.",
                "badge": badge, "facts": facts, "setup": setup, "notes": notes,
                "scenario": None if not scenario else {
                    "name": scenario["name"], "position": scenario["position"] + 1, "of": scenario["of"],
                    "role": scenario.get("role"), "what": what_of(self.entries.get(scenario["name"], scenario)),
                    "differs": differs, "next": None if "ended" in record else record.get("next"),
                    "in_flight": bool(record.get("in_flight"))},
                "ended": None if "ended" not in record else {
                    "reason": record["ended"].get("reason"),
                    "text": "The deployment ended (" + ENDS.get(record["ended"].get("reason"),
                                                                 str(record["ended"].get("reason"))) + "). "
                            + ("The page waits for no further record." if final else "The recording starts again.")}}

    def _program(self, record, final):
        rows, current = [], (record.get("scenario") or {}).get("name")
        verdicts = {row["scenario"]: row for row in (record.get("ended") or {}).get("verdicts") or []}
        table = {row["scenario"]: row for row in record.get("scenarios") or []}
        names = list(self.entries) or [row["scenario"] for row in record.get("scenarios") or []]
        for position, name in enumerate(names):
            entry, row = self.entries.get(name, {"name": name}), table.get(name) or {}
            last, ended = row.get("last"), verdicts.get(name)
            headline = (last or {}).get("headline") or {}
            radio, sensing = headline.get("radio"), headline.get("sensing") or {}
            verdict = (ended or {}).get("verdict") or (last or {}).get("verdict")
            failed = (ended or {}).get("first_failed") or (last or {}).get("first_failed")
            figures, brief = [], []
            if radio is not None:
                if radio.get("decoded"):
                    figures.append({"label": "decoded", "text": of(*radio["decoded"])})
                figures.append({"label": "jobs within the allowance", "text": of(*radio["jobs_within_allowance"])})
                service = radio.get("service_us") or {}
                if service.get("count"):
                    figures.append({"label": "PUSCH service, median", "text": us(service["p50"])})
                    brief.append(f"PUSCH {us(service['p50'])}")
            for branch, found in sorted(sensing.items()):
                figures.append({"label": f"{branch} windows timely", "text": of(*found["timely"])})
                if found["latency_us"].get("count"):
                    figures.append({"label": f"{branch} latency, median", "text": us(found["latency_us"]["p50"])})
                    brief.append(f"{branch} {us(found['latency_us']['p50'])}")
            rows.append({
                "position": position + 1, "name": name, "role": entry.get("role"), "what": what_of(entry),
                "current": name == current and "ended" not in record, "next": name == record.get("next")
                and "ended" not in record and name != current,
                "visits": row.get("visits", 0), "functions": row.get("functions", 0), "fails": row.get("fails", 0),
                "verdict": None if verdict is None else {"text": verdict, "tone": "good" if verdict == "functions" else "critical"},
                "first_failed": failed, "visit": (last or {}).get("visit"),
                "age": None if last is None or last.get("age_s") is None else ago(last["age_s"]),
                "figures": figures, "brief": "medians: " + ", ".join(brief) if brief else None})
        tally = record.get("visits") or {}
        return {"operation": record["operation"], "rows": rows, "table_final": bool(final and "ended" in record),
                "tally": f"{tally.get('counted', 0):,} visit(s) counted: {tally.get('functions', 0):,} function, "
                         f"{tally.get('fails', 0):,} fail, {tally.get('interrupted', 0):,} interrupted",
                "caption": "One row per scenario, with its verdict, its counts and the first check that failed"
                if final and "ended" in record else
                "The deployment visits every scenario in this order and wraps from the last to the first"
                if record["operation"] == "continuous" else "The pass visits every scenario once, in this order"}

    # ---- the three tiles
    def _tiles(self, record, starting, window):
        current = (record.get("scenario") or {}).get("name")
        tiles = []
        item = record["radio"]
        value = item.get("value")
        if value is None or not value["backends"]:
            tiles.append({"key": "radio", "label": "Transport blocks decoded to the original bytes",
                          "value": missing(item.get("reason"), starting), "sub": item.get("reason") or "no block",
                          "tone": "null", "held": held(item, current)})
        else:
            name, backend = sorted(value["backends"].items())[0]
            decoded, scheduled, wrong = backend["outcomes"]["decoded"], backend["scheduled"], backend["payload_mismatch"]
            crc = backend["crc_pass"]
            tiles.append({"key": "radio", "label": "Transport blocks decoded to the original bytes",
                          "value": of(decoded, scheduled),
                          "sub": f"{name} PUSCH processor: CRC pass {of(crc['numerator'], crc['denominator'])}, "
                                 f"payload mismatch {wrong:,}",
                          "tone": "bad" if wrong else "warn" if decoded != scheduled else tone_of(item),
                          "held": held(item, current)})
        # The presence decision of the first branch: the live one of the visit in flight, or the last of a visit.
        branches = [name for name in record["sensing"] if name != "live"]
        live = record["sensing"].get("live") or {}
        last = (live.get("value") or {}).get("last")
        if not branches:
            tiles.append({"key": "sensing", "label": "Presence decision", "value": missing(None, starting),
                          "sub": "no scenario of this deployment runs a sensing branch", "tone": "null", "held": None})
        else:
            branch = branches[0]
            item = record["sensing"][branch]
            shown, source = (last, held(live, current)) if last is not None else \
                ((item.get("value") or {}).get("last"), held(item, current))
            whole = None if window is None or window["showcase"] is None else window["showcase"]
            latency = "" if whole is None else (f" Median latency {whole['total_text']} from the first sample in "
                                                f"{whole['scenario']}, deadline {window['deadline_text']}.")
            if shown is None:
                tiles.append({"key": "sensing", "label": f"Presence decision, {branch}",
                              "value": missing(item.get("reason") if item.get("value") is None else "no score", starting),
                              "sub": (item.get("reason") or "no scored decision in this visit") + "." + latency,
                              "tone": "null", "held": source})
            else:
                tiles.append({"key": "sensing", "label": f"Presence decision, {branch}",
                              "value": "Present" if shown["present"] else "Absent",
                              "sub": f"logit {shown['logit']:+.3f} against the frozen threshold "
                                     f"{shown['threshold_logit']:+.3f}." + latency,
                              "tone": "value" if last is not None else tone_of(item), "held": source})
        # The change in PUSCH service time between the receiver alone and the receiver beside the sensor.
        alone = next((name for name, entry in self.entries.items() if entry.get("arm") == "dsp_only"), None)
        beside = next((name for name, entry in self.entries.items()
                       if entry.get("arm") == "concurrent" and (entry.get("axes") or {}).get("fault") == "none"
                       and str((entry.get("axes") or {}).get("gpu_sharing", "")).startswith("mps")), None)
        table = {row["scenario"]: row for row in record.get("scenarios") or []}

        def service(name):
            line = (((table.get(name) or {}).get("last") or {}).get("headline") or {}).get("radio") or {}
            found = line.get("service_us") or {}
            return (found.get("p50"), table[name]["last"]["visit"]) if found.get("count") else (None, None)

        label = "PUSCH service time beside the sensor, against the receiver alone"
        if alone is None or beside is None:
            tiles.append({"key": "coexistence", "label": label, "value": missing(None, starting),
                          "sub": "the list of this deployment holds no pair of a receiver alone and a receiver beside "
                                 "the sensor", "tone": "null", "held": None})
        else:
            (first, first_visit), (second, second_visit) = service(alone), service(beside)
            if first is None or second is None:
                lacking = alone if first is None else beside
                reason = f"no visit of {lacking} has ended yet"
                tiles.append({"key": "coexistence", "label": label, "value": missing(reason, starting), "sub": reason,
                              "tone": "null", "held": None})
            else:
                tiles.append({"key": "coexistence", "label": label, "value": f"{second - first:+,.1f} us",
                              "sub": f"median {us(second)} in {second_visit} against {us(first)} in {first_visit}. Two "
                                     "visits of one deployment: recorded, not graded.",
                              "tone": "value", "held": None})
        return tiles

    # ---- the latency of a window by owner
    def _window(self, record, starting):
        branches = [name for name in record["sensing"] if name != "live"]
        if not branches:
            return None
        branch = branches[0]
        now, rows = record["t_host_ns"], []
        bound = ((self.axes or {}).get("feed") or {}).get("feed_max_age_s")
        deadline = None
        for name in (list(self.entries) or sorted(self.splits.get(branch, {}))):
            kept = self.splits.get(branch, {}).get(name)
            if kept is None:
                continue
            value, latency = kept["value"], kept["value"]["latency"]
            whole, deadline = latency["first_sample_to_decision"], value["deadline_us"]
            if not whole["count"]:
                continue
            air, after = latency["acquisition"]["p50"], latency["post_window"]["p50"]
            ran = kept["service"]["p50"] if kept["service"] and kept["service"].get("count") else None
            isac = latency["sensor_boundary"]["p50"] if latency["sensor_boundary"]["count"] else None
            left = after - (ran or 0.0) - (isac or 0.0)
            amounts = {"air": air, "ran": ran, "isac": isac, "rest": max(left, 0.0)}
            summed = sum(amount for amount in amounts.values() if amount is not None)
            behind = summed - air
            parts = [{"key": key, "owner": owner, "us": amounts[key], "text": us(amounts[key]),
                      "share": amounts[key] / summed if summed > 0 else 0.0,
                      "share_text": "none" if summed <= 0 else f"{100.0 * amounts[key] / summed:.1f} percent",
                      "after_share": None if key == "air" or behind <= 0 else amounts[key] / behind,
                      "after_share_text": None if key == "air" else "none" if behind <= 0 else
                      f"{100.0 * amounts[key] / behind:.1f} percent"}
                     for key, owner, _ in OWNERS if amounts[key] is not None]
            age = (now - kept["t_end"]) / 1e9
            states = value["windows"]["states"]
            note = []
            if ran is None:
                produces = (self.entries.get(name) or {}).get("produces") or []
                note.append("this record holds no PUSCH service of the visit" if "radio" in produces
                            else "no receiver in this scenario")
            if isac is None:
                note.append("this sensor marks no notification, so its part is not split")
            if left < 0:
                note.append(f"the medians of the PUSCH service and of the sensor exceed the median after the last "
                            f"sample by {us(-left)}: each is a median of its own")
            rows.append({
                "scenario": name, "what": what_of(self.entries.get(name, {"name": name})), "visit": kept["visit"],
                "held": f"from {kept['visit']}, {ago(age)}", "age_s": age, "old": bound is not None and age > bound,
                "total_us": whole["p50"], "total_text": us(whole["p50"]), "p99_text": us(whole["p99"]),
                "max_text": us(whole["max"]), "count": whole["count"], "after_us": after, "after_text": us(after),
                "parts": parts, "late": states["late"], "timely": of(states["timely"], value["windows"]["eligible"]),
                "note": "; ".join(note) or None})
        if not rows:
            item = record["sensing"][branch]
            return {"branch": branch, "title": BRANCH_TITLES.get(branch, branch), "rows": [], "showcase": None,
                    "deadline_us": None, "deadline_text": None, "scale_us": None, "legend": [], "not_split": [],
                    "empty": {"text": missing(item.get("reason"), starting),
                              "reason": item.get("reason") or "no window of this branch has been reduced yet"}}

        def rank(row):
            entry = self.entries.get(row["scenario"]) or {}
            axes = entry.get("axes") or {}
            return (entry.get("role") != "graded",
                    not (entry.get("arm") == "concurrent" and axes.get("fault") == "none"
                         and (axes.get("runtime") or {}).get(branch) == "native"), row["age_s"])

        showcase = min(rows, key=rank)
        status = (self.axes or {}).get("levels_status")
        return {"branch": branch, "title": BRANCH_TITLES.get(branch, branch), "rows": rows, "showcase": showcase,
                "deadline_us": deadline,
                "deadline_text": f"{deadline:,} us" + ("" if not status else f" ({status})"),
                "scale_us": float(max([deadline or 0.0] + [row["total_us"] for row in rows])),
                "legend": [{"key": key, "owner": owner, "what": what} for key, owner, what in OWNERS],
                "not_split": list(NOT_SPLIT), "empty": None}

    # ---- the path of one observation, stage by stage
    def _path(self, record, starting, window):
        """One figure per stage of the path of an observation, from the values this record holds."""
        current = (record.get("scenario") or {}).get("name")
        radio, ring = record["radio"], (record["system"].get("ring") or {}).get("o3")
        made = {}

        def put(key, text, sub=None, tone="value"):
            made[key] = {"text": text, "sub": sub, "tone": tone}

        value = radio.get("value")
        if value is None or not value["backends"]:
            for key in ("ingress", "dispatch", "pusch"):
                put(key, missing(radio.get("reason"), starting), radio.get("reason"), "null")
        else:
            jobs, where = value["jobs"], held(radio, current)["text"]
            name, backend = sorted(value["backends"].items())[0]
            put("ingress", f"{jobs['offered']:,} grids offered", where, tone_of(radio))
            put("dispatch", f"{of(jobs['states']['within_allowance'], jobs['offered'])} jobs within "
                            f"{value['allowance_us']} us", where, tone_of(radio))
            text, _ = spread(backend["service"])
            put("pusch", "no sample" if text is None else f"{us(backend['service']['p50'])} median service", where,
                tone_of(radio))
        if ring is None or ring.get("value") is None:
            reason = "no scenario of this deployment produces o3" if ring is None else ring.get("reason")
            for key in ("tap", "ring"):
                put(key, missing(reason, starting), reason, "null")
        else:
            found, where = ring["value"], held(ring, current)["text"]
            put("tap", f"{of(found['ended'].get('published', 0), found['eligible'])} estimates exported", where,
                tone_of(ring))
            put("ring", f"{found['ended'].get('dropped', 0):,} dropped"
                + ("" if found.get("depth_max") is None else f", deepest {found['depth_max']:,}"), where, tone_of(ring))
        row = None if window is None else window["showcase"]
        if row is None:
            reason = "no window of a sensing branch has been reduced yet" if window is None or window["empty"] is None \
                else window["empty"]["reason"]
            for key in ("core", "decision"):
                put(key, missing(reason, starting), reason, "null")
        else:
            part = next((item for item in row["parts"] if item["key"] == "isac"), None)
            put("core", "not split" if part is None else f"{part['text']} median, notification to decision", row["held"])
            put("decision", f"{row['timely']} windows in time", row["held"])
        return made

    # ---- the panels
    def _radio(self, record, starting):
        item = record["radio"]
        value = item.get("value")
        if value is None:
            return [absent("Transport blocks", item.get("reason"), starting)]
        rows, tone = [], tone_of(item)
        for name, backend in sorted(value["backends"].items()):
            crc, wrong = backend["crc_pass"], backend["payload_mismatch"]
            rows.append(cell(f"Blocks decoded to the original bytes, {name}",
                             of(backend["outcomes"]["decoded"], backend["scheduled"]),
                             f"CRC pass {of(crc['numerator'], crc['denominator'])}; payload mismatch {wrong:,}; block "
                             f"error rate " + ("undefined" if backend["block_error_rate"]["value"] is None
                                               else f"{backend['block_error_rate']['value']:.4f}"),
                             "bad" if wrong else tone))
            text, sub = spread(backend["service"])
            rows.append(cell(f"PUSCH service time, {name}", text or missing(sub, False), sub, tone if text else "null"))
            goodput = backend["goodput"]
            rows.append(cell(f"Receiver goodput, {name}",
                             "undefined" if goodput["bit_s"] is None else f"{goodput['bit_s'] / 1e6:,.2f} Mbit/s",
                             f"correct payload bits over {value['time_base']['seconds']:.3f} s, "
                             f"{value['time_base']['definition']}", tone))
            resident = backend["resident"]
            rows.append(cell(f"Frames on the GPU-resident path, {name}",
                             of(resident["numerator"], resident["denominator"]), None, tone))
        jobs = value["jobs"]
        states = jobs["states"]
        beyond = jobs["offered"] - states["within_allowance"]
        text, _ = spread(jobs["release_to_done"])
        rows.append(cell(f"Jobs within the allowance of {value['allowance_us']} us",
                         of(states["within_allowance"], jobs["offered"]),
                         f"{states['overrun']:,} beyond it, {states['skipped']:,} release(s) skipped, "
                         f"{states['unfinished']:,} unfinished; release to done " + (text or "without a sample")
                         + ". The limit is inclusive.", "warn" if beyond else tone))
        cold = value["cold_start"]
        first = sorted(cold["service_us"].items())[0][1] if cold["service_us"] else None
        rows.append(cell("Cold start, apart from every figure",
                         "no lead-in" if first is None else f"{us(first['first'])}, then {us(first['last'])}",
                         f"first and last of {cold['decodes']} decode(s) of the lead-in ahead of the schedule: no "
                         "release, no radio record and no sample of another figure", tone))
        return rows

    def _ring(self, stream, item, starting, current):
        """One line for the account of one observation stream: where its records ended."""
        label = RINGS.get(stream, stream)
        value = item.get("value")
        if value is None:
            return dict(absent(label, item.get("reason"), starting), held=held(item, current))
        ended, after, ring = value["ended"], value["after_publication"], value.get("ring") or {}
        other = ", ".join(f"{count:,} {name}" for name, count in sorted(ended.items())
                          if name not in ("published", "dropped") and count)
        sub = f"{ended.get('dropped', 0):,} dropped for lack of a free record" + (f"; {other}" if other else "")
        if after is not None:
            sub += (f"; after publication {after['released']:,} released, {after['reclaimed']:,} reclaimed, "
                    f"{after['pending']:,} pending")
        if value.get("depth_max") is not None:
            sub += f"; deepest {value['depth_max']:,}" + (f" of {ring['slot_count']:,} records" if ring.get("slot_count")
                                                           else " record(s)")
        if ring.get("memory_path"):
            sub += f"; {ring['memory_path']}"
        if ring.get("wait"):
            sub += f"; the consumer waits by {ring['wait']}"
        return dict(cell(label, f"{ended.get('published', 0):,} of {value['eligible']:,} published", sub,
                         "warn" if ended.get("dropped") and tone_of(item) == "value" else tone_of(item)),
                    held=held(item, current))

    def _estimate(self, record, starting, current):
        """The export of the receiver's own estimate (O3): the one thing of this panel that the stream holds."""
        item = (record["system"].get("ring") or {}).get("o3")
        if item is None:
            return [absent(RINGS["o3"], "no scenario of this deployment produces o3: the receiver's estimate is not "
                                        "exported", starting)]
        return [self._ring("o3", item, starting, current)]

    def _branch(self, branch, item, starting, current):
        entry = self.entries.get(item.get("scenario") or "", {})
        axes = entry.get("axes") or {}
        runtime = (axes.get("runtime") or {}).get(branch)
        stage = (axes.get("input_stage") or {}).get(branch)
        card = {"key": branch, "title": BRANCH_TITLES.get(branch, branch), "held": held(item, current),
                "tone": tone_of(item),
                "runtime": None if runtime is None else RUNTIMES.get(runtime, runtime),
                "input": None if stage is None else "on " + STAGES.get(stage, stage), "rows": []}
        value = item.get("value")
        if value is None:
            card["rows"] = [absent("Windows", item.get("reason"), starting)]
            return card
        tone, windows, latency = card["tone"], value["windows"], value["latency"]
        states = windows["states"]
        lost = states["late"] + states["dropped"] + states["missing"] + states["invalid"]
        card["rows"].append(cell("Windows decided in time", of(states["timely"], windows["eligible"]),
                                 f"{states['late']:,} late, {states['dropped']:,} dropped, {states['missing']:,} missing, "
                                 f"{states['invalid']:,} invalid; {windows['in_band']:,} within {value['band_logit']} of "
                                 "the threshold", "warn" if lost and tone == "value" else tone))
        text, sub = spread(latency["first_sample_to_decision"])
        card["rows"].append(cell(f"First contributing sample to decision, deadline {value['deadline_us']:,} us",
                                 text or missing(sub, False),
                                 sub + (f"; acquisition {us(latency['acquisition']['p50'])}, after the last sample "
                                        f"{us(latency['post_window']['p50'])} in the median; clock map "
                                        f"{value['clock_map']}" if text else ""), tone if text else "null"))
        text, sub = spread(latency["sensor_boundary"])
        card["rows"].append(cell("Notification of the last record to decision", text or missing(sub, False),
                                 sub + ("; the boundary of the cuSense paper" if text else
                                        ": this sensor marks no notification"), tone if text else "null"))
        last = value.get("last")
        if last is None:
            card["rows"].append(cell("Last decision of the visit", "no score", "no window of the visit was scored", "null"))
        else:
            place = "" if last.get("position_m") is None else \
                "; peak of the location grid at " + ", ".join(f"{float(part):.2f}" for part in last["position_m"]) + " m"
            card["rows"].append(cell("Last decision of the visit", "present" if last["present"] else "absent",
                                     f"logit {last['logit']:+.3f} against {last['threshold_logit']:+.3f}"
                                     + ("; inside the band of the threshold" if last.get("in_band") else "") + place, tone))
        return card

    def _live(self, record, starting, current):
        item = record["sensing"].get("live") or {}
        value = item.get("value")
        if value is None:
            return {"held": held(item, current), "tone": "null",
                    "rows": [absent("Decisions of the visit in flight", item.get("reason"), starting)]}
        rows = [cell("Decisions of the visit in flight", f"{value['decisions']:,}",
                     f"{value['scored']:,} scored, {value['present']:,} present; {value['window']['decisions']:,} in this "
                     f"window; {value['visit']}")]
        last = value.get("last")
        if last is None:
            rows.append(cell("Latest score", missing(value.get("last_reason"), False), value.get("last_reason"), "null"))
        else:
            rows.append(cell("Latest score", f"{last['logit']:+.3f}",
                             ("present" if last["present"] else "absent") + f", threshold {last['threshold_logit']:+.3f}, "
                             f"decided {ago(last['age_s'])}"))
        text, sub = spread(value["boundary"])
        rows.append(cell("Notification to decision so far", text or missing(sub, False), sub, "value" if text else "null"))
        return {"held": held(item, current), "tone": "value", "rows": rows}

    def _truth(self, record, current):
        """The evaluator overlay: what needs the truth of the entries. None unless this page was started with it."""
        group = record.get("evaluator")
        if not self.evaluator or group is None:
            return None
        cards = []
        for branch, item in sorted((group.get("sensing") or {}).items()):
            value = item.get("value")
            if value is None:
                cards.append({"key": branch, "held": held(item, current), "rows": [absent(branch, item.get("reason"), False)]})
                continue
            rows = []
            for scope in ("windows", "episodes"):
                found = value["presence"][scope]
                here, gone = found["timely_presence"], found["false_alert"]
                rows.append(cell(f"Timely presence by {scope[:-1]}", of(here["numerator"], here["denominator"]),
                                 "target-present " + scope + " with a timely positive decision"))
                bounds = found["false_alert_bounds"]
                rows.append(cell(f"False alerts by {scope[:-1]}", of(gone["numerator"], gone["denominator"]),
                                 f"between {bounds['at_least']:,} and {bounds['at_most']:,} with the band of the "
                                 f"threshold; {found['not_observed']:,} not observed"))
            error = value["position_error_m"]
            text, sub = spread(error, "m")
            rows.append(cell("Position error", text or "no sample",
                             (sub or "") + f"; {error.get('eligible', 0):,} eligible. Recorded beside the published "
                                           "figure and not graded.", "value" if text else "null"))
            cards.append({"key": branch, "title": BRANCH_TITLES.get(branch, branch), "held": held(item, current),
                          "rows": rows})
        return {"rule": group.get("rule"), "cards": cards}

    def _system(self, record, starting, current):
        system, rows = record["system"], []

        def sample(name):
            return system.get(name) or {"value": None, "reason": "the stream holds no such sampler"}

        item = sample("mps")
        if item["value"] is None:
            rows.append(absent("MPS clients", item.get("reason"), starting))
        else:
            clients = item["value"].get("clients") or []
            rows.append(cell("MPS clients", f"{item['value'].get('client_count', len(clients)):,}",
                             ("process " + ", ".join(str(pid) for pid in clients) if clients else "no client attached")
                             + f"; {len(item['value'].get('servers') or [])} server(s)"))
        item = sample("gpu")
        if item["value"] is None:
            rows.append(absent("GPU", item.get("reason"), starting))
        else:
            found = item["value"]
            parts = [f"{found[key]:.{places}f} {unit}" for key, unit, places in (
                ("utilization_pct", "percent", 0), ("power_w", "W", 1), ("temperature_c", "C", 0))
                if found.get(key) is not None]
            memory = None if found.get("memory_used_mib") is None else \
                f"{found['memory_used_mib']:,.0f} of {found.get('memory_total_mib') or 0:,.0f} MiB in use"
            lacking = found.get("not_reported") or []
            rows.append(cell("GPU", ", ".join(parts) or "no figure reported",
                             "; ".join(part for part in (memory, "the driver reports no " + ", ".join(lacking)
                                                         if lacking else None) if part) or None))
        item = sample("cpu")
        if item["value"] is None:
            rows.append(absent("PHY CPU set", item.get("reason"), starting))
        else:
            found = item["value"]
            rows.append(cell("PHY CPU set", f"{100.0 * found['load']:.1f} percent busy",
                             f"CPUs {found['cpus']}, busiest {100.0 * found['busiest']:.1f} percent, over "
                             f"{found['interval_s']:.2f} s"))
        item = sample("memory")
        if item["value"] is None:
            rows.append(absent("Host memory", item.get("reason"), starting))
        else:
            found = item["value"]
            rows.append(cell("Host memory", f"{found['available_mib']:,.0f} MiB available",
                             f"of {found['total_mib']:,.0f} MiB"))
        item = sample("thermal")
        if item["value"] is None:
            rows.append(absent("Temperature", item.get("reason"), starting))
        else:
            rows.append(cell("Temperature", f"{item['value']['max_c']:.1f} C at most",
                             f"{item['value']['zones']} zone(s), coolest {item['value']['min_c']:.1f} C"))
        item = sample("aggregator")
        if item["value"] is None:
            rows.append(absent("Aggregator of the stream", item.get("reason"), starting))
        else:
            found = item["value"]
            tick = found.get("tick_ms")
            rows.append(cell("Aggregator of the stream", f"{found['cpu_s']:.2f} s of CPU",
                             f"process {found['pid']} on the CPUs {', '.join(str(cpu) for cpu in found.get('cpus') or [])}"
                             + ("" if tick is None else f"; its last tick took {tick:.2f} ms")))
        for stream in ("o2", "feed"):
            item = (system.get("ring") or {}).get(stream)
            if item is not None:
                rows.append(self._ring(stream, item, starting, current))
        for branch, item in record["sensing"].items():
            if branch == "live":
                continue
            value = item.get("value")
            label = f"Inference time, {branch}"
            if value is None:
                rows.append(dict(absent(label, item.get("reason"), starting), held=held(item, current)))
                continue
            text, sub = spread(value["latency"]["device"])
            rows.append(dict(cell(label, text or missing(sub, False), sub, tone_of(item) if text else "null"),
                             held=held(item, current)))
        return rows

    def _timeline(self, record):
        now = record["t_host_ns"]
        points = list(self.points)
        threshold = next((point["threshold"] for point in reversed(points) if point["threshold"] is not None), None)
        return {"span_s": self.timeline_ns / 1e9, "threshold": threshold,
                "t": [round((point["t"] - now) / 1e9, 3) for point in points],
                "seq": [point["seq"] for point in points],
                "score": [point["score"] for point in points],
                "present": [point["present"] for point in points],
                "service": [point["service"] for point in points],
                "drops": [point["drops"] for point in points],
                "marks": [{"t": round((mark["t"] - now) / 1e9, 3), "seq": mark["seq"], "kind": mark["kind"],
                           "text": mark["text"]} for mark in self.marks],
                "series": [{"key": "score", "title": "Presence score of the visit in flight (logit), with its frozen "
                                                     "threshold", "unit": "logit"},
                           {"key": "service", "title": "PUSCH service time, median of the newest finished visit",
                            "unit": "us"},
                           {"key": "drops", "title": "Receiver estimates dropped in the newest finished visit",
                            "unit": "records"}]}

    def _stale(self, record):
        """The panels that the faults of the feed in this record grey, and why: {panel: detail}."""
        greyed = {}
        for item in record.get("stale") or []:
            fault, subject = item["fault"], str(item.get("subject") or "")
            if fault == "sampler":
                panels = ("system",)
            elif fault == "feed_age":
                panels = ("radio",) if subject == "radio" else ("estimate",) if subject.startswith("system.ring") else \
                    ("sensing",)
            else:
                panels = VISIT_PANELS + ("timeline",)
            for panel in panels:
                greyed.setdefault(panel, item["detail"])
        return greyed

    # ---- one frame
    def frame(self, record, event_id=None, replay_loop=None, final=None):
        """The frame of one kpi/v1 record. final: a reader waits for nothing behind it (default: the phase ended)."""
        self._learn(record)
        self.frames += 1
        starting = not (record.get("visits") or {}).get("counted")
        final = "ended" in record if final is None else bool(final)
        current = (record.get("scenario") or {}).get("name")
        greyed = self._stale(record)
        window = self._window(record, starting)
        radio_item = record["radio"]
        branches = [self._branch(branch, item, starting, current) for branch, item in record["sensing"].items()
                    if branch != "live"]

        def panel(name, title, **content):
            return dict({"title": title, "stale": name in greyed, "stale_detail": greyed.get(name)}, **content)

        feed = record.get("feed") or {}
        totals = None
        if self.totals is not None:
            counts = self.totals["counts"]
            decoded = sum(value for name, value in counts.items() if name.startswith("radio.tb.") and name.endswith(".decoded"))
            scheduled = sum(value for name, value in counts.items()
                            if name.startswith("radio.tb.") and name.endswith(".scheduled"))
            wrong = sum(value for name, value in counts.items()
                        if name.startswith("radio.tb.") and name.endswith(".payload_mismatch"))
            totals = {"visit": self.totals["visit"],
                      "text": f"Since the start of the deployment, up to {self.totals['visit']}: "
                              f"{of(decoded, scheduled)} blocks decoded to the original bytes, {wrong:,} with other "
                              f"bytes, {counts.get('radio.releases.offered', 0):,} releases offered"}
        return {
            "schema": SCHEMA, "id": record["seq"] if event_id is None else event_id, "seq": record["seq"],
            "run_id": record["run_id"], "t_host_ns": record["t_host_ns"], "mode": self.mode, "replay_loop": replay_loop,
            "state": record["state"], "source": record["source"], "phase": record["phase"],
            "operation": record["operation"], "final": final, "waiting": False,
            "header": self._header(record, replay_loop, final),
            "program": self._program(record, final),
            "tiles": self._tiles(record, starting, window),
            "window": window,
            "path": self._path(record, starting, window),
            "panels": {
                "radio": panel("radio", "Radio", held=held(radio_item, current), tone=tone_of(radio_item),
                               rows=self._radio(record, starting)),
                "estimate": panel("estimate", "Receiver estimate", rows=self._estimate(record, starting, current),
                                  notes=["The magnitude of the estimate across the band, its parity with the observer "
                                         "and the two maps are not in the kpi/v1 stream: the page draws none of them."]),
                "sensing": panel("sensing", "Sensing", branches=branches, live=self._live(record, starting, current),
                                 evaluator=self._truth(record, current)),
                "system": panel("system", "System", rows=self._system(record, starting, current)),
                "timeline": panel("timeline", f"Timeline, the last {self.timeline_ns / 1e9:.0f} s",
                                  **self._timeline(record))},
            "feed": {"stale": list(record.get("stale") or []), "faults": feed.get("faults"),
                     "text": ("The feed counted no fault" if not feed.get("faults") else
                              f"The feed counted {feed['faults']:,} fault(s)")
                     + ("" if feed.get("largest_age_s") is None else
                        f"; oldest held value {feed['largest_age_s']:.1f} s")
                     + ("" if feed.get("largest_transition_s") is None else
                        f", longest transition {feed['largest_transition_s']:.1f} s"),
                     "totals": totals},
            "evaluator_view": self.evaluator}


def waiting(mode, what, run_id=None):
    """The frame of a page whose stream holds no record yet: it says what it waits for and shows no figure."""
    return {"schema": SCHEMA, "id": None, "seq": None, "run_id": run_id, "t_host_ns": None, "mode": mode,
            "replay_loop": None, "state": "waiting", "source": None, "phase": None, "operation": None, "final": False,
            "waiting": True,
            "header": {"title": TITLE, "repository": REPOSITORY,
                       "subtitle": "One DGX Spark. The CUDA PUSCH receiver and a native sensing core run as two MPS "
                                   "clients, and the core reads the receiver's own channel estimate.",
                       "badge": {"text": "Waiting", "tone": "neutral", "detail": what},
                       "facts": [] if run_id is None else [{"label": "Run", "text": str(run_id)}], "setup": [],
                       "notes": [what], "scenario": None, "ended": None},
            "program": None, "tiles": [], "window": None, "path": None, "panels": None,
            "feed": {"stale": [], "faults": None, "text": what, "totals": None}, "evaluator_view": False}


def texts(frame):
    """Every string of a frame that the page prints as a value: what a reader of the screen can see.

    A unit case uses this to say that a page prints "n/a" or does not. Labels and reasons are
    not values and are not listed.
    """
    made = [tile["value"] for tile in frame.get("tiles") or []]
    panels = frame.get("panels") or {}
    for name in ("radio", "estimate", "system"):
        made += [row["text"] for row in (panels.get(name) or {}).get("rows") or []]
    sensing = panels.get("sensing") or {}
    for card in sensing.get("branches") or []:
        made += [row["text"] for row in card["rows"]]
    made += [row["text"] for row in (sensing.get("live") or {}).get("rows") or []]
    for card in (sensing.get("evaluator") or {}).get("cards") or []:
        made += [row["text"] for row in card["rows"]]
    window = frame.get("window") or {}
    if window.get("empty"):
        made.append(window["empty"]["text"])
    return made


def empty_panels(frame):
    """The panels of a frame that show nothing: no line, no card and no point."""
    panels, made = frame.get("panels") or {}, []
    for name in ("radio", "estimate", "system"):
        if not (panels.get(name) or {}).get("rows"):
            made.append(name)
    sensing = panels.get("sensing") or {}
    if not sensing.get("branches") and not (sensing.get("live") or {}).get("rows"):
        made.append("sensing")
    if not (panels.get("timeline") or {}).get("t"):
        made.append("timeline")
    return made
