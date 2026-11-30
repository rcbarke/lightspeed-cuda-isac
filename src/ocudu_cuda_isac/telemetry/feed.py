"""The feed of a deployment: what a kpi/v1 record holds at a tick (Sprint 4.4, selector kpi_stream).

A deployment is a loop of visits, and its tools write their records when a visit ends. A feed
therefore knows two kinds of things. What it samples now: the host, and the decisions that the
native sensor appends to its live file as it publishes them. And what a finished visit was
reduced to: every radio count, the service times, the accounts of the rings, the latency of a
window from its first contributing sample. A value of the second kind is shown at every tick
with the visit it came from and its age, and it enters no window and no count a second time.

This module is the rule and nothing else. It reads no file and no clock: a source tells it what
happened and when, and tick() returns the record of the window that ends at the given time.

    visit_started      the directory of a visit exists
    schedule_started   its producer announced the start of its offered schedule
    decisions          lines of the live file of its sensor became complete
    launch_ended       the record of its launch exists: every process of it has ended
    reduced            its raw files were counted, or could not be
    judged             its line of visits.jsonl exists: ended with a verdict, or interrupted
    deployment_ended   the manifest of the deployment exists, or the feed was told to end

  Phase       "starting" until the first visit has ended with a verdict; "running" while the
              launch of a visit is in flight; "transition" from the end of a launch to the
              start of the next; "ended" in the last record.
  Counted     a visit is counted when it ended with a verdict, whatever the verdict: its counts
              enter the sums of its loop and of the deployment once. A visit that was
              interrupted is in no count, and no value is held from it.
  Held        the newest counted visit that produced a group gives its value. Where the
              scenario in effect does not produce the group, the value is marked "off".
  Stale       a held value older than feed_max_age_s; the schedule of the next visit not
              started transition_max_ms after the one before it ended; a visit in flight
              without a verdict after visit_max_s; a sampler that delivered before and stopped.
              A fault is counted once when it begins. The end of a visit, a transition and a
              wrap are planned and are none.

Standard library only.
"""

from . import kpi
from .kpi import KpiError

NO_SAMPLE = "replay: the host is not sampled"
SAMPLERS = ("gpu", "mps", "cpu", "memory", "thermal", "aggregator")


def settings_for(start, settings=None):
    """The settings of the feed of one deployment: those given, those it froze, or the declared defaults."""
    if settings is None:
        settings = ((start.get("prepared") or {}).get("kpi") or {}).get("settings") or dict(kpi.DEFAULT_SETTINGS)
    return kpi.check_settings(settings)


class Feed:
    """The feed of one deployment. start is its demo-deployment/v1 object."""

    def __init__(self, start, settings=None, source="live"):
        if source not in kpi.SOURCES:
            raise KpiError("a feed follows a deployment as it runs, live, or a finished one, replay")
        try:
            self.run_id, self.operation = start["run_id"], start["operation"]
            listed = {entry["name"]: entry for entry in start["scenarios"]["list"]}
            self.entries = [listed[name] for name in start["visited"]]
            bounds = start["bounds"]
            self.transition_ns = int(bounds["transition_max_ms"] * 1e6)
            self.visit_ns = int(bounds["visit_max_s"] * 1e9)
            self.bounds_status = bounds["status"]
        except (KeyError, TypeError) as error:
            raise KpiError(f"the deployment names no {error}: a feed reads its list, its bounds and its operation") from None
        self.start, self.source, self.settings = start, source, settings_for(start, settings)
        self.age_ns = int(self.settings["feed_max_age_s"] * 1e9)
        self.silent_ns = int(self.settings["stale_timeout_s"] * 1e9)
        self.window = kpi.window_ns(self.settings)
        produced = {stream for entry in self.entries for stream in entry["streams"]["produces"]}
        self.branches = [branch for branch in kpi.BRANCHES if f"decisions.{branch}" in produced]
        self.rings = [stream for stream in kpi.STREAMS if stream in produced]
        self.radio = "radio" in produced
        self.seq, self.t_before, self.visits, self.order = 0, None, {}, []
        self.held, self.table = {}, {entry["name"]: {"visits": 0, "functions": 0, "fails": 0, "last": None}
                                     for entry in self.entries}
        self.totals = {"deployment": {}, "loops": {}}
        self.labeled = {"deployment": {}, "loops": {}}
        self.tally = {"started": 0, "counted": 0, "functions": 0, "fails": 0, "interrupted": 0, "not_reduced": 0}
        self.events = {"reduced": [], "visit_ended": [], "labeled_reduced": [], "labeled_ended": []}
        self.fault_count, self.by_fault, self.open = 0, dict.fromkeys(kpi.FAULTS, 0), set()
        self.largest = {"age_s": None, "transition_s": None, "visit_s": None}
        self.schedule_end, self.waiting, self.sampled = None, False, {}
        self.end, self.evaluator = None, False

    # ---------------------------------------------------------------- what a source tells
    def _visit(self, visit):
        try:
            return self.visits[visit]
        except KeyError:
            raise KpiError(f"the feed was told of the visit {visit!r} before it started") from None

    def visit_started(self, t, visit, loop, position, scenario):
        if visit in self.visits:
            raise KpiError(f"the visit {visit} started twice: no two visits share a directory")
        entry = next((item for item in self.entries if item["name"] == scenario), None)
        if entry is None:
            raise KpiError(f"the visit {visit} is of the scenario {scenario!r}, which the deployment does not visit")
        self.visits[visit] = {"visit": visit, "loop": loop, "position": position, "scenario": scenario, "entry": entry,
                              "t_started": t, "t_schedule": None, "t_schedule_end": None, "t_launch_end": None,
                              "t_judged": None, "reduction": None, "problem": None, "state": None, "verdict": None,
                              "first_failed": None, "schedule_seen": True,
                              "live": {"lines": 0, "scored": 0, "present": 0, "new": 0, "new_present": 0, "last": None,
                                       "t_last": None, "boundary": [], "device": []}}
        self.order.append(visit)
        self.tally["started"] += 1

    def schedule_started(self, t, visit):
        found = self._visit(visit)
        if found["t_schedule"] is not None:
            return
        found["t_schedule"] = t
        if self.schedule_end is not None and self.schedule_end[0] != visit:
            self._largest("transition_s", (t - self.schedule_end[1]) / 1e9)
        self.waiting = False

    def decisions(self, t, visit, lines):
        """Lines of the live file of a sensor: one decision each, written after its publication time."""
        live = self._visit(visit)["live"]
        for line in lines:
            live["lines"] += 1
            live["new"] += 1
            if line.get("status") != "ok" or not isinstance(line.get("score"), dict):
                continue
            verdict, place = line["decision"], line.get("location")
            decided = bool(verdict["present"])
            live["scored"] += 1
            live["present"] += decided
            live["new_present"] += decided
            notified = (line.get("marks") or {}).get("t_notify_ns")
            if notified is not None and line.get("t_decision_ns") is not None:
                live["boundary"].append((line["t_decision_ns"] - notified) / 1000.0)
            if line.get("infer_ns") is not None:
                live["device"].append(line["infer_ns"] / 1000.0)
            live["last"] = {"logit": line["score"]["logit"], "probability": line["score"].get("probability"),
                            "threshold_logit": verdict["threshold_logit"],
                            "margin": line["score"]["logit"] - verdict["threshold_logit"], "present": decided,
                            "position_m": None if place is None else list(place["position_m"]),
                            "cell": None if place is None else place.get("cell")}
            live["t_last"] = t

    def launch_ended(self, t, visit, t_schedule_end=None):
        found = self._visit(visit)
        if found["t_launch_end"] is not None:
            return
        if found["t_schedule"] is None:
            # No start of a schedule was seen in this visit: its launch ended, so its schedule lies behind the
            # feed. The transition into it ends here at the latest, and the one out of it starts here.
            self.schedule_started(t, visit)
            found["schedule_seen"] = False
        found["t_launch_end"] = t
        if found["t_schedule"] is not None:
            found["t_schedule_end"] = t if t_schedule_end is None else t_schedule_end
            self.schedule_end, self.waiting = (visit, found["t_schedule_end"]), True

    def reduced(self, t, visit, reduction=None, problem=None):
        found = self._visit(visit)
        if found["reduction"] is not None or found["problem"] is not None:
            raise KpiError(f"the visit {visit} was reduced twice")
        found["reduction"], found["problem"] = reduction, None if reduction is not None else (problem or "not reduced")
        item = {"visit": visit, "loop": found["loop"], "position": found["position"], "scenario": found["scenario"],
                "counts": None if reduction is None else reduction["counts"],
                "names": 0 if reduction is None else len(reduction["counts"]), "problem": found["problem"]}
        self.events["reduced"].append(item)
        if reduction is not None and reduction.get("labeled") is not None:
            self.evaluator = True
            self.events["labeled_reduced"].append({"visit": visit, "counts": reduction["labeled"],
                                                   "names": len(reduction["labeled"])})

    def judged(self, t, visit, state, verdict=None, first_failed=None):
        found = self._visit(visit)
        if found["state"] is not None:
            raise KpiError(f"the visit {visit} got its verdict twice: it would be counted twice")
        if found["t_launch_end"] is None:
            self.launch_ended(t, visit)
        found.update(t_judged=t, state=state, verdict=verdict, first_failed=first_failed)
        self._largest("visit_s", (t - found["t_started"]) / 1e9)
        counted = state == "ended"
        item = {"visit": visit, "loop": found["loop"], "position": found["position"], "scenario": found["scenario"],
                "state": state, "verdict": verdict, "first_failed": first_failed, "counted": counted,
                "reduced": found["reduction"] is not None, "live_decisions": found["live"]["lines"],
                "loop_counts": None, "deployment_counts": None}
        if not counted:
            self.tally["interrupted"] += 1
            self.events["visit_ended"].append(item)
            return
        self.tally["counted"] += 1
        self.tally["functions" if verdict == "functions" else "fails"] += 1
        row = self.table[found["scenario"]]
        row["visits"] += 1
        row["functions" if verdict == "functions" else "fails"] += 1
        reduction = found["reduction"]
        row["last"] = {"visit": visit, "verdict": verdict, "first_failed": first_failed,
                       "t_end": found["t_schedule_end"] or found["t_launch_end"],
                       "headline": None if reduction is None else headline(reduction["values"])}
        if reduction is None:
            self.tally["not_reduced"] += 1
        else:
            loop = self.totals["loops"].setdefault(found["loop"], {})
            kpi.add_counts(loop, reduction["counts"])
            kpi.add_counts(self.totals["deployment"], reduction["counts"])
            item.update(loop_counts=dict(sorted(loop.items())),
                        deployment_counts=dict(sorted(self.totals["deployment"].items())))
            if reduction.get("labeled") is not None:
                loop = self.labeled["loops"].setdefault(found["loop"], {})
                kpi.add_counts(loop, reduction["labeled"])
                kpi.add_counts(self.labeled["deployment"], reduction["labeled"])
                self.events["labeled_ended"].append({"visit": visit, "loop_counts": dict(sorted(loop.items())),
                                                     "deployment_counts": dict(sorted(self.labeled["deployment"].items()))})
            self._hold(found, reduction)
            # What a visit was reduced to is held where it is shown. The feed of a long deployment keeps no copy.
            found["reduction"] = {}
        self.events["visit_ended"].append(item)

    def _hold(self, found, reduction):
        """The newest counted visit that produced a group gives its value, under the place it has in a record."""
        produces, values = found["entry"]["streams"]["produces"], reduction["values"]
        at = found["t_schedule_end"] or found["t_launch_end"]
        keep = {"visit": found["visit"], "scenario": found["scenario"], "t_end": at}
        if "radio" in produces and values["radio"] is not None:
            self.held["radio"] = dict(keep, value=values["radio"])
        for branch, item in values["sensing"].items():
            if f"decisions.{branch}" in produces:
                self.held[f"sensing.{branch}"] = dict(keep, value=item)
                judged = (reduction.get("evaluator") or {}).get(branch)
                if judged is not None:
                    self.held[f"evaluator.sensing.{branch}"] = dict(keep, value=judged)
        for stream, item in values["observations"].items():
            if stream in produces:
                self.held[f"system.ring.{stream}"] = dict(keep, value=item)

    def deployment_ended(self, t, manifest=None, reason="manifest"):
        if self.end is None:
            self.end = {"t": t, "reason": reason, "manifest": manifest}

    def _largest(self, name, found):
        if self.largest[name] is None or found > self.largest[name]:
            self.largest[name] = found

    # ---------------------------------------------------------------- one record
    def in_flight(self):
        """The visit that started and has no verdict yet, or None."""
        last = self.visits[self.order[-1]] if self.order else None
        return last if last is not None and last["state"] is None else None

    def _faults(self, t):
        found = []
        flying = self.in_flight()
        if flying is not None and t - flying["t_started"] > self.visit_ns:
            found.append({"fault": "visit_duration", "subject": flying["visit"],
                          "detail": f"the visit {flying['visit']} has no verdict {(t - flying['t_started']) / 1e9:.1f} s "
                                    f"after it started, {self.visit_ns / 1e9:g} s declared ({self.bounds_status})"})
        if self.waiting and t - self.schedule_end[1] > self.transition_ns:
            found.append({"fault": "transition", "subject": self.schedule_end[0],
                          "detail": f"no schedule has started {(t - self.schedule_end[1]) / 1e9:.1f} s after the one of "
                                    f"{self.schedule_end[0]} ended, {self.transition_ns / 1e6:g} ms declared "
                                    f"({self.bounds_status})"})
        for place, held in sorted(self.held.items()):
            if t - held["t_end"] > self.age_ns:
                found.append({"fault": "feed_age", "subject": place,
                              "detail": f"{place} is held from {held['visit']} and is {(t - held['t_end']) / 1e9:.1f} s "
                                        f"old, {self.age_ns / 1e9:g} s declared ({self.settings['status']})"})
        for name, last in sorted(self.sampled.items()):
            if t - last > self.silent_ns:
                found.append({"fault": "sampler", "subject": name,
                              "detail": f"the sampler {name} delivered before and has delivered nothing for "
                                        f"{(t - last) / 1e9:.1f} s, {self.silent_ns / 1e9:g} s declared"})
        now = {(item["fault"], item["subject"]) for item in found}
        for fault, _ in sorted(now - self.open):
            self.fault_count += 1
            self.by_fault[fault] += 1
        self.open = now
        return found

    def _value(self, t, place, stream, entry):
        held = self.held.get(place)
        kind = "visit" if entry is None or stream in entry["streams"]["produces"] else "off"
        if held is None:
            reason = ("starting: no visit of this deployment has ended yet" if not self.tally["counted"] else
                      f"no visit that produces {stream} has ended yet")
            return kpi.value(kind, None, reason=reason)
        age = (t - held["t_end"]) / 1e9
        self._largest("age_s", age)
        return kpi.value(kind, held["value"], held["visit"], held["scenario"], age)

    def _live(self, t):
        flying = self.in_flight()
        if flying is None:
            return kpi.value("live", None, reason="no visit is in flight")
        live = flying["live"]
        if not live["lines"]:
            return kpi.value("live", None, reason=f"the visit {flying['visit']} has published no decision to a live file")
        last, why = live["last"], None
        if last is None:
            why = "no decision of the visit carries a score"
        elif t - live["t_last"] > self.silent_ns:
            last, why = None, (f"no decision for {(t - live['t_last']) / 1e9:.1f} s: a decision that is older than "
                               f"{self.silent_ns / 1e9:g} s is not shown as live")
        else:
            last = dict(last, age_s=(t - live["t_last"]) / 1e9)
        made = {"visit": flying["visit"], "scenario": flying["scenario"], "decisions": live["lines"],
                "scored": live["scored"], "present": live["present"],
                "window": {"decisions": live["new"], "present": live["new_present"]},
                "boundary": kpi.summary(live["boundary"]), "device": kpi.summary(live["device"]), "last": last,
                "last_reason": why}
        live["new"] = live["new_present"] = 0
        return kpi.value("live", made)

    def tick(self, t, samples=None):
        """The record of the window that ends at t. samples maps a sampler to {"value", "reason"}, or is None."""
        if self.t_before is not None and t < self.t_before:
            raise KpiError("the clock of a feed does not run backwards")
        ended = self.end is not None and self.end["t"] <= t
        flying = self.in_flight()
        newest = flying or (self.visits[self.order[-1]] if self.order else None)
        entry = None if newest is None else newest["entry"]
        if ended:
            phase = "ended"
        elif not self.tally["counted"]:
            phase = "starting"
        else:
            phase = "running" if flying is not None and flying["t_launch_end"] is None else "transition"
        for name, sample in (samples or {}).items():
            if sample.get("value") is not None:
                self.sampled[name] = t
        stale = [] if ended else self._faults(t)
        position = None if newest is None else newest["position"]
        following = self.entries[0]["name"] if newest is None else self.entries[(position + 1) % len(self.entries)]["name"]
        record = {
            "schema": kpi.SCHEMA, "run_id": self.run_id, "seq": self.seq, "t_host_ns": t,
            "window_s": self.window / 1e9 if self.t_before is None else (t - self.t_before) / 1e9,
            "state": "stale" if stale else self.source if self.source == "replay" else "live", "source": self.source,
            "stale": stale, "operation": self.operation, "loop": None if newest is None else newest["loop"],
            "phase": phase,
            "scenario": None if newest is None else {"name": entry["name"], "position": position, "of": len(self.entries),
                                                      "role": entry["role"], "arm": entry["arm"]},
            "visit": None if newest is None else newest["visit"], "in_flight": flying is not None, "next": following,
            "radio": self._value(t, "radio", "radio", entry) if self.radio else
            kpi.value("off", None, reason="no scenario of this deployment produces radio"),
            "sensing": {branch: self._value(t, f"sensing.{branch}", f"decisions.{branch}", entry)
                        for branch in self.branches},
            "system": {}, "visits": dict(self.tally), "scenarios": self._table(t),
            "feed": {"faults": self.fault_count, "by_fault": dict(self.by_fault), "largest_age_s": None,
                     "largest_transition_s": self.largest["transition_s"], "largest_visit_s": self.largest["visit_s"]}}
        record["sensing"]["live"] = self._live(t)
        for name in SAMPLERS:
            sample = (samples or {}).get(name)
            record["system"][name] = kpi.value("live", None, reason=NO_SAMPLE if samples is None else
                                               "the sampler is not part of this feed") if sample is None else \
                kpi.value("live", sample.get("value"), reason=sample.get("reason") or "the sampler gave no value")
        record["system"]["ring"] = {stream: self._value(t, f"system.ring.{stream}", stream, entry)
                                    for stream in self.rings}
        if self.seq == 0:
            record["axes"] = self._axes()
        if self.events["reduced"]:
            record["reduced"] = self.events["reduced"]
        if self.events["visit_ended"]:
            record["visit_ended"] = self.events["visit_ended"]
        if self.evaluator:
            record["evaluator"] = {
                "view": "finished_visits",
                "rule": "joined to the truth of the entries after the decisions of a finished visit were logged",
                "sensing": {branch: self._value(t, f"evaluator.sensing.{branch}", f"decisions.{branch}", entry)
                            for branch in self.branches}}
            if self.events["labeled_reduced"]:
                record["evaluator"]["reduced"] = self.events["labeled_reduced"]
            if self.events["labeled_ended"]:
                record["evaluator"]["visit_ended"] = self.events["labeled_ended"]
        record["feed"]["largest_age_s"] = self.largest["age_s"]
        if ended:
            record["ended"] = self._ended()
        self.events = {name: [] for name in self.events}
        self.seq, self.t_before = self.seq + 1, t
        return record

    def _table(self, t):
        made = []
        for entry in self.entries:
            row = self.table[entry["name"]]
            last = row["last"]
            made.append({"scenario": entry["name"], "visits": row["visits"], "functions": row["functions"],
                         "fails": row["fails"],
                         "last": None if last is None else {
                             "visit": last["visit"], "verdict": last["verdict"], "first_failed": last["first_failed"],
                             "age_s": None if last["t_end"] is None else (t - last["t_end"]) / 1e9,
                             "headline": last["headline"]}})
        return made

    def _axes(self):
        prepared = self.start.get("prepared") or {}
        return {"operation": self.operation, "list_sha256": self.start.get("scenarios_sha256"),
                "levels_status": self.start.get("levels_status"), "levels": prepared.get("levels"),
                "model": prepared.get("model"), "runtime": prepared.get("runtime"), "engine": prepared.get("engine"),
                "profile": prepared.get("profile"), "registry": prepared.get("axes"),
                "rehearsal": prepared.get("rehearsal"),
                "scenarios": [{"name": entry["name"], "arm": entry["arm"], "role": entry["role"], "axes": entry["axes"],
                               "produces": entry["streams"]["produces"]} for entry in self.entries],
                "bounds": {"transition_max_ms": self.transition_ns / 1e6, "visit_max_s": self.visit_ns / 1e9,
                           "status": self.bounds_status},
                "feed": self.settings, "faults": dict(kpi.FAULTS)}

    def _ended(self):
        manifest = self.end["manifest"]
        return {
            "reason": self.end["reason"],
            "deployment": None if manifest is None else {
                "ended": manifest.get("ended"), "exit_status": manifest.get("exit_status"),
                "visits": {key: (manifest.get("visits") or {}).get(key)
                           for key in ("launched", "counted", "functions", "fails", "interrupted")}},
            "verdicts": [{"scenario": entry["name"], "visits": self.table[entry["name"]]["visits"],
                          "functions": self.table[entry["name"]]["functions"], "fails": self.table[entry["name"]]["fails"],
                          "verdict": None if self.table[entry["name"]]["last"] is None
                          else self.table[entry["name"]]["last"]["verdict"],
                          "first_failed": None if self.table[entry["name"]]["last"] is None
                          else self.table[entry["name"]]["last"]["first_failed"]} for entry in self.entries],
            "visits": dict(self.tally),
            "counts": {"deployment": dict(sorted(self.totals["deployment"].items())),
                       "loops": {str(loop): dict(sorted(found.items()))
                                 for loop, found in sorted(self.totals["loops"].items())}},
            "labeled": None if not self.evaluator else {"deployment": dict(sorted(self.labeled["deployment"].items()))},
            "feed": {"records": self.seq + 1, "faults": self.fault_count, "by_fault": dict(self.by_fault),
                     "largest_age_s": self.largest["age_s"], "largest_transition_s": self.largest["transition_s"],
                     "largest_visit_s": self.largest["visit_s"],
                     "bounds": {"feed_max_age_s": self.settings["feed_max_age_s"],
                                "transition_max_ms": self.transition_ns / 1e6, "visit_max_s": self.visit_ns / 1e9,
                                "stale_timeout_s": self.settings["stale_timeout_s"]}},
            "cost": None}


def headline(values):
    """What a table of scenarios shows of one visit: a few numbers of its values, each with its count."""
    made = {"radio": None, "sensing": {}}
    radio = values.get("radio")
    if radio is not None:
        name, backend = next(iter(sorted(radio["backends"].items())), (None, None))
        made["radio"] = {"jobs_within_allowance": [radio["jobs"]["states"]["within_allowance"], radio["jobs"]["offered"]],
                         "skipped": radio["jobs"]["states"]["skipped"], "backend": name,
                         "decoded": None if backend is None else [backend["outcomes"]["decoded"], backend["scheduled"]],
                         "service_us": None if backend is None else {key: backend["service"][key]
                                                                     for key in ("count", "p50", "p99")}}
    for branch, found in (values.get("sensing") or {}).items():
        whole = found["latency"]["first_sample_to_decision"]
        made["sensing"][branch] = {"timely": [found["windows"]["states"]["timely"], found["windows"]["eligible"]],
                                   "missing": found["windows"]["states"]["missing"],
                                   "latency_us": {key: whole[key] for key in ("count", "p50", "p99")}}
    return made
