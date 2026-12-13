"""Stand-ins for the unit gate of implementation index I-16 (selector study_campaign).

The collection is sessions of scripts/run_workshop.py on two hosts, hours of them, and its
acceptance follows them once. A unit case therefore takes the step through that act on a copy
(rule 51 of the testing page): a tree under a temporary directory with the records of protocol
W as the tree holds them, frozen, the lists as they were frozen, the files of the runner, and
a profile for a reference host and for a station. The sessions on it are those of the runner
itself: its preflight, its order, its warm-up, its three repetitions, its lines, its session
records and its attempts, and behind them its commands files, take and index. Nothing of the
runner is copied or stood in for.

What is not the host's is what a unit starts. The site of this module answers every command
of the frozen lists and writes what the tool of that step leaves:

  a decide step   written by scripts/ws_stage.py itself, by its class Decision, on scores that
                  this module makes up: the files of scores and the summary are those of the tool
  a stage         written here, with the fields that the tool of its build step writes, read in
                  its source at the tree of this step: close_replay of scripts/stage_matrix.py,
                  of scripts/context_matrix.py and of scripts/source_stage.py, stage_scan of
                  scripts/stage_controls.py, and the adapters of scripts/ws_stage.py for the
                  further sources, the released SRS chain, the second receiver, the runtime
                  pair and a session of the station
  a driver        a grade record and raw records with the fields that the readers of the levels take
  the host state  a host-state/v1 record with the fields of scripts/host_state.py, hashed by it

No host has shown a record of a stage to this module. The quick check of the step runs every
reader on the rehearsal that a host holds, and is the first to read real ones (rule 46).

Turned off, each by this module and named here (line 11 of the split): the lock of rule G5,
the receipts and the state of MIG (answered by the site, as in the double of I-15); Git (a
double of the driver's seam); the clock (a counter); and the inputs of a unit by hash, since
the sets and the kept jobs that the protocol holds by hash are on no development host:
cp.inputs_of is replaced for the length of a session by one that names the files of a unit
by their hash and its sets and kept jobs by the hash of the protocol. The cases of I-15 hold
the function itself.
"""

import argparse
import contextlib
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import collection as col  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import host_state as hs  # noqa: E402
import run_workshop as runner  # noqa: E402
import ws_campaign_double as base  # noqa: E402
import ws_collection as tool  # noqa: E402
import ws_stage as stage  # noqa: E402

RECORDS = base.RECORDS
SPARK, STATION = "unit-spark", "unit-station"
GPUS = {SPARK: "NVIDIA GB10", STATION: "NVIDIA GB300"}
HEAD = "c0ffee" * 6 + "c0ff"
ENTRIES = {"training": 4, "validation": 2, "held_out": 1}
WINDOWS = {"validation": 8, "held_out": 4}
SOURCES = ("ssb", "pdsch_dmrs", "pdcch_dmrs", "pucch_dmrs", "csi_rs", "prs")
BACKENDS = ("host", "cuda")
CHECKS = ("native_adapter.py", "native_core.py", "native_du.py")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="ascii")
    return path


def blob(path, text="records\n"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")
    return path


def lines_file(path, rows):
    return blob(path, "".join(json.dumps(row) + "\n" for row in rows))


# ---------------------------------------------------------------- a tree
def tree(root, frozen=True):
    """The tree of the collection under root: the records as this tree holds them, or the draft they were frozen from."""
    root = Path(root)
    shutil.copytree(ROOT / RECORDS, root / RECORDS)
    # What a collection leaves in the tree is not of a tree that starts one (line 9 of the split). A recorded
    # decision of the owner stays: it names the bytes of a file of the runner that this copy takes from the tree.
    for left in (cp.DATASET_FILE, col.SUMMARY_FILE):
        (root / RECORDS / left).unlink(missing_ok=True)
    lists = cp.load_json(root / RECORDS / cp.LISTS_FILE)
    for name in sorted({name for unit in lists["units"] for name in unit["inputs"].get("files") or []}
                       | set(runner.RUNNER_FILES)):
        if not (root / name).is_file():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, root / name)
    if not frozen:
        protocol = json.loads((root / RECORDS / ws.PROTOCOL_FILE).read_text(encoding="ascii"))
        draft = ws.draft_of(protocol)
        draft["engines"] = protocol["engines"]    # a rehearsal runs on a host whose engines the draft holds
        (root / RECORDS / ws.PROTOCOL_FILE).write_text(json.dumps(draft, indent=2) + "\n", encoding="ascii")
    for host, gpu in GPUS.items():
        base.profile(root, host, "spark" if host == SPARK else "station", gpu)
    return root


def seal_of(root):
    records = ws.Records(Path(root) / RECORDS)
    return cp.check_frozen(records.protocol, (Path(root) / RECORDS / ws.CELLS_FILE).read_bytes())


def inputs_by_name(unit, lists, protocol, root, data_root="data/episodes", row_hash=cp.file_sha256):
    """The inputs of a unit where no set and no kept job is on the host: its files by hash, the rest by name."""
    made = {f"set:{name}": protocol["sets"][name]["sha256"] for name in unit["inputs"].get("sets") or []}
    made.update({f"kept:{name}": cp.sha256_of(lists["kept"][name]) for name in unit["inputs"].get("kept") or []})
    made.update({f"file:{name}": cp.file_sha256(Path(root) / name) for name in unit["inputs"].get("files") or []})
    return made


# ---------------------------------------------------------------- what the tools of the steps leave
def stand_stage_matrix(run, site):
    out, captures = run.job / run.cell, []
    for role in run.roles:
        name = f"{role}-00"
        for stream in ("o2", "o3"):
            blob(out / "records" / name / f"consumer-{stream}" / "records.bin", f"{run.unit['id']} {name} {stream}\n")
        write(out / "records" / name / "capture.json", {"name": name, "role": role})
        captures.append({"name": name, "role": role, "episodes": [f"{role}-{index}" for index in range(ENTRIES[role])],
                         "opportunities": 96, "decodes": {"decoded": 96, "planned": 96}, "records": {"o2": 96, "o3": 96},
                         "same_windows": True, "plan_sha256": "0" * 64, "seconds": {"replay": 1.0, "windows": 1.0}})
        for arm in ("o2", "o3"):
            blob(out / "samples" / "cusense_like" / arm / f"{role}.jsonl", f"{run.unit['id']} {arm} {role}\n")
    write(out / "replay.json", {
        "schema": "domain-replay/v1", "cell": run.cell,
        "set": {"set_id": "unit", "entries": {role: ENTRIES[role] for role in run.roles}}, "captures": captures,
        "decodes": {"decoded": 96 * len(captures), "planned": 96 * len(captures)},
        "windows": {role: {"expected": 8 * ENTRIES[role], "complete": 8 * ENTRIES[role]} for role in run.roles}})


def stand_stage_controls(run, site):
    out = run.job / run.cell
    for role in run.roles:
        blob(out / "samples" / "delay_doppler" / "p1" / "o2" / f"{role}.jsonl", f"{run.unit['id']} {role}\n")
    write(out / "oracle" / "p1.json", {role: [] for role in run.roles})
    write(out / "stage_fidelity.json", {"by": {}, "group": "training and validation"})
    write(out / "scan.json", {
        "schema": "controls-scan/v1", "cell": run.cell,
        "captures": [{"name": f"{role}-00", "role": role, "seconds": 1.0} for role in run.roles],
        "windows": {tag: {role: {"expected": 4 * ENTRIES[role], "closed": 4 * ENTRIES[role]} for role in run.roles}
                    for tag in ("p1", "p8")}})


def stand_source_stage(run, site):
    out, parts = run.job / run.cell, []
    aside = site.set_aside.get(run.unit["id"], 0)
    for role in run.roles:
        name = f"{role}-000"
        blob(out / "replay" / name / "out" / "o1.bin", f"{run.unit['id']} {name}\n")
        part = {"name": name, "role": role, "occasions": 64, "tool_status": 0,
                "backends": {backend: {"estimated": 64, "dropped": 0} for backend in BACKENDS}}
        write(out / "replay" / name / "part.json", part)
        parts.append(part)
    record = {"schema": "source-replay/v1", "cell": run.cell, "groups": list(run.roles),
              "entries": {role: ENTRIES[role] for role in run.roles},
              "occasions": {role: {"of": 64, "replayed": 64} for role in run.roles}, "parts": parts,
              "backends": {backend: {"estimated": 64 * len(parts), "dropped": 0} for backend in BACKENDS},
              "not_replayed": []}
    if aside:
        record["launches"] = {"allowed": 3, "set_aside": [{"part": parts[-1]["name"], "directory": "launches/x.launch-1",
                                                           "backends": {}} for _ in range(aside)]}
    write(out / "replay.json", record)


def stand_further_stage(run, site):
    out = run.job / run.cell
    for source in SOURCES:
        samples = {}
        for role in run.roles:
            blob(out / source / "replay" / f"{role}-000" / "o2.bin", f"{source} {role}\n")
            path = blob(out / source / "campaign" / "samples" / f"{role}.jsonl", f"{source} {role}\n")
            samples[role] = {"file": str(path.relative_to(out)), "sha256": cp.file_sha256(path), "windows": 4 * ENTRIES[role]}
        write(out / source / "replay.json", {"state": "replayed", "groups": list(run.roles)})
        write(out / source / "campaign" / "windows.json", {"schema": "ws-source-windows/v1", "cell": run.cell,
                                                            "source": source, "state": "formed", "reason": None,
                                                            "groups": list(run.roles), "samples": samples})


def stand_context_matrix(run, site):
    out, held = run.job / run.cell, site.patterns(run)
    samples = {}
    for role in run.roles:
        samples[role] = {}
        for chosen in held[role]:
            name = f"{role}-00-{chosen}"
            for stream in ("o2", "o3"):
                blob(out / "records" / name / f"consumer-{stream}" / "records.bin", f"{name} {stream}\n")
            write(out / "records" / name / "capture.json", {"name": name, "role": role, "pattern": chosen})
            blob(out / "samples" / role / f"{chosen}.jsonl", f"{name}\n")
            samples[role][chosen] = {"file": f"samples/{role}/{chosen}.jsonl", "histories": 6 * ENTRIES[role],
                                     "eligible": 8 * ENTRIES[role], "target_present": 3 * ENTRIES[role],
                                     "target_absent": 3 * ENTRIES[role]}
    write(out / "replay.json", {"schema": "context-replay/v1", "cell": run.cell,
                                "set": {"entries": {role: ENTRIES[role] for role in run.roles}},
                                "decodes": {"decoded": 10, "planned": 10},
                                "placement": {"records": 10, "at_offset": 10, "faults": 0}, "samples": samples})


def stand_framework_replay(run, site):
    out, filters, captures = run.job / run.cell, list(run.step["filters"]), []
    for role in run.decided:
        name = f"{role}-00"
        write(out / "records" / name / "capture.json", {"name": name, "role": role})
        captures.append({"name": name, "role": role, "episodes": [name], "opportunities": 576, "limit": 0,
                         "seconds": {"replay": 1.0, "windows": 1.0}})
        for chosen in filters:
            for stream in ("o2", "o3"):
                blob(out / "records" / name / "import" / chosen / f"consumer-{stream}" / "records.bin", f"{name} {chosen}\n")
            for arm in ("o2", "o3"):
                blob(out / "framework" / chosen / "samples" / "cusense_like" / arm / f"{role}.jsonl", f"{chosen} {arm}\n")
    write(out / "framework.json", {"schema": "ws-framework-unit/v1", "cell": run.cell, "filters": filters,
                                   "arms": ["o2", "o3"], "groups": list(run.decided), "captures": captures,
                                   "label": ["functional"]})


def stand_baseline(run, site):
    for role in run.decided:
        out = run.job / role / run.cell
        blob(out / "trace" / "negatives" / "srs_iq.trace", f"{role}\n")
        lines_file(out / "decisions" / "i16-entry.jsonl", [{"window": 0}])
        blob(out / "chain" / "samples" / "i32" / f"{role}.jsonl", f"{role}\n")
        write(out / "baseline.json", {
            "schema": "ws-baseline-unit/v1", "unit": run.unit["id"], "cell": run.cell, "group": role,
            "arms": {"as_shipped": {"state": "blocked", "reason": "the SDK asks for intervals of 128 occasions"},
                     "at_point": {"state": "decided"}},
            "controls": {"ta_none": {"state": "decided"}, "ta_window_median": {"state": "decided"}},
            "intervals": {"i4": {"state": "blocked", "occasions": 4, "targets": {}},
                          "i16": {"state": "decided", "occasions": 16, "targets": {"entry": {"pfa": 0.01}, "common": None}}},
            "chain": {"i32": {"windows": 2 * ENTRIES[role]}},
            "time_of_arrival": {"backend": "cuda", "from_the_other_backend": {"occasions": 0, "of": 64}},
            "counts_that_differ_from_the_kept_job": [], "searched": False,
            "graded": bool(run.found["graded"] and role == "held_out")})


def stand_runtime(run, site):
    captures = [{"capture": f"{role}-00", "role": role, "offered": 288, "native": {}, "reference": {}, "comparison": {}}
                for role in run.decided]
    write(run.job / run.cell / "runtime.json", {"schema": "ws-runtime-pair/v1", "cell": run.cell,
                                                "groups": list(run.decided), "captures": captures, "problems": []})


def raw_records(directory, staged=True, gnb=True, samples=4):
    """Raw records with the fields that the readers of the levels take, under names of run directories that they read."""
    directory = Path(directory)
    if staged:
        where = directory / "staged_harness-mps_default"
        lines_file(where / "radio" / "radio.jsonl", [{"backend": "cuda", "timing": {"service_us": 240.0 + index,
                                                                                   "first_use": False}}
                                                     for index in range(samples)])
        lines_file(where / "submissions.jsonl", [{"repeat": 0, "status": "ok",
                                                  "marks": {"t_ready_ns": 1000, "t_decision_ns": 141000 + index}}
                                                 for index in range(samples)])
    if gnb:
        where = directory / "du_gnb-monolithic_100-mps_default"
        lines_file(where / "radio.jsonl", [{"t_deliver_ns": 0, "t_complete_ns": 340000 + index} for index in range(samples)])
        lines_file(where / "submissions.jsonl", [{"repeat": 0, "status": "ok",
                                                  "marks": {"t_ready_ns": 1000, "t_decision_ns": 321000 + index}}
                                                 for index in range(samples)])


def stand_m3_session(run, site):
    raw_records(run.job / "sessions" / "s1")
    write(run.job / "session.json", {"schema": "ws-station-session/v1", "session": "s1", "state": site.gpu_state,
                                     "kind": "session", "directory": "sessions/s1"})


STAGES = {"stage_matrix": stand_stage_matrix, "stage_controls": stand_stage_controls, "source_stage": stand_source_stage,
          "further_stage": stand_further_stage, "context_matrix": stand_context_matrix,
          "framework_replay": stand_framework_replay, "baseline": stand_baseline, "runtime": stand_runtime,
          "m3_session": stand_m3_session}


def decide(run, site):
    """One decide step, written by the class of scripts/ws_stage.py that writes it on a host, on made-up scores."""
    made = stage.Decision(run, run.step["adapter"])
    if made.done():
        return
    adapter = run.step["adapter"]
    held = site.patterns(run) if adapter == "context" else None
    for role in run.decided:
        count = WINDOWS[role]
        windows = [f"{role}-w{index}" for index in range(count)]
        labels = [index % 2 for index in range(count)]
        pairs = [f"{role}-p{index // 2}" for index in range(count)]
        arms = held[role] if held else (run.step.get("arms") or ["o2", "o3"])
        for arm in arms:
            scores = [round(0.25 * index + (0.5 if label else -0.5), 6) for index, label in enumerate(labels)]
            threshold = 0.1
            if (run.unit["id"], adapter, arm) in site.tied:
                # Two windows at the score of the threshold: more than the lists allow, in both groups.
                scores[0] = scores[2] = threshold
            kept = {"windows": list(windows), "scores": list(scores)} if role == "validation" else None
            drift = site.drift.get((run.unit["id"], adapter, arm))
            if drift and role == "validation":
                scores = [value + drift for value in scores]
            made.add("fit-a", {"id": f"unit-{run.cell}-{adapter}-a", "sha256": "ab" * 32}, arm, role, windows, labels, pairs,
                     scores, threshold, "a threshold of the unit gate", kept)
    facts = {"kept": "results/runs/unit"}
    if held:
        facts.update(patterns={role: list(held[role]) for role in run.decided},
                     expected={role: {} for role in run.decided})
    made.close(facts)


# ---------------------------------------------------------------- the host
class Site(base.Site):
    """Everything that the runner and the tool of this step ask of a machine, answered from what a case set."""

    def __init__(self, host=SPARK, state="full_device"):
        super().__init__(host, state)
        self.head = HEAD
        self.adverse = {}        # {unit: [repetition]}: launches that end with a failed check that the step declares
        self.fail_first = {}     # {unit: n}: the first n launches of a unit fail
        self.set_aside = {}      # {unit: n}: launches of the SRS replay that its record names as set aside
        self.drift = {}          # {(unit, adapter, arm): value}: validation scores that lie off the kept ones
        self.tied = set()        # {(unit, adapter, arm)}: rows with two windows at the score of their threshold
        self.without_marks = set()   # units whose driver leaves no raw record
        self.temperature = 41
        self.said = []

    def now(self):
        """A counter as a stamp of a record: a second later with every question, and a valid time however late."""
        self.ticks += 1
        return (datetime(2026, 12, 14, tzinfo=timezone.utc) + timedelta(seconds=self.ticks)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # -- the state of the host
    def report(self, utc=None):
        settings = {"kernel": "unit", "governors": {"performance" if self.quiet else "powersave": "0-19"},
                    "compute_clients": [], "graphics_clients": [], "desktop_session": [],
                    "phy_cpu_set": {"cpus": "0-3", "origin": "stated by the caller"}}
        self.temperature += 1
        made = {"schema": hs.SCHEMA, "recorded_utc": utc or self.now(), "hostname": self.name, "settings": settings,
                "readings": {"thermal_zones": [{"zone": "thermal_zone0", "type": "cpu", "celsius": 44.5},
                                               {"zone": "thermal_zone1", "type": "gpu", "celsius": float(self.temperature)}],
                             "gpu_temperature": f"{self.temperature} C"}}
        made["state_sha256"] = hs.state_hash(made)
        made["quiet_host"] = hs.quiet_host(made)
        return made

    def read_host(self):
        return self.report()

    def host_state(self, root, directory, phy_cpus):
        if not self.recorded:
            return False, False, "the record was not written"
        hs.write(self.report(), Path(directory) / col.START_STATE_FILE)
        return True, self.quiet, "quiet" if self.quiet else "the governor is powersave"

    # -- every command
    def run(self, command, log, timeout, root, env=None):
        command = [str(word) for word in command]
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text(" ".join(command) + "\n")
        name = Path(command[1]).name if len(command) > 1 else ""
        if name == "host_state.py":
            if command[2] == "record":
                hs.write(self.report(), command[command.index("--output") + 1])
                return 0, "host_state: wrote the record"
            return (0 if self.quiet else 1), "host_state: " + ("quiet host" if self.quiet else "not a quiet host")
        if name in CHECKS:
            return (1, "the receipt does not verify") if name in self.bad_checks else (0, "verified")
        if name == "ws_stage.py":
            return self.step(command, Path(root))
        if "--output-dir" in command:
            return self.driver(command)
        return 127, f"the site of the unit gate answers no command {command[:2]}"

    def patterns(self, run):
        study = json.loads((ROOT / tool.PATTERN_STUDY).read_text(encoding="ascii"))["patterns"]
        seen = [name for name, item in study.items() if not item.get("held_out")]
        return {role: list(seen if role in ws.OPEN_GROUPS else study) for role in run.roles}

    def step(self, command, root):
        words = dict(zip(command[2::2], command[3::2]))
        unit = words["--unit"]
        self.launched.append(unit)
        if self.fail_first.get(unit, 0) > 0:
            self.fail_first[unit] -= 1
            return 2, f"ws_stage: the tool of {unit} said no"
        args = argparse.Namespace(lists=Path(words["--lists"]), unit=unit, step=int(words["--step"]),
                                  job=Path(words["--job"]), units=Path(words["--units"]), entries=words["--entries"],
                                  protocol=words.get("--protocol"), quick=False)
        run = stage.Run(args, self.said.append, root)
        run.job.mkdir(parents=True, exist_ok=True)
        if run.step["kind"] == "decide":
            decide(run, self)
        else:
            STAGES[run.step["adapter"]](run, self)
        return 0, f"ws_stage: {unit} step {args.step} ({run.step['adapter']}): done"

    def driver(self, command):
        out = Path(command[command.index("--output-dir") + 1])
        name = out.parent.name                     # the run of the attempt: i15-w1-<unit>-r<rep>a<attempt>
        unit = name.split("-", 2)[2].rsplit("-", 1)[0]
        repetition = int(name.rsplit("-r", 1)[1].split("a")[0])
        self.launched.append(unit)
        if self.fail_first.get(unit, 0) > 0:
            self.fail_first[unit] -= 1
            return 1, f"the driver of {unit} said no"
        if unit not in self.without_marks:
            raw_records(out, staged=out.name == "memory_paths", gnb=out.name == "split_profiles")
        results = [{"case": "controls", "check": "decodes", "passed": True, "detail": "every block decoded"}]
        adverse = repetition in self.adverse.get(unit, [])
        if adverse:
            detail = ("beside the receiver: 50 of 56 windows were submitted" if out.name == "memory_paths"
                      else "50 of 56 complete windows were submitted")
            results.append({"case": "time_slicing first-x4", "check": "window share", "passed": False, "detail": detail})
        write(out / "grade.json", {"judgment": "fail" if adverse else "pass", "results": results})
        return (1 if adverse else 0), f"Run artifacts: {out}"


class Git:
    """The checkout as the driver asks Git about it: a tag at the freeze, and every commit with the files of the tree."""

    def __init__(self, root, tagged=True, behind=True, dirty=(), known=True):
        self.root, self.tagged, self.behind, self.dirty, self.known = Path(root), tagged, behind, list(dirty), known

    def metadata(self):
        return True

    def changed(self):
        return list(self.dirty)

    def head(self):
        return HEAD

    def tag_commit(self, tag):
        return "f4257ba" + "0" * 33 if self.tagged else None

    def show(self, commit, path):
        if not self.known and commit == HEAD:
            return None
        path = self.root / path
        return path.read_bytes() if path.is_file() else None

    def descends(self, ancestor):
        return self.behind


# ---------------------------------------------------------------- sessions, as the hosts run them
@contextlib.contextmanager
def no_sets():
    with mock.patch.object(cp, "inputs_of", inputs_by_name):
        try:
            yield
        finally:
            ws.name_protocol(None)


def context(root, site, said=None):
    return runner.Context(root, site, (said.append if said is not None else (lambda text: None)))


def session(root, site, which=None, entries="held_out", end=True, said=None):
    """One session of the runner on a host, with the state of the host at its end behind it. Returns (lines, status)."""
    ctx = context(root, site, said)
    given = seal_of(root)[:16] if entries == "held_out" else None
    with no_sets():
        lines, _, status = runner.run_session(ctx, entries, which, given=given)
    if end and entries == "held_out":
        tool.end_state(ctx, entries)
    return lines, status


def station(root, states=("mig_off", "mig_on"), sites=None, files=True):
    """The sessions of the station in each of its states, and the record of its files."""
    made = []
    for state in states:
        site = (sites or {}).get(state) or Site(STATION, state)
        made.append(session(root, site)[1])
    if files:
        runner.cmd_files(context(root, Site(STATION, states[-1])), argparse.Namespace(entries="held_out"))
    return made


def closing(root, site=None, take=True, index=True, summary=True):
    """What the reference host does behind the sessions: take the station, index the dataset, write the summary."""
    ctx = context(root, site or Site(SPARK))
    if take:
        runner.cmd_take(ctx, argparse.Namespace(entries="held_out", host=STATION))
    if index:
        runner.cmd_index(ctx, argparse.Namespace(entries="held_out"))
    if summary:
        return tool.cmd_summary(ctx, argparse.Namespace(entries="held_out", write=True))
    return None


def collected(root, spark=None):
    """A whole collection on a tree: both lists of the Spark, both states of the station, and what follows them."""
    spark = spark or Site(SPARK)
    session(root, spark, "dataset")
    session(root, spark, "timed")
    station(root)
    return closing(root, Site(SPARK))


def rehearsed(root, hosts=(SPARK,)):
    """The rehearsal that a host holds from before the freeze, under the results of a frozen tree.

    A rehearsal runs under the draft. It is run here on a draft of the same records in a tree
    of its own, by the runner, and its directory is copied: that is what a host holds behind
    the freeze.
    """
    with tempfile.TemporaryDirectory(prefix="i16-draft-") as scratch:
        draft = tree(Path(scratch) / "tree", frozen=False)
        for host in hosts:
            for state in (("full_device",) if host == SPARK else ("mig_off", "mig_on")):
                session(draft, Site(host, state), entries="validation", end=False)
        target = Path(root) / cp.RESULTS_ROOT / "rehearsal"
        shutil.copytree(draft / cp.RESULTS_ROOT / "rehearsal", target)
    return target


def lists_of(root):
    return copy.deepcopy(cp.load_json(Path(root) / RECORDS / cp.LISTS_FILE))
