#!/usr/bin/env python3
"""The records of the collection of protocol W, as the reduction reads them (workshop step I-17, selector study_metrics).

scripts/ws_reduce.py reduces; this module finds and opens what it reduces, and nothing here
forms a finding. It launches nothing, takes no lock and writes no file. Every reader says the
file and the field that it did not find, so that a record of a host that is not what the source
of its writer promised is named in one run and guessed at nowhere:

  the index        experiments/infocom_ws/dataset_index.jsonl, record ws-dataset/v1: a file of
                   Git LFS. A pointer in its place is refused by its first line.
  rows             the files of scores ws-scores/v1 of every decide step, through the summary
                   ws-decide/v1 beside them: one row for each artifact, arm and group.
  conditions       the noise level and the clutter state of an episode, from the split table
                   that a replay wrote or from the manifest of its set.
  unit records     what a stage of a unit left: replay.json, stage_fidelity.json, baseline.json
                   with the decisions of the released chain, runtime.json, framework.json.
  settings         one line for every sharing setting of every repetition of a timed unit, from
                   the matrices that the accepted drivers of I-05, I-11 and I-13 wrote.
  time marks       the samples of the readers of the levels below one attempt, by the function
                   of the runner.

A path of a record names the tree of the host that wrote it. With another place for the
results, for the kept jobs or for the sets, as make ws-evidence gives them in a clean checkout,
the head of a path is replaced and nothing else.

This is a tool of the study and no shared tool of the demonstration. Standard library only. ASCII only.
"""

import fnmatch
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import collection as col  # noqa: E402
from ocudu_cuda_isac.evaluation import reduction as rd  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

RECORDS = "experiments/infocom_ws"
RESULTS, RUNS, DATA = "results/infocom_ws", "results/runs", "data/episodes"
CELLS = {"20": "demo_20mhz", "100": "ota_100mhz"}
SHORT = {name: short for short, name in CELLS.items()}
STAGE_SHORT = {"o0_reference": "o0", "o1_grid": "o1", "o2_pilot_ls": "o2", "o3_executed": "o3"}
FILTERS = {"free_energy_filter": "free_energy", "weighted_threshold_filter": "weighted_threshold",
           "identity_filter": "identity"}
SEEN = ("full", "full_inner", "full_skip2", "inner")
HELD_OUT_PATTERNS = ("low_high", "narrow", "inner_skip1", "random")
# The sharing entries of the drivers, with the word of the tables of the draft for each.
POLICIES = {"mps_default": "mps", "mps_priority": "prio", "mps_thread_pct": "pct", "time_slicing": "slice",
            "mig": "mig", "mps_static_sm": "static"}
PHASES = {"third": "T", "first": "F", "second": "S"}


class RecordError(ValueError):
    """A record of the collection is not there or is not what its writer wrote. The message names the file."""


def load(path):
    """A record as JSON. A file that is not there or is no JSON is named."""
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except OSError as error:
        raise RecordError(f"{path} is not there ({type(error).__name__})") from None
    except ValueError as error:
        raise RecordError(f"{path} is no JSON: {error}") from None


def load_or_none(path):
    try:
        return load(path)
    except RecordError:
        return None


def file_sha256(path):
    made = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            made.update(block)
    return made.hexdigest()


def first_line(path):
    """The first line of a file as text, or nothing where the file is not there. A pointer is known by it."""
    try:
        with open(path, encoding="ascii", errors="replace") as handle:
            return handle.readline()
    except OSError:
        return ""


def at(record, path, default=None):
    """A field of a record by its path of keys, a.b.c, or the default where one of them is not there."""
    for key in path.split("."):
        if isinstance(record, dict) and key in record:
            record = record[key]
        elif isinstance(record, list) and key.isdigit() and int(key) < len(record):
            record = record[int(key)]
        else:
            return default
    return record


def need(record, path, where):
    """A field of a record that its reader cannot do without. Its absence names the file and the field."""
    found = at(record, path, RecordError)
    if found is RecordError:
        raise RecordError(f"{where} holds no field {path}")
    return found


# ---------------------------------------------------------------- where the records lie
class Site:
    """The tree and the places of its records: the results of the campaign, the kept jobs and the sets."""

    def __init__(self, root=ROOT, results=None, runs=None, data=None):
        self.root = Path(root)
        self.records_dir = self.root / RECORDS
        self.results = Path(results) if results else self.root / RESULTS
        self.runs = Path(runs) if runs else self.root / RUNS
        self.data = Path(data) if data else self.root / DATA
        self.protocol = load(self.records_dir / ws.PROTOCOL_FILE)
        self.lists = load(self.records_dir / cp.LISTS_FILE)
        self.cells = ws.load_cells(self.records_dir / ws.CELLS_FILE)
        self.levels = load(self.records_dir / ws.LEVELS_FILE)
        self.derived = load_or_none(self.records_dir / cp.DERIVED_FILE)
        self.summary = (load_or_none(self.records_dir / col.SUMMARY_FILE) or {}).get("content") or {}
        self.stage = self.results / cp.stage_name("held_out", self.protocol)
        self.units = {unit["id"]: unit for unit in self.lists["units"]}
        self.read = {}
        self.used = None    # where a reader is being followed: the names of the files that it rests on

    def place(self, named):
        """A path that a record names below the tree of its host, at the place this call was given for it."""
        text = Path(named).as_posix()
        for head, here in ((RESULTS, self.results), (RUNS, self.runs), (DATA, self.data)):
            if text == head or text.startswith(head + "/"):
                return here / text[len(head):].lstrip("/")
        return self.root / text

    def shown(self, path):
        """A path as a record names it: below the tree where it lies there, and by its place in the results otherwise."""
        path = Path(path)
        for head, here in ((RESULTS, self.results), (RUNS, self.runs), (DATA, self.data)):
            try:
                return (Path(head) / path.relative_to(here)).as_posix()
            except ValueError:
                continue
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()

    def note(self, path):
        """Remember a file that the reduction read, by hash. Returns the path."""
        name = self.shown(path)
        if name not in self.read:
            self.read[name] = file_sha256(path)
        self.touch(name)
        return path

    def note_protocol(self):
        """Remember the protocol by its seal. The file gains the hashes of its declared slots, of the reduction and of
        the claim map, behind a reduction that read it: its seal is what a number rests on, and the seal holds."""
        name = self.shown(self.records_dir / ws.PROTOCOL_FILE) + "#seal"
        self.read.setdefault(name, self.seal())
        self.touch(name)

    def note_line(self, path, part, line):
        """Remember one line of a page by its hash. A page of the tree is edited around the line that a number rests
        on, and the hash of the whole page would make every such edit a change of the reduction."""
        name = self.shown(path) + "#" + part
        self.read.setdefault(name, hashlib.sha256(line.strip().encode("utf-8")).hexdigest())
        self.touch(name)
        return name

    def touch(self, name):
        """A file that was read before is used again: the reader that is being followed rests on it too."""
        if self.used is not None and name in self.read:
            self.used.add(name)

    def opened(self, path):
        """A record as JSON, remembered by hash."""
        record = load(path)
        self.note(path)
        return record

    def seal(self):
        return cp.check_frozen(self.protocol, (self.records_dir / ws.CELLS_FILE).read_bytes())

    def unit_dir(self, unit):
        """The directory of a unit under the host that ran it."""
        found = sorted(self.stage.glob(f"hosts/*/units/{unit}"))
        if not found:
            raise RecordError(f"no host under {self.shown(self.stage)} holds the unit {unit}")
        return found[0]

    def job(self, unit):
        return self.unit_dir(unit) / "job"

    def attempts(self, unit):
        """The executed repetitions of a timed unit: {repetition: the directory of its output}."""
        named = (self.summary.get("units") or {}).get(unit, {}).get("directories")
        if named:
            return {int(number): self.place(path) / "out" for number, path in sorted(named.items(), key=lambda p: int(p[0]))}
        made = {}
        for line in self.campaign_lines():
            if line.get("unit") == unit and line.get("outcome") == "executed" and line.get("sample"):
                made[int(line["repetition"])] = self.place(line["directory"]) / "out"
        return dict(sorted(made.items()))

    def campaign_lines(self):
        files = sorted(self.stage.glob("hosts/*/" + cp.CAMPAIGN_FILE))
        return cp.merged(files) if files else []

    def kept(self, name):
        """The directory of a kept job of a build step, by its name in the lists."""
        job = self.lists["kept"][name]
        return self.place(job["directory"])


# ---------------------------------------------------------------- the index of the dataset
def index_table(path, wanted=None):
    """The lines of the index by file: {file: (sha256, bytes, unit, kind)}, for the files that wanted() takes.

    The index holds a line for every record file of the dataset, most of them observation
    archives that no reader of the reduction opens: wanted says of a path whether it is kept,
    and every line is counted. A pointer of Git LFS in place of the index is refused.
    """
    path = Path(path)
    try:
        handle = open(path, encoding="ascii")
    except OSError:
        raise RecordError(f"the index of the dataset, {path}, is not there") from None
    made, lines, total = {}, 0, 0
    with handle:
        for number, text in enumerate(handle):
            if number == 0 and rd.is_lfs_pointer(text):
                raise RecordError(f"{path} is a pointer of Git LFS and not the index that it names. Fetch the index: "
                                  "git lfs install && git lfs pull")
            if not text.strip():
                continue
            try:
                line = json.loads(text)
            except ValueError as error:
                raise RecordError(f"line {number + 1} of {path} is no JSON object: {error}") from None
            if line.get("schema") != cp.DATASET_SCHEMA:
                raise RecordError(f"line {number + 1} of {path} is no {cp.DATASET_SCHEMA} object")
            lines += 1
            total += int(line.get("bytes") or 0)
            if wanted is None or wanted(line["file"]):
                made[line["file"]] = (line.get("sha256"), line.get("bytes"), line.get("unit"), line.get("kind"))
    return made, {"lines": lines, "bytes": total, "kept": len(made)}


def small_record(name):
    """Is this file of the index one that a reader of the reduction may open? Everything but an archive of samples."""
    text = "/" + name
    return "/decide/" in text or "/decisions/" in text or name.endswith(("capture.json", "part.json", "fidelity.json",
                                                                        "runtime.json", "framework.json",
                                                                        "baseline.json", "windows.json"))


# ---------------------------------------------------------------- the rows of sensing quality
class Row:
    """One file of scores: the scores of one frozen artifact on one arm and group, at its frozen threshold."""

    def __init__(self, unit, cell, adapter, label, line, record, file):
        self.unit, self.cell, self.adapter, self.label = unit, cell, adapter, label
        self.short = SHORT.get(cell, cell)
        self.artifact = record.get("artifact") or {}
        self.arm, self.group = record["arm"], record["group"]
        self.threshold = float(record["threshold"])
        self.scores, self.labels, self.pairs = record["scores"], record["labels"], record["pairs"]
        self.windows = record.get("windows") or []
        self.extra = {key: record[key] for key in ("threshold_common", "errors_m", "pattern", "pattern_held_out",
                                                   "eligible_windows", "window", "target", "occasions",
                                                   "channel_filter", "receiver", "nearest") if key in record}
        self.file, self.line, self.id = file, line, self.artifact.get("id")
        self.graded = bool(record.get("graded"))
        self._metrics, self._tallies = {}, {}

    def get(self, name):
        return self.artifact.get(name, self.extra.get(name))

    def metrics(self, threshold=None, conditions=None, allowed=1):
        level = self.threshold if threshold is None else float(threshold)
        key = (level, conditions is not None)
        if key not in self._metrics:
            self._metrics[key] = rd.row_metrics(self.scores, self.labels, self.pairs, level, allowed, conditions)
        return self._metrics[key]

    def tallies(self, threshold=None):
        level = self.threshold if threshold is None else float(threshold)
        if level not in self._tallies:
            self._tallies[level] = rd.episode_tallies(self.scores, self.labels, self.pairs, level)
        return self._tallies[level]

    def common(self):
        """The threshold at the common target of the family, where the row holds one."""
        return self.extra.get("threshold_common")

    def said(self):
        return f"{self.unit} {self.cell} {self.adapter}{'-' + self.label if self.label else ''} {self.id} on {self.arm}, " \
               f"{self.group}"


class Rows:
    """Every row of sensing quality of the collection, read once."""

    def __init__(self, site, groups=("held_out", "validation")):
        self.site, self.rows, self.problems, self.steps = site, [], [], []
        for unit in site.lists["units"]:
            if unit["list"] != "dataset":
                continue
            for step in unit["steps"]:
                if step["kind"] != "decide":
                    continue
                name = col.decide_name(step)
                try:
                    self._step(unit["id"], step, name, groups)
                except (RecordError, KeyError, TypeError, ValueError) as error:
                    self.problems.append(f"{unit['id']} {step.get('cell')} decide {name}: {type(error).__name__}: {error}")

    def _step(self, unit, step, name, groups):
        job = self.site.job(unit)
        path = job / step["cell"] / "decide" / name / "summary.json"
        summary = self.site.opened(path)
        if summary.get("schema") != "ws-decide/v1":
            raise RecordError(f"{self.site.shown(path)} is no ws-decide/v1 object")
        lines = need(summary, "artifacts", self.site.shown(path))
        count = 0
        for line in lines:
            if line["role"] not in groups:
                continue
            file = job / line["file"]
            record = self.site.opened(file)
            if record.get("schema") != cp.SCORES_SCHEMA:
                raise RecordError(f"{self.site.shown(file)} is no {cp.SCORES_SCHEMA} object")
            for field in ("arm", "group", "threshold", "scores", "labels", "pairs"):
                if field not in record:
                    raise RecordError(f"{self.site.shown(file)} holds no field {field}")
            self.rows.append(Row(unit, step["cell"], step["adapter"], step.get("label"), line, record,
                                 self.site.shown(file)))
            count += 1
        self.steps.append({"unit": unit, "cell": step["cell"], "decide": name, "rows": count,
                           "summary": self.site.shown(path)})

    def find(self, **wanted):
        """The rows that hold every wanted value: a field of the row, of its artifact or of its record."""
        made = []
        for row in self.rows:
            for name, value in wanted.items():
                held = getattr(row, name) if name in ("unit", "cell", "adapter", "label", "arm", "group", "short") \
                    else row.get(name)
                if callable(value):
                    if not value(held):
                        break
                elif isinstance(value, (tuple, list, set)):
                    if held not in value:
                        break
                elif held != value:
                    break
            else:
                made.append(row)
                self.site.touch(row.file)
        return made


# ---------------------------------------------------------------- the condition of an episode
SETS = {"pusch": "ws_pusch_{c}", "controls": "ws_pusch_{c}", "context": "ws_pusch_{c}", "framework": "ws_pusch_{c}",
        "baseline": "ws_srs_{c}", "srs": "ws_srs_{c}", "sources": "ws_sources_{c}"}


def set_of(unit):
    """The research set whose episodes a unit of the dataset reads, by its name."""
    kind, _, short = unit.partition("-")
    if kind not in SETS or short not in CELLS:
        raise RecordError(f"the unit {unit} reads no research set that this reader knows")
    return SETS[kind].format(c=short)


class Conditions:
    """The noise level and the clutter state of every episode of a set: {episode: {"snr_db", "clutter"}}."""

    def __init__(self, site):
        self.site, self.held, self.said, self.files = site, {}, {}, {}

    def of(self, unit):
        name = set_of(unit)
        if name not in self.held:
            before = set(self.site.read)
            self.held[name], self.said[name] = self._read(name)
            self.files[name] = set(self.site.read) - before
        for file in self.files.get(name, ()):
            self.site.touch(file)
        return self.held[name]

    def _read(self, name):
        short = name.rsplit("_", 1)[1]
        tried = []
        if name.startswith("ws_pusch_"):
            for unit in (f"pusch-{short}", f"context-{short}"):
                try:
                    path = self.site.job(unit) / CELLS[short] / "split.json"
                except RecordError as error:
                    tried.append(str(error))
                    continue
                table = load_or_none(path)
                if isinstance(table, dict) and isinstance(table.get("episodes"), list):
                    self.site.note(path)
                    return _conditions(table["episodes"]), f"the split table {self.site.shown(path)}"
                tried.append(f"{self.site.shown(path)} is not there")
        path = self.site.data / name / "manifest.json"
        manifest = load_or_none(path)
        if isinstance(manifest, dict) and isinstance(manifest.get("episodes"), list):
            self.site.note(path)
            return _conditions(manifest["episodes"]), f"the manifest {self.site.shown(path)}"
        tried.append(f"{self.site.shown(path)} is not there")
        return None, "no table of the episodes of the set was found: " + "; ".join(tried)


def _conditions(episodes):
    made = {}
    for row in episodes:
        condition = row.get("condition") or {}
        made[row.get("episode_id")] = {"clutter": str(condition.get("clutter", "none")),
                                       "snr_db": condition.get("snr_db", row.get("snr_db"))}
    return made


# ---------------------------------------------------------------- the sharing settings of the timed units
def _dist(found):
    """A distribution of a driver as this module hands it on: samples, median, tail and longest, in microseconds."""
    if not isinstance(found, dict):
        return None
    return {"samples": found.get("samples", found.get("count")),
            "median_us": found.get("median_us", found.get("p50_us")), "p99_us": found.get("p99_us"),
            "longest_us": found.get("longest_us", found.get("max_us"))}


def _setting(source, facts):
    """One sharing setting from the row that a driver or a station part wrote for it."""
    status = source.get("status")
    made = dict(facts, id=source.get("id"), entry=source.get("entry") or source.get("gpu_sharing"),
                phase=source.get("window_phase"), load=source.get("sensor_load"), status=status,
                reason=source.get("reason"))
    made["policy"] = POLICIES.get(made["entry"], made["entry"])
    made["setting"] = f"{PHASES.get(made['phase'], made['phase'])}{made['load']}"
    if status != "executed":
        return made
    radio = source.get("service") if "service" in source and "radio" not in source else \
        {arm: (item or {}).get("service") for arm, item in (source.get("radio") or {}).items()}
    sensor = source.get("sensor") or {}
    times = (sensor.get("beside_receiver") or {}).get("times") if "beside_receiver" in sensor else sensor.get("times")
    if isinstance(sensor.get("beside_receiver"), dict) and "times" not in sensor["beside_receiver"]:
        times = sensor["beside_receiver"]       # a row of the station holds the times of the sensor directly
    overlap = source.get("overlap") or {}
    released = {arm: {key: (source.get("radio") or {}).get(arm, {}).get(key) for key in ("offered", "released",
                                                                                         "skipped", "decoded")}
                for arm in (source.get("radio") or {})}
    made.update(receiver={arm: _dist(found) for arm, found in (radio or {}).items()},
                sensor={name: _dist(found) for name, found in (times or {}).items()},
                overlap={"fraction": overlap.get("fraction"), "submissions": overlap.get("submissions"),
                         "overlapping": overlap.get("overlapping")},
                contention_cell=source.get("contention_cell"), slowdown=source.get("slowdown"),
                control_arm=(source.get("control") or {}).get("arm", "tap_off"), released=released or None)
    return made


def spark_settings(site, unit):
    """The sharing settings of a timed unit of the Spark, by repetition, with the other records beside the matrix.

    Returns {repetition: {"settings": [...], "census": record or None, "files": [...]}}. The
    matrix is sharing-matrix/v1, which the accepted driver of I-05 writes for the staged
    harness and that of I-11 for the gNB of record at both cells.
    """
    made = {}
    for number, out in site.attempts(unit).items():
        found = sorted(out.glob("**/sharing_matrix.json"))
        if not found:
            raise RecordError(f"repetition {number} of {unit} holds no sharing_matrix.json below {site.shown(out)}")
        settings, files = [], []
        for path in found:
            matrix = site.opened(path)
            files.append(site.shown(path))
            if matrix.get("schema") != "sharing-matrix/v1" or not isinstance(matrix.get("cells"), list):
                raise RecordError(f"{site.shown(path)} is no sharing-matrix/v1 object with its cells")
            staged = "memory_paths" in path.as_posix()
            for source in matrix["cells"]:
                cell = source.get("cell") or matrix.get("cell") or "demo_20mhz"
                settings.append(_setting(source, {"host": "spark", "state": "full_device", "repetition": number,
                                                  "receiver_kind": "staged_harness" if staged else "du_gnb",
                                                  "cell": cell,
                                                  "column": ("s" if staged else "g") + SHORT.get(cell, cell)}))
        census = sorted(out.glob("**/scheduled_sources.json"))
        made[number] = {"settings": settings, "files": files,
                        "census": site.opened(census[0]) if census else None}
    return made


def station_settings(site, unit):
    """The sharing settings of one state of the station, by repetition, from the parts of its session of I-13."""
    made = {}
    for number, out in site.attempts(unit).items():
        pointer = site.opened(out / "session.json")
        directory = out / need(pointer, "directory", site.shown(out / "session.json"))
        session = site.opened(directory / "session.json")
        settings, files = [], []
        for name, item in sorted(need(session, "parts", site.shown(directory / "session.json")).items()):
            if not item.get("attempts"):
                continue
            last = item["attempts"][-1]
            path = directory / "parts" / f"{name}.{last['number']}" / "part.json"
            part = site.opened(path)
            files.append(site.shown(path))
            for source in need(part, "rows", site.shown(path)):
                staged = source.get("receiver") == "staged_harness"
                cell = source.get("cell") or "demo_20mhz"
                settings.append(_setting(source, {"host": "station", "state": pointer.get("state") or part.get("state"),
                                                  "repetition": number,
                                                  "receiver_kind": source.get("receiver"), "cell": cell,
                                                  "column": ("s" if staged else "g") + SHORT.get(cell, cell)}))
        made[number] = {"settings": settings, "files": files, "state": pointer.get("state")}
    return made


def time_marks(site, unit):
    """The samples of the readers of the levels below every repetition of a timed unit, in microseconds.

    Returns {repetition: {"receiver:cell:level": [samples]}}, by the readers of the lists and the
    attribution to a cell of the runner, as the levels were derived.
    """
    import run_workshop as runner

    made = {}
    for number, out in site.attempts(unit).items():
        found = {}
        for reader in site.lists["levels"]:
            if unit not in reader["units"]:
                continue
            for path in sorted(out.glob(reader["glob"])):
                relative = path.relative_to(out)
                if not cp.reads(reader, relative):
                    continue
                samples, _, _ = cp.samples_of(reader, [path.read_text(encoding="ascii", errors="replace")])
                key = f"{reader['receiver']}:{runner.cell_of_path(relative)}:{reader['level']}"
                found.setdefault(key, []).extend(samples)
        made[number] = dict(sorted(found.items()))
    return made


def sessions(site):
    """The sessions of the campaign, as the summary holds them, with the state of the host at both ends."""
    return list(site.summary.get("sessions") or [])


# ---------------------------------------------------------------- what a stage of a unit left
def replay_record(site, unit, cell):
    return site.opened(site.job(unit) / cell / "replay.json")


def fidelity_record(site, unit, cell):
    return site.opened(site.job(unit) / cell / "stage_fidelity.json")


def baseline_records(site, unit, cell):
    """The record of the released chain at one cell, by group: {group: (record, the directory it lies in)}."""
    job = site.job(unit)
    made = {}
    for path in sorted(job.glob(f"*/{cell}/baseline.json")):
        made[path.parts[-3]] = (site.opened(path), path.parent)
    if not made:
        raise RecordError(f"{site.shown(job)} holds no baseline.json of the cell {cell}")
    return made


def decision_lines(site, directory, named):
    """The decisions of the released chain at one interval and target: one line for every window of a member."""
    path = Path(directory) / named
    site.note(path)
    try:
        return [json.loads(text) for text in path.read_text(encoding="ascii").splitlines() if text.strip()]
    except (OSError, ValueError) as error:
        raise RecordError(f"{site.shown(path)} does not read: {error}") from None


def runtime_records(site, unit, cell):
    """The record of the runtime pair at one cell, by repetition, with the directory of its captures."""
    made = {}
    for number, out in site.attempts(unit).items():
        path = out / cell / "runtime.json"
        made[number] = (site.opened(path), path.parent)
    return made


def runtime_decisions(directory, capture, runtime):
    """The decisions of one runtime on one capture, by window: {window: present}, or None where the file is not there."""
    path = Path(directory) / capture / runtime / "decisions.jsonl"
    if not path.is_file():
        return None
    made = {}
    for text in path.read_text(encoding="ascii", errors="replace").splitlines():
        if not text.strip():
            continue
        line = json.loads(text)
        window, decision = line.get("window"), line.get("decision")
        name = window.get("id") if isinstance(window, dict) else window
        if name is None or not isinstance(decision, dict) or "present" not in decision:
            continue
        made[name] = (bool(decision["present"]), (line.get("score") or {}).get("logit"))
    return made


def framework_record(site, unit, cell):
    return site.opened(site.job(unit) / cell / "framework.json")


def numbers_named(record, names, limit=40, path=""):
    """Every number of a record that lies under one of some names, with the path of its keys: [(path, value)].

    A reader of a record whose fields it was not written from says what it found under the
    names it looked for, and decides nothing from it.
    """
    found = []
    if isinstance(record, dict):
        for key, value in record.items():
            here = f"{path}.{key}" if path else str(key)
            if key in names and isinstance(value, (int, float)) and not isinstance(value, bool):
                found.append((here, value))
            elif isinstance(value, (dict, list)):
                found += numbers_named(value, names, limit, here)
            if len(found) >= limit:
                break
    elif isinstance(record, list):
        for index, value in enumerate(record[:64]):
            if isinstance(value, (dict, list)):
                found += numbers_named(value, names, limit, f"{path}.{index}")
            if len(found) >= limit:
                break
    return found[:limit]


def matches(path, pattern):
    return fnmatch.fnmatch(Path(path).as_posix(), pattern)
