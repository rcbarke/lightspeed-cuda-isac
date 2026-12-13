"""Stand-ins for the unit gate of implementation index I-15 (selector ws_protocol).

A unit case of the runner needs a tree, a host and tools that it can start. None of them is
the host's: the tree is a temporary directory with a copy of the records of protocol W and a
small pair of lists whose units are commands of this module, the host is a profile of that
tree, and the site answers every question that scripts/run_workshop.py asks of a machine. No
case reads a lock, a GPU, a clock or the state of the host it runs on, so that each holds
before and after any run (rules 24 and 47 of the testing page).

Turned off, each by the site of this module: the lock of rule G5 (hold answers what the case
set), the receipts and the host state (the commands of the preflight answer what the case
set), the state of MIG (stated by the case), Git (a commit and a clean tree, as the case set),
the clock (a counter) and every process (a command of the lists is answered here).
"""

import copy
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import run_workshop as runner  # noqa: E402

RECORDS = "experiments/infocom_ws"
SET = "ws_pusch_20"
STAMP = "2026-12-14T00:{minute:02d}:{second:02d}Z"


def real_lists():
    return cp.load_json(ROOT / RECORDS / cp.LISTS_FILE)


def unit_of(name, which, cells, repetitions=1, needs=(), inputs=None, host="spark", states=("full_device",), lock="runner"):
    """One built unit of a process that the site of this module answers."""
    return {"id": name, "list": which, "host": host, "states": list(states), "built": True, "title": f"the unit {name}",
            "covers": [{"ids": list(cells)}] if cells else [], "needs": list(needs), "repetitions": repetitions,
            "lock": lock, "inputs": dict(inputs or {}), "timeout_s": 60, "owed": None,
            "steps": [{"kind": "process", "command": ["unit-tool", name, "{out}"], "expects": "done.json",
                       "what": "a command that the site of the unit gate answers"}]}


def small_lists(cells, dataset=1, timed=6, repetitions=3, sets=()):
    """Lists of some dataset units and some timed units on cells of the tree, with the checks of a preflight."""
    lists = copy.deepcopy(real_lists())
    planned = [cell["id"] for cell in cells if cell["status"] == "planned" and cell.get("shares_run_with") is None]
    shared = {cell["shares_run_with"] for cell in cells if cell.get("shares_run_with")}
    free = [name for name in planned if name not in shared]
    units = [unit_of(f"data-{index}", "dataset", [free[index]], inputs={"sets": list(sets)} if index == 0 else None)
             for index in range(dataset)]
    units += [unit_of(f"timed-{index}", "timed", [free[dataset + index]], repetitions) for index in range(timed)]
    lists.update(units=units, levels=[], kept={}, blocked=[],
                 preflight=[{"id": "receipt", "hosts": ["spark", "station"], "command": ["unit-check", "receipt"],
                             "timeout_s": 60, "what": "the receipt of a build, answered by the site"}])
    cp.check_lists(lists)
    return lists


def covering_lists(cells):
    """Lists whose one unit realizes every cell of the tree: what a freeze needs of its lists."""
    lists = copy.deepcopy(real_lists())
    families = sorted({cell["family"] for cell in cells}, key=lambda name: int(name[1:]))
    unit = unit_of("every-family", "dataset", [], lock="none")
    unit["covers"] = [{"family": families}]
    lists.update(units=[unit], levels=[], kept={}, preflight=[])
    cp.check_lists(lists)
    return lists


def write_set(root, name=SET, entries=3):
    """A traced set as the runner reads it: a set manifest that holds the hash of every entry manifest."""
    directory = Path(root) / "data" / "episodes" / name
    rows = []
    for index in range(entries):
        entry = directory / "episodes" / f"ep-{index:03d}"
        entry.mkdir(parents=True)
        (entry / "manifest.json").write_text(json.dumps({"episode_id": f"ep-{index:03d}", "value": index}) + "\n")
        rows.append({"episode_id": f"ep-{index:03d}", "directory": f"episodes/ep-{index:03d}",
                     "manifest_sha256": cp.file_sha256(entry / "manifest.json")})
    (directory / "manifest.json").write_text(json.dumps({"set_id": name, "episodes": rows}, sort_keys=True) + "\n")
    return directory, cp.file_sha256(directory / "manifest.json")


def tree(root, lists=None, host="unit-a", protocol_host="spark", gpu="NVIDIA GB10", sets=()):
    """A tree for the runner under root: the draft of the protocol, the lists, a host profile and some sets."""
    root = Path(root)
    shutil.copytree(ROOT / RECORDS, root / RECORDS)
    for left in (cp.FREEZE_FILE, cp.DERIVED_FILE, cp.DATASET_FILE):
        (root / RECORDS / left).unlink(missing_ok=True)
    shutil.rmtree(root / RECORDS / cp.REHEARSAL_DIR, ignore_errors=True)
    protocol = ws.draft_of(json.loads((root / RECORDS / ws.PROTOCOL_FILE).read_text()))
    for name in sets:
        protocol["sets"][name]["sha256"] = write_set(root, name)[1]
    (root / RECORDS / ws.PROTOCOL_FILE).write_text(json.dumps(protocol, indent=2) + "\n")
    records = ws.Records(root / RECORDS)
    lists = lists or small_lists(records.cells, sets=sets)
    (root / RECORDS / cp.LISTS_FILE).write_text(json.dumps(lists, indent=1) + "\n")
    for name in runner.RUNNER_FILES:   # the freeze holds the files of the runner by hash
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, root / name)
    profile(root, host, protocol_host, gpu)
    return root


def profile(root, host, protocol_host="spark", gpu="NVIDIA GB10"):
    path = Path(root) / runner.PROFILES / f"{host}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": "host-profile/v1", "host": host, "protocol_host": protocol_host,
                                "gpu": {"name": gpu}, "cpus": {"phy": "0-3"}}) + "\n")


class Interrupted(KeyboardInterrupt):
    """The stop of a session by hand, as a case asks for it."""


class Site(runner.Site):
    """Everything the runner asks of a machine, answered from what a case set."""

    def __init__(self, host="unit-a", state="full_device"):
        self.name, self.gpu_state = host, state
        self.free, self.quiet, self.recorded, self.bad_checks = True, True, True, set()
        self.dirty, self.head = [], "c0ffee" * 6 + "c0ff"
        self.failing, self.stop_at, self.samples = set(), None, {}
        self.failing_times, self.says, self.grades = {}, {}, {}   # launches that fail first, log lines, grade records
        self.raising = {}                                         # units at which the runner itself meets a fault
        self.space, self.kept_bytes = 10 ** 12, None              # free space, and the size of a kept job where asked
        self.launched, self.held, self.ticks = [], [], 0

    def host(self):
        return self.name

    def python(self, root):
        return "python"

    def now(self):
        self.ticks += 1
        return STAMP.format(minute=self.ticks // 60, second=self.ticks % 60)

    def clock(self):
        self.ticks += 1
        return float(self.ticks)

    def commit(self, root):
        return self.head

    def changed(self, root):
        return list(self.dirty)

    def state(self, protocol_host, lists):
        return self.gpu_state

    def hold(self, root, run_id, log):
        self.held.append(run_id)
        return self.free

    def release(self, root, log):
        self.held.append("released")

    def host_state(self, root, directory, phy_cpus):
        return self.recorded, self.quiet, "quiet" if self.quiet else "the governor is powersave"

    def free_bytes(self, path):
        return self.space

    def tree_bytes(self, path):
        return self.kept_bytes

    def run(self, command, log, timeout, root, env=None):
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text(" ".join(str(word) for word in command) + "\n")
        if command[0] == "unit-check":
            return (1, "the receipt does not verify") if command[1] in self.bad_checks else (0, "verified")
        if command[0] != "unit-tool":
            return 127, f"the site of the unit gate answers no command {command[0]}"
        unit, out = command[1], Path(command[2])
        self.launched.append(unit)
        if unit in self.raising:
            raise self.raising[unit]
        if self.stop_at is not None and len(self.launched) > self.stop_at:
            raise Interrupted()
        if unit in self.says:
            with open(log, "a") as stream:
                stream.write("".join(line + "\n" for line in self.says[unit]))
        if unit in self.grades:
            # A driver that ran to its end, wrote its grade and ended with the status of a failed check.
            (out / "grade.json").write_text(json.dumps(self.grades[unit]) + "\n")
            failed = any(not item["passed"] for item in self.grades[unit].get("results", []))
            return (1 if failed else 0), f"Run artifacts: {out}"
        if unit in self.failing or self.failing_times.get(unit, 0) > 0:
            self.failing_times[unit] = self.failing_times.get(unit, 0) - 1
            return 1, f"the tool of {unit} said no"
        for relative, lines in self.samples.get(unit, {}).items():
            path = out / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        (out / "done.json").write_text(json.dumps({"unit": unit}) + "\n")
        return 0, "done"


def context(root, site, said=None, quick=False):
    return runner.Context(root, site, (said.append if said is not None else (lambda text: None)), quick=quick)


def frozen(root, by="Unit Gate", utc="2026-12-14T02:00:00Z"):
    """Freeze the records of a tree whose one unit realizes every cell, with a rehearsal that executed it.

    Returns (protocol, cells, the ws-freeze/v1 record, the lists). The frozen records are
    written into the tree, as the command freeze writes them.
    """
    root = Path(root)
    records = ws.Records(root / RECORDS)
    lists = covering_lists(records.cells)
    (root / RECORDS / cp.LISTS_FILE).write_text(json.dumps(lists, indent=1) + "\n")
    found = cp.check_entries("validation", records.protocol)
    order = cp.attempts_of(lists["units"], records.protocol["resampling"]["seed"], True)
    session = {"host": "unit-a", "protocol_host": "spark", "state": "full_device", "session": "rehearsal-unit-a-1",
               "commit": "c0ffee", "committed": True}
    cells_of = cp.cells_of_units(cp.coverage(lists, records.cells))
    lines = [cp.line_of(found, session, item, lists["units"][0], cells_of[item["unit"]], 1, "executed", None,
                        "2026-12-14T00:00:00Z", "2026-12-14T00:01:00Z", 60.0, "units/every-family/attempts/r1-a1", {}, [])
             for item in order]
    rehearsal = cp.rehearsal_record(found, session, order, lines, [], "2026-12-14T01:00:00Z")
    protocol, cells, record = cp.freeze(records, lists, [rehearsal], {}, {"scripts/run_workshop.py": "0" * 64},
                                        cp.file_sha256(root / RECORDS / cp.LISTS_FILE), by, utc, "c0ffee", None,
                                        lists["comparisons"]["scopes"])
    runner.write_frozen(root / RECORDS, protocol, cells, record)
    return protocol, cells, record, lists
