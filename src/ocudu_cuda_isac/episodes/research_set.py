"""The research sets of the workshop paper (implementation index I-03, Sprint 6.1, selector paired_episodes).

Six sets are traced with the exporter that Sprint 2.2 accepted, in the room of the demonstration,
on one list of trajectories and at both cells. This module adds what the demonstration set could
not show and edits nothing of the exporter: it plans a set, states its budget before a ray is
traced, drives rt_channel.Tracer and episode.export as they are, and reads a set back.

  research-common/v1        one file for the six sets: the scene, the endpoints, the array, the
                            target and the solver of the demonstration set, value for value, three
                            clutter states, three noise levels and the trajectories with their
                            groups: training, validation, held_out and reserve
  research-set-config/v1    one set: its cell, its kind (pusch, srs or sources), the slots it is
                            traced on, the episodes of each group, its windows and its chains
  research-set-budget/v1    what the six sets cost before the trace: episodes, opportunities,
                            bytes, the estimated time, and for each chain the eligible validation
                            negatives with the false-alarm target they resolve by rule 2
  research-set-approval/v1  the recorded approval of one budget. The trace starts with it only
  research-episode-set/v1   a traced set: a directory of channel-episode/v1 entries, each of which
                            the accepted reader episode.open_episode verifies as it is

What is varied, by declaration. The noise has three levels and the static scene three clutter
states. Every episode has one of the nine conditions, and both members of its pair share it: the
target-absent and the target-present channel are traced in the same static scene and carry one
noise realization. The condition of an episode follows from the position of its trajectory in the
list and from its index, so that a trajectory and a group see every condition.

The slots of a trace. The accepted schedule record places opportunities on slots that its pattern
marks as uplink. A set of the further sources is traced on the slots that their default entries
name, most of them downlink. Its schedule record therefore marks the traced slots, and the labels
of every episode hold the duplex pattern of the cell and the direction of each traced slot. The
arrays of an opportunity cover the whole carrier of the cell at the fourteen symbol times of its
slot, whatever grant the record carries: the grant of such a slot gives the grid and the times and
is transmitted by no one.

Standard library only, as the episode contract is. Tracing needs the simulation environment
(Sionna RT 2.2.0) and is reached through rt_channel.py alone.
"""

from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import time

from . import cell as cells
from . import episode as episodes
from . import episode_set as sets
from . import grant as grants
from . import schedule as schedules
from .cell import CellError
from .episode import EpisodeError, TC_PER_SECOND
from .grant import GrantError
from .schedule import ScheduleError
from ..evaluation import workshop as ws

COMMON_SCHEMA = "research-common/v1"
CONFIG_SCHEMA = "research-set-config/v1"
BUDGET_SCHEMA = "research-set-budget/v1"
APPROVAL_SCHEMA = "research-set-approval/v1"
SET_SCHEMA = "research-episode-set/v1"
INDEX_SCHEMA = "research-episode-index/v1"
PARAMETERS_SCHEMA = "research-generator-parameters/v1"
ROOT = Path(__file__).resolve().parents[3]
GROUPS = ws.GROUPS
SCENES = ("demo_room",)
DEMONSTRATION_SET = "configs/episodes/demo_set.json"
KINDS = ("pusch", "srs", "sources")
FURTHER_SOURCES = ("pucch_dmrs", "pdsch_dmrs", "pdcch_dmrs", "csi_rs", "prs", "ssb")
KIND_SOURCES = {"pusch": ("pusch_dmrs",), "srs": ("srs",), "sources": FURTHER_SOURCES}
UNITS = ("opportunity", "window", "episode")
CLUTTER_STATES = 3
NOISE_LEVELS = 3
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
COMMON_FIELDS = ("schema", "list_id", "status", "scene_entry", "scene", "endpoints", "array", "target", "solver", "area",
                 "position_grid", "clutter", "noise", "trajectories")
CONFIG_FIELDS = ("schema", "set_id", "status", "kind", "cell", "common", "grant", "sources", "trace", "episodes", "windows",
                 "chains", "min_training_coverage")
TRAJECTORY_COMMON = ("id", "group", "kind", "speed_m_s", "start_s")
OBJECT_FIELDS = ("id", "kind", "material", "thickness_m", "min_m", "max_m")
# The cut of a budget that exceeds its bound: whole trajectories, at the wide cell first, and never the
# group reserve, a stage or a member of a pair.
CUT_CELLS = ("ota_100mhz", "demo_20mhz")
CUT_GROUPS = ("training", "held_out", "validation")
DEFAULT_BOUND_BYTES = 300 * 10 ** 9
DEFAULT_BOUND_HOURS = 12.0
PARTIAL = ".partial"
# Triangles of a box, counter-clockwise seen from outside, on the corners (x, y, z) in binary order z y x.
BOX_FACES = ((0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2),
             (1, 3, 7), (1, 7, 5))


class ResearchError(ValueError):
    """A research set, its configuration, its budget or its approval violates the documented interface."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _text(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("ascii")


def _read(path, schema):
    try:
        record = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ResearchError(f"cannot read {path}: {error}") from None
    if not isinstance(record, dict) or record.get("schema") != schema:
        raise ResearchError(f"{path} is no {schema} record")
    return record


def _fields(value, fields, name, optional=("note",)):
    if not isinstance(value, dict) or not set(fields) <= set(value) or set(value) - set(fields) - set(optional):
        raise ResearchError(f"{name} requires exactly {', '.join(fields)}"
                            + (f" and optionally {', '.join(optional)}" if optional else ""))
    return value


def _count(value, name, low=1, high=10 ** 7):
    if type(value) is not int or not low <= value <= high:
        raise ResearchError(f"{name} must be an integer from {low} to {high}")
    return value


def _number(value, name, low=None, high=None):
    if type(value) not in (int, float) or not math.isfinite(value) or (low is not None and value < low) \
            or (high is not None and value > high):
        raise ResearchError(f"{name} must be a finite number" + (f" from {low}" if low is not None else "")
                            + (f" to {high}" if high is not None else ""))
    return value


# ---------------------------------------------------------------- clutter: declared changes of the static scene
def box_corners(item):
    (x0, y0, z0), (x1, y1, z1) = item["min_m"], item["max_m"]
    return [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]


def _segment_meets_box(start, end, low, high):
    """Does the segment from start to end pass through the axis-aligned box? The slab test."""
    near, far = 0.0, 1.0
    for a, b, lo, hi in zip(start, end, low, high):
        if abs(b - a) < 1e-12:
            if not lo <= a <= hi:
                return False
            continue
        first, second = sorted(((lo - a) / (b - a), (hi - a) / (b - a)))
        near, far = max(near, first), min(far, second)
        if near > far:
            return False
    return True


def check_clutter(clutter, scene, endpoints, area):
    """Three states, one of them the room as it is. An object stands inside the room, outside the area in
    which the target walks, and off the direct link."""
    if not isinstance(clutter, dict) or len(clutter) != CLUTTER_STATES:
        raise ResearchError(f"the clutter has exactly {CLUTTER_STATES} states")
    empty = [name for name, state in clutter.items() if isinstance(state, dict) and state.get("objects") == []]
    if len(empty) != 1:
        raise ResearchError("exactly one clutter state adds nothing: the room of the demonstration")
    seen = set()
    for name, state in clutter.items():
        if not NAME.match(str(name)):
            raise ResearchError(f"the clutter state {name!r} needs a lower-case ASCII name")
        _fields(state, ("title", "objects"), f"the clutter state {name}", optional=())
        if not isinstance(state["objects"], list):
            raise ResearchError(f"the clutter state {name} lists its objects")
        for item in state["objects"]:
            _fields(item, OBJECT_FIELDS, f"an object of the clutter state {name}", optional=())
            if item["kind"] != "box" or item["material"] not in sets.MATERIALS or not NAME.match(str(item["id"])) \
                    or item["id"] in seen:
                raise ResearchError(f"an object of the clutter state {name} is a box of a room material with its own id")
            seen.add(item["id"])
            _number(item["thickness_m"], "thickness_m", 0.001, 10)
            low, high = item["min_m"], item["max_m"]
            if not all(isinstance(corner, list) and len(corner) == 3 for corner in (low, high)) \
                    or any(not 0 < _number(a, "min_m") < _number(b, "max_m") < limit
                           for a, b, limit in zip(low, high, scene["size_m"])):
                raise ResearchError(f"the object {item['id']} lies inside the room, with min_m below max_m")
            (ax0, ax1), (ay0, ay1) = area["x_m"], area["y_m"]
            if low[0] < ax1 and high[0] > ax0 and low[1] < ay1 and high[1] > ay0:
                raise ResearchError(f"the object {item['id']} stands in the area in which the target walks")
            if _segment_meets_box(endpoints["ue_tx_m"], endpoints["gnb_rx_m"], low, high):
                raise ResearchError(f"the object {item['id']} blocks the direct link")
    return empty[0]


def clutter_files(directory, objects):
    """Add the objects of a clutter state to a room that rt_channel.room_files wrote. Returns the file hashes."""
    directory = Path(directory)
    xml = (directory / "scene.xml").read_text(encoding="ascii").rstrip("\n").split("\n")
    if xml[-1] != "</scene>":
        raise ResearchError("the room scene of the exporter does not end as expected")
    body = xml[:-1]
    for material, thickness in sorted({(item["material"], item["thickness_m"]) for item in objects}):
        body += [f'  <bsdf type="itu-radio-material" id="mat-clutter-{material}">',
                 f'    <string name="type" value="{material}"/>',
                 f'    <float name="thickness" value="{thickness:.6f}"/>', "  </bsdf>"]
    for item in objects:
        ply = ["ply", "format ascii 1.0", "element vertex 8", "property float x", "property float y",
               "property float z", "element face 12", "property list uchar int vertex_indices", "end_header"]
        ply += ["%.6f %.6f %.6f" % corner for corner in box_corners(item)]
        ply += ["3 %d %d %d" % face for face in BOX_FACES]
        (directory / "meshes" / f"clutter-{item['id']}.ply").write_text("\n".join(ply) + "\n", encoding="ascii")
        body += [f'  <shape type="ply" id="mesh-clutter-{item["id"]}">',
                 f'    <string name="filename" value="meshes/clutter-{item["id"]}.ply"/>',
                 '    <boolean name="face_normals" value="true"/>',
                 f'    <ref id="mat-clutter-{item["material"]}" name="bsdf"/>', "  </shape>"]
    (directory / "scene.xml").write_text("\n".join(body + ["</scene>"]) + "\n", encoding="ascii")
    return {str(path.relative_to(directory)): file_sha256(path) for path in sorted(directory.rglob("*")) if path.is_file()}


@contextlib.contextmanager
def clutter_room(objects):
    """While a Tracer is built: the room that the exporter writes gains the objects of one clutter state.

    The exporter builds both scenes of a configuration from one room, so the target-absent and the
    target-present member of every pair see the same objects. With no object nothing is replaced
    and the room has the bytes of the demonstration.
    """
    from . import rt_channel

    if not objects:
        yield
        return
    original = rt_channel.room_files

    def room_with_clutter(directory, scene):
        original(directory, scene)
        return clutter_files(directory, objects)

    rt_channel.room_files = room_with_clutter
    try:
        yield
    finally:
        rt_channel.room_files = original


# ---------------------------------------------------------------- the two configuration records
def load_common(path):
    """Read and validate the research-common/v1 file of the six sets."""
    common = _fields(_read(path, COMMON_SCHEMA), COMMON_FIELDS, "the common file of the research sets")
    if common["scene_entry"] not in SCENES:
        raise ResearchError(f"the scene entry is one of {', '.join(SCENES)}: the further scenes stay with the twin")
    if common["status"] not in ("proposed", "frozen") or not NAME.match(str(common["list_id"])):
        raise ResearchError("the common file has a list_id and is proposed or frozen")
    noise = _fields(common["noise"], ("levels_snr_db", "seed"), "noise", optional=())
    levels = noise["levels_snr_db"]
    if not isinstance(levels, list) or len(levels) != NOISE_LEVELS or len(set(levels)) != NOISE_LEVELS \
            or levels != sorted(levels):
        raise ResearchError(f"the noise has {NOISE_LEVELS} distinct levels in rising order")
    for level in levels:
        _number(level, "a noise level", -50, 200)
    _count(noise["seed"], "noise.seed", 0, 2 ** 63 - 1)
    try:
        sets._static({**{key: common[key] for key in ("scene", "endpoints", "array", "target", "solver")},
                      "noise": {"snr_db": levels[0], "seed": noise["seed"]}}, "research set")
    except EpisodeError as error:
        raise ResearchError(f"the static part of the common file is refused by the exporter: {error}") from None
    if common["scene"]["kind"] != "open_room":
        raise ResearchError("the research sets are traced in the room")
    target = _fields(common["target"], ("model", "center_height_m"), "the target of a set", optional=())
    _number(target["center_height_m"], "target.center_height_m", 0.01, 100)
    area = _fields(common["area"], ("x_m", "y_m"), "area", optional=())
    for key, limit in (("x_m", common["scene"]["size_m"][0]), ("y_m", common["scene"]["size_m"][1])):
        if not isinstance(area[key], list) or len(area[key]) != 2 or not 0 <= area[key][0] < area[key][1] <= limit:
            raise ResearchError(f"area.{key} increases inside the room")
    grid = _fields(common["position_grid"], ("rows", "cols"), "position_grid", optional=())
    _count(grid["rows"], "position_grid.rows", 1, 10000)
    _count(grid["cols"], "position_grid.cols", 1, 10000)
    check_clutter(common["clutter"], common["scene"], common["endpoints"], area)
    trajectories = common["trajectories"]
    if not isinstance(trajectories, list) or not trajectories:
        raise ResearchError("the common file lists the trajectories")
    seen = {}
    for trajectory in trajectories:
        if not isinstance(trajectory, dict) or trajectory.get("kind") not in sets.TRAJECTORY:
            raise ResearchError(f"a trajectory kind is one of {', '.join(sorted(sets.TRAJECTORY))}")
        _fields(trajectory, TRAJECTORY_COMMON + sets.TRAJECTORY[trajectory["kind"]],
                f"a {trajectory['kind']} trajectory", optional=())
        name, group = trajectory["id"], trajectory["group"]
        if not isinstance(name, str) or not name or not name.isascii():
            raise ResearchError("every trajectory needs an ASCII id")
        if name in seen:
            raise ResearchError(f"the trajectory {name} is named twice" + (
                "" if seen[name] == group else f", by the groups {seen[name]} and {group}: a trajectory has one group"))
        if group not in GROUPS:
            raise ResearchError(f"trajectory {name}: the group is one of {', '.join(GROUPS)}")
        seen[name] = group
        _number(trajectory["speed_m_s"], "speed_m_s", 0.01, 100)
        _number(trajectory["start_s"], "start_s", 0)
        try:
            sets.polyline(trajectory, area, target["center_height_m"])
        except EpisodeError as error:
            raise ResearchError(str(error)) from None
    missing = [group for group in GROUPS if group not in seen.values()]
    if missing:
        raise ResearchError(f"no trajectory is assigned to the group {missing[0]}")
    return common


def same_room(common, demonstration):
    """The keys in which the static part of the common file departs from the demonstration set. Empty: none."""
    return [key for key in ("scene", "endpoints", "array", "target", "solver", "area", "position_grid")
            if common[key] != demonstration[key]]


def conditions(common):
    """The nine conditions of an episode: a noise level and a clutter state, in a fixed order."""
    return [{"index": index, "noise_level": index % NOISE_LEVELS,
             "snr_db": float(common["noise"]["levels_snr_db"][index % NOISE_LEVELS]),
             "clutter": list(common["clutter"])[index // NOISE_LEVELS]}
            for index in range(NOISE_LEVELS * CLUTTER_STATES)]


def kind_slots(profile, kind):
    """The slots that a set of one kind is traced on, as the profile of its cell names them."""
    if kind == "pusch":
        return list(profile["tdd"]["ul_slots"])
    return sorted({profile["sources"][name]["slot"] for name in KIND_SOURCES[kind]})


class ResearchSet:
    """One validated set configuration with what it names: the common file, the profile and the grant."""

    def __init__(self, path, config, common, common_path, profile, default):
        self.path, self.config, self.common, self.common_path = Path(path), config, common, Path(common_path)
        self.profile, self.default = profile, default
        self.set_id, self.kind, self.cell = config["set_id"], config["kind"], config["cell"]
        self.slots, self.periods = list(config["trace"]["slots"]), config["trace"]["periods"]
        self.config_sha256, self.common_sha256 = sha256_of(config), sha256_of(common)
        self.probe_of = None
        # The position of a trajectory in the list decides the conditions of its episodes. A probe keeps
        # the positions of the set it is cut from.
        self.ordinals = {item["id"]: ordinal for ordinal, item in enumerate(common["trajectories"])}
        pattern = profile["tdd"]["pattern"]
        self.cell_pattern = pattern
        self.pattern = "".join("U" if index in self.slots else letter for index, letter in enumerate(pattern))
        if default.slot % len(pattern) in self.slots:
            self.base = default
        else:
            uplink = [slot for slot in self.slots if pattern[slot] == "U"]
            self.base = schedules.slot_grant(default, (uplink or self.slots)[0])
        self._cache = {}

    def schedule(self, schedule_id):
        try:
            return schedules.build({"schema": schedules.SCHEMA, "schedule_id": schedule_id,
                                    "tdd": {"pattern": self.pattern, "ul_slots": self.slots}, "start_sfn": 0,
                                    "periods": self.periods, "payload": "fixed"}, self.base, self._cache)
        except ScheduleError as error:
            raise ResearchError(f"the schedule of the set {self.set_id} is invalid: {error}") from None

    def slot_sources(self):
        """Which sources of the set name each traced slot, and the direction of that slot in the cell."""
        named = {slot: [] for slot in self.slots}
        for name in self.config["sources"]:
            entry = self.profile["sources"][name]
            for slot in (self.slots if name == "pusch_dmrs" else [entry["slot"]]):
                named[slot].append(name)
        return {str(slot): {"sources": names, "cell_direction": self.cell_pattern[slot]} for slot, names in named.items()}

    def tracer_config(self, state):
        """What rt_channel.Tracer reads, with the objects of one clutter state recorded in the scene."""
        common = self.common
        scene = dict(common["scene"])
        if common["clutter"][state]["objects"]:
            scene["clutter"] = {"state": state, "objects": common["clutter"][state]["objects"]}
        return {"scene": scene, "endpoints": common["endpoints"], "array": common["array"], "target": common["target"],
                "solver": common["solver"]}

    def subset(self, trajectories, periods):
        """The probe of this set: one episode on each of a few trajectories and a few periods, under a name
        of its own, so that no entry of it is taken for an entry of the set."""
        config = json.loads(json.dumps(self.config))
        config["set_id"] = self.set_id + "-probe"
        config["trace"]["periods"] = periods
        config["episodes"] = {group: {"per_trajectory": 1, "stride_s": 0.0} for group in GROUPS}
        span = min(config["windows"]["periods"], periods)
        config["windows"] = {"periods": span, "stride_periods": min(config["windows"]["stride_periods"], span)}
        config["min_training_coverage"] = 0.0
        common = json.loads(json.dumps(self.common))
        common["trajectories"] = [item for item in common["trajectories"] if item["id"] in set(trajectories)]
        if {item["group"] for item in common["trajectories"]} != set(GROUPS):
            raise ResearchError("a probe names a trajectory of every group")
        made = ResearchSet(self.path, config, common, self.common_path, self.profile, self.default)
        made.probe_of, made.ordinals = self.set_id, dict(self.ordinals)
        return made


def load_set(path, root=None):
    """Read one research-set-config/v1 file with the common file, the cell profile and the grant it names."""
    path = Path(path)
    config = _fields(_read(path, CONFIG_SCHEMA), CONFIG_FIELDS, "a research set configuration")
    if not NAME.match(str(config["set_id"])) or config["status"] not in ("proposed", "frozen"):
        raise ResearchError("a set has a lower-case ASCII set_id and is proposed or frozen")
    if config["kind"] not in KINDS:
        raise ResearchError(f"the kind of a set is one of {', '.join(KINDS)}")
    try:
        profile = cells.load(config["cell"], root)
    except CellError as error:
        raise ResearchError(f"the set {config['set_id']}: {error}") from None
    common_path = path.parent / str(config["common"])
    common = load_common(common_path)
    try:
        default = grants.load(path.parent / str(config["grant"]))
        named, differs = cells.default_grant(profile, default.record())
    except (GrantError, CellError, OSError) as error:
        raise ResearchError(f"the grant of the set {config['set_id']} is refused: {error}") from None
    if named != config["cell"] or differs:
        raise ResearchError(f"the set {config['set_id']} is traced on the default grant of the cell {config['cell']}: "
                            f"{default.grant_id} is of {named} and departs in {', '.join(differs) or 'nothing'}")
    kind = config["kind"]
    if sorted(config["sources"]) != sorted(KIND_SOURCES[kind]):
        raise ResearchError(f"a set of the kind {kind} names the sources {', '.join(KIND_SOURCES[kind])}")
    trace = _fields(config["trace"], ("slots", "periods"), "trace", optional=())
    _count(trace["periods"], "trace.periods", 1, 4096)
    wanted = kind_slots(profile, kind)
    if trace["slots"] != wanted:
        raise ResearchError(f"the set {config['set_id']} is traced on the slots that the profile of {config['cell']} "
                            f"names for its sources, {wanted}, and not on {trace['slots']}")
    if common["array"]["spacing_wavelengths"] != profile["antennas"]["rx_spacing_wavelengths"] \
            or len(default.rx_ports) != profile["antennas"]["rx_ports"]:
        raise ResearchError("the array of the common file is that of the profile")
    quota = _fields(config["episodes"], GROUPS, "episodes", optional=())
    for group in GROUPS:
        _fields(quota[group], ("per_trajectory", "stride_s"), f"episodes.{group}", optional=())
        _count(quota[group]["per_trajectory"], f"episodes.{group}.per_trajectory", 1, 100000)
        _number(quota[group]["stride_s"], f"episodes.{group}.stride_s", 0)
    windows = _fields(config["windows"], ("periods", "stride_periods"), "windows", optional=())
    _count(windows["periods"], "windows.periods", 1, trace["periods"])
    _count(windows["stride_periods"], "windows.stride_periods", 1, trace["periods"])
    if not isinstance(config["chains"], list) or not config["chains"]:
        raise ResearchError("a set names the chains that read it")
    labels = set()
    for chain in config["chains"]:
        _fields(chain, ("chain", "model", "label", "unit"), "a chain of a set", optional=())
        if chain["chain"] not in ws.AXES["chain"] or chain["unit"] not in UNITS or not NAME.match(str(chain["label"])) \
                or chain["label"] in labels or (chain["model"] is not None and chain["model"] not in ws.AXES["model"]):
            raise ResearchError("a chain of a set is an entry of the axis chain with its model, a label of its own and "
                                f"the unit of its decision: {', '.join(UNITS)}")
        labels.add(chain["label"])
    _number(config["min_training_coverage"], "min_training_coverage", 0, 1)
    return ResearchSet(path, config, common, common_path, profile, default)


# ---------------------------------------------------------------- the plan of a set
def assignment_sha256(common):
    """Hash of the trajectory-to-group assignment, as the accepted set manifest computes it."""
    return sets.assignment_sha256(common["trajectories"])


def plan(research_set, excluded=()):
    """Every episode of a set, in order: identity, group, condition, schedule, target motion and noise.

    The condition of an episode is (its index + the position of its trajectory in the list) modulo
    nine. The pair key names the same walk in every set of one kind, so that an episode of one cell
    is paired with the episode of the other cell that holds the same geometry and times.
    """
    common, config = research_set.common, research_set.config
    table, plans = conditions(common), []
    height = common["target"]["center_height_m"]
    for trajectory in common["trajectories"]:
        if trajectory["id"] in excluded:
            continue
        ordinal = research_set.ordinals[trajectory["id"]]
        quota = config["episodes"][trajectory["group"]]
        points = sets.polyline(trajectory, common["area"], height)
        length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        for index in range(quota["per_trajectory"]):
            identity = hashlib.sha256(f"{research_set.set_id}:{trajectory['id']}:{index}".encode("ascii")).hexdigest()
            episode_id = "ep-" + identity[:12]
            pair = hashlib.sha256(f"{common['list_id']}:{research_set.kind}:{trajectory['id']}:{index}:"
                                  f"{research_set.periods}:{quota['stride_s']}".encode("ascii")).hexdigest()
            schedule = research_set.schedule(episode_id)
            start = trajectory["start_s"] + index * quota["stride_s"]
            if trajectory["speed_m_s"] * (start + schedule.duration_tc() / TC_PER_SECOND) > length:
                raise ResearchError(f"trajectory {trajectory['id']} is {length:.2f} m long and episode {index} of the "
                                    f"set {research_set.set_id} runs past its end")
            condition = table[(index + ordinal) % len(table)]
            seed = int.from_bytes(hashlib.sha256(f"{common['noise']['seed']}:{episode_id}".encode("ascii")).digest()[:6],
                                  "big")
            plans.append({"episode_id": episode_id, "pair_key": "pk-" + pair[:12], "trajectory": trajectory["id"],
                          "group": trajectory["group"], "index": index, "walk_start_s": start, "schedule": schedule,
                          "motion": {"kind": "waypoints", "points": points, "speed_m_s": trajectory["speed_m_s"],
                                     "start_s": start},
                          "condition": condition, "noise": {"snr_db": condition["snr_db"], "seed": seed}})
    if len({item["episode_id"] for item in plans}) != len(plans):
        raise ResearchError("two episodes received the same identifier")
    return plans


def planned_cells(research_set, item):
    """The cells of the position grid that the target of one planned episode visits, from geometry alone."""
    grid = {"area": research_set.common["area"], "position_grid": research_set.common["position_grid"]}
    visited = set()
    for opportunity in item["schedule"].opportunities:
        position, _ = episodes.target_state(item["motion"], opportunity.slot_start_tc / TC_PER_SECOND)
        visited.add(tuple(sets.cell(grid, position[0], position[1])))
    return visited


def episode_bytes(research_set, schedule):
    """Exact size of the three arrays of one episode, with their headers."""
    h_shape, w_shape = episodes.shapes(schedule)
    return 2 * (len(episodes._npy_header(h_shape)) + 8 * math.prod(h_shape)) \
        + len(episodes._npy_header(w_shape)) + 8 * math.prod(w_shape)


def windows_per_episode(research_set):
    """Complete windows that one case of one episode holds, for one stream of the set."""
    spec = research_set.config["windows"]
    if research_set.periods < spec["periods"]:
        return 0
    return (research_set.periods - spec["periods"]) // spec["stride_periods"] + 1


# ---------------------------------------------------------------- the budget, reviewed before the trace
def set_budget(research_set, excluded=(), seconds_per_opportunity=None):
    """What one set costs: its episodes by group, its bytes, its time and what its validation group resolves."""
    plans = plan(research_set, excluded)
    by_group = {group: [item for item in plans if item["group"] == group] for group in GROUPS}
    empty = [group for group in GROUPS if not by_group[group]]
    if empty:
        raise ResearchError(f"the set {research_set.set_id} keeps no trajectory of the group {empty[0]}")
    per_episode = len(plans[0]["schedule"].opportunities)
    size = episode_bytes(research_set, plans[0]["schedule"])
    counted = {}
    for item in plans:
        key = f"{item['condition']['clutter']}/snr{item['condition']['snr_db']:g}"
        counted.setdefault(item["group"], {}).setdefault(key, 0)
        counted[item["group"]][key] += 1
    training = set()
    for item in by_group["training"]:
        training |= planned_cells(research_set, item)
    total = research_set.common["position_grid"]["rows"] * research_set.common["position_grid"]["cols"]
    validation = len(by_group["validation"])
    units = {"opportunity": validation * per_episode, "window": validation * windows_per_episode(research_set),
             "episode": validation}
    negatives = []
    for chain in research_set.config["chains"]:
        point = ws.operating_point(units[chain["unit"]])
        negatives.append({"chain": chain["chain"], "model": chain["model"], "label": chain["label"], "unit": chain["unit"],
                          "per": "source" if research_set.kind == "sources" else "set",
                          "eligible_validation_negatives": units[chain["unit"]], "operating_point": point})
    opportunities = per_episode * len(plans)
    record = {
        "set_id": research_set.set_id, "cell": research_set.cell, "kind": research_set.kind,
        "config": str(research_set.path.name), "config_sha256": research_set.config_sha256,
        "common_sha256": research_set.common_sha256, "profile_sha256": cells.profile_sha256(research_set.profile),
        "trace": {"cell_pattern": research_set.cell_pattern, "pattern": research_set.pattern, "slots": research_set.slots,
                  "periods": research_set.periods, "base_grant": research_set.base.grant_id},
        "excluded_trajectories": sorted(excluded),
        "trajectories": {group: sorted({item["trajectory"] for item in by_group[group]}) for group in GROUPS},
        "episodes": {group: len(by_group[group]) for group in GROUPS}, "episodes_total": len(plans),
        "pairs": len(plans), "target_present_runs": len(plans), "target_absent_runs": len(plans),
        "conditions": counted, "opportunities_per_episode": per_episode, "opportunities": opportunities,
        "windows_per_episode_and_case": windows_per_episode(research_set),
        "bytes_per_opportunity": size // per_episode, "bytes_per_episode": size, "bytes": size * len(plans),
        "training_coverage": {"cells": total, "visited": len(training), "fraction": len(training) / total,
                              "minimum_fraction": research_set.config["min_training_coverage"]},
        "negatives": negatives}
    if seconds_per_opportunity is not None:
        record["time"] = {"snapshots": opportunities + len(plans), "seconds_per_opportunity": seconds_per_opportunity,
                          "seconds": seconds_per_opportunity * opportunities}
    return record


def plan_sha256(rows, bound_bytes):
    """The hash that an approval binds: what is traced, and nothing of the host that estimated it."""
    return sha256_of({"bound_bytes": bound_bytes,
                      "sets": [{key: value for key, value in row.items() if key != "time"} for row in rows]})


def cut_to_bound(research_sets, bound_bytes):
    """Which trajectories leave which set so that the six sets fit the bound. Empty where they fit.

    Whole trajectories are cut, at ota_100mhz first, from the largest set, the last trajectory of
    the group training first, then held_out, then validation. The group reserve, a stage and a
    member of a pair are never cut, and a group keeps one trajectory.
    """
    excluded = {item.set_id: [] for item in research_sets}
    size = {item.set_id: episode_bytes(item, item.schedule("size-of-one-episode")) for item in research_sets}

    def total():
        return {item.set_id: size[item.set_id] * sum(
            item.config["episodes"][t["group"]]["per_trajectory"] for t in item.common["trajectories"]
            if t["id"] not in excluded[item.set_id]) for item in research_sets}

    sizes = total()
    while sum(sizes.values()) > bound_bytes:
        done = False
        for wanted in CUT_CELLS:
            for item in sorted((entry for entry in research_sets if entry.cell == wanted),
                               key=lambda entry: -sizes[entry.set_id]):
                kept = [t for t in item.common["trajectories"] if t["id"] not in excluded[item.set_id]]
                for group in CUT_GROUPS:
                    members = [t["id"] for t in kept if t["group"] == group]
                    if len(members) > 1:
                        excluded[item.set_id].append(members[-1])
                        done = True
                        break
                if done:
                    break
            if done:
                break
        if not done:
            raise ResearchError(f"the sets do not fit {bound_bytes} bytes with one trajectory left in every group: "
                                "raise the bound or lower the episodes of a group")
        sizes = total()
    return {name: sorted(names) for name, names in excluded.items()}


def budget(research_sets, bound_bytes=DEFAULT_BOUND_BYTES, bound_hours=DEFAULT_BOUND_HOURS, timing=None,
           declared_seconds=None, data_root=None):
    """The research-set-budget/v1 record of the sets. Nothing is traced and nothing is written.

    timing maps a set to the measured seconds per opportunity of its probe. Without it the time
    is estimated from declared_seconds, a value per cell, and the record says so.
    """
    names = [item.set_id for item in research_sets]
    if len(set(names)) != len(names):
        raise ResearchError("two sets have the same set_id")
    lists = {item.common_sha256 for item in research_sets}
    if len(lists) != 1:
        raise ResearchError("the sets are traced on one list of trajectories: their common files differ")
    excluded = cut_to_bound(research_sets, bound_bytes)
    rows = []
    for item in research_sets:
        seconds, basis = None, None
        if timing and item.set_id in timing:
            seconds, basis = timing[item.set_id], "measured by the probe of this set on this host"
        elif declared_seconds and item.cell in declared_seconds:
            seconds, basis = declared_seconds[item.cell], "declared in the configuration of the driver, not measured"
        row = set_budget(item, excluded[item.set_id], seconds)
        if seconds is not None:
            row["time"]["basis"] = basis
        rows.append(row)
    total_bytes = sum(row["bytes"] for row in rows)
    timed = [row["time"]["seconds"] for row in rows if "time" in row]
    hours = sum(timed) / 3600 if len(timed) == len(rows) else None
    short = [f"{row['set_id']} {entry['label']}: {entry['eligible_validation_negatives']} per {entry['per']} resolve "
             + ("no target" if entry["operating_point"]["resolved_target"] is None
                else f"{entry['operating_point']['resolved_target']:.4g}")
             for row in rows for entry in row["negatives"] if not entry["operating_point"]["meets"]]
    record = {
        "schema": BUDGET_SCHEMA, "index": "I-03", "plan_sha256": plan_sha256(rows, bound_bytes),
        "common_sha256": next(iter(lists)), "assignment_sha256": assignment_sha256(research_sets[0].common),
        "groups": {group: [t["id"] for t in research_sets[0].common["trajectories"] if t["group"] == group]
                   for group in GROUPS},
        "conditions": conditions(research_sets[0].common),
        "bound": {"bytes": bound_bytes, "hours": bound_hours,
                  "rule": "a budget over its bound is cut by whole trajectories, at ota_100mhz first, and never by "
                          "stages, by pairs or by the group reserve"},
        "sets": rows,
        "total": {"episodes": sum(row["episodes_total"] for row in rows),
                  "opportunities": sum(row["opportunities"] for row in rows), "bytes": total_bytes,
                  "within_bytes": total_bytes <= bound_bytes, "hours_one_process": hours,
                  "within_hours": None if hours is None else hours <= bound_hours,
                  "cut_trajectories": sum(len(row["excluded_trajectories"]) for row in rows)},
        "operating_point": {"target": ws.FALSE_ALARM_TARGET, "expected_alerts": ws.EXPECTED_ALERTS,
                            "needed": ws.operating_point(0)["needed"],
                            "rule": "rule 2: an arm with fewer eligible validation negatives is reported at the finest "
                                    "target that leaves it the expected alerts and is not ranked beside the others",
                            "below_target": short},
        "status": "proposed: the trace starts when this budget is approved and the approval is recorded"}
    if data_root is not None:
        probe = Path(data_root)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        usage = shutil.disk_usage(probe)
        record["host"] = {"data_root": str(data_root), "free_bytes": usage.free, "fits_free_disk": total_bytes <= usage.free,
                          "node": platform.node()}
    return record


def approve(record, approved_by, note=None):
    """The research-set-approval/v1 record of one budget. It binds the plan and nothing of a host."""
    if not isinstance(record, dict) or record.get("schema") != BUDGET_SCHEMA:
        raise ResearchError(f"an approval names a {BUDGET_SCHEMA} record")
    if not isinstance(approved_by, str) or not approved_by.strip() or not approved_by.isascii():
        raise ResearchError("an approval names who approved, in ASCII")
    if not record["total"]["within_bytes"]:
        raise ResearchError("a budget over its bound is not approved: it is cut first")
    if record["plan_sha256"] != plan_sha256(record["sets"], record["bound"]["bytes"]):
        raise ResearchError("the budget does not have the hash of its plan: it was edited after it was written")
    return {"schema": APPROVAL_SCHEMA, "index": "I-03", "approved_by": approved_by.strip(),
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "plan_sha256": record["plan_sha256"],
            "common_sha256": record["common_sha256"], "assignment_sha256": record["assignment_sha256"],
            "bound_bytes": record["bound"]["bytes"],
            "total": {key: record["total"][key] for key in ("episodes", "opportunities", "bytes", "cut_trajectories")},
            "sets": {row["set_id"]: {"config_sha256": row["config_sha256"], "episodes": row["episodes"],
                                     "opportunities": row["opportunities"], "bytes": row["bytes"],
                                     "excluded_trajectories": row["excluded_trajectories"]} for row in record["sets"]},
            "below_target": record["operating_point"]["below_target"], "note": note}


def check_approval(approval, record):
    """Does the recorded approval bind this budget? Raises ResearchError with the reason where it does not."""
    if not isinstance(approval, dict) or approval.get("schema") != APPROVAL_SCHEMA:
        raise ResearchError(f"the approval is no {APPROVAL_SCHEMA} record")
    if approval.get("plan_sha256") != record["plan_sha256"]:
        changed = [row["set_id"] for row in record["sets"]
                   if (approval.get("sets") or {}).get(row["set_id"], {}).get("config_sha256") != row["config_sha256"]]
        raise ResearchError("the approval binds the plan " + str(approval.get("plan_sha256"))[:16] + " and the tree holds "
                            + record["plan_sha256"][:16] + (": changed since, " + ", ".join(changed) if changed else
                                                            ": the common file, the bound or a profile changed since")
                            + ". A changed budget is reviewed and approved again")
    return approval


def excluded_of(approval, set_id):
    return tuple(approval["sets"][set_id]["excluded_trajectories"])


# ---------------------------------------------------------------- the trace
def _labels(research_set, item, truth):
    grid = {"set_id": research_set.set_id, "area": research_set.common["area"],
            "position_grid": research_set.common["position_grid"]}
    entry = {"trajectory": item["trajectory"], "group": item["group"], "index": item["index"],
             "walk_start_s": item["walk_start_s"], "labels": None}
    labels = sets.label(grid, entry, truth)
    labels.update({
        "research_set": SET_SCHEMA, "kind": research_set.kind, "cell": research_set.cell, "pair_key": item["pair_key"],
        "condition": item["condition"], "probe_of": research_set.probe_of,
        "trace": {"cell_pattern": research_set.cell_pattern, "schedule_pattern": research_set.pattern,
                  "slots": research_set.slot_sources(),
                  "rule": "the schedule record marks the slots that are traced; the duplex pattern of the cell and the "
                          "direction of each traced slot are stated here; H and W cover the whole carrier at the symbol "
                          "times of the slot, and the grant of a downlink slot is transmitted by no one"},
        "provenance": {"common_sha256": research_set.common_sha256, "config_sha256": research_set.config_sha256,
                       "research_set_py_sha256": file_sha256(Path(__file__).resolve())}})
    return labels


def _complete(directory):
    """Is this directory a written episode entry with files of the recorded sizes? Hashes are verified later."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="ascii"))
        return all((directory / name).stat().st_size == entry["bytes"] for name, entry in manifest["files"].items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


@contextlib.contextmanager
def trace_lock(staging):
    """One trace of a set at a time: a second process that starts on the same set is refused.

    The lock is a file with the process id of its holder. A lock whose holder no longer runs on
    this host is taken over, so a trace that was stopped is started again without a step by hand.
    """
    path = Path(staging) / "trace.lock"
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                holder = int(path.read_text(encoding="ascii").split()[0])
                os.kill(holder, 0)
            except (OSError, ValueError, IndexError):
                with contextlib.suppress(OSError):
                    path.unlink()  # the holder is gone
                continue
            raise ResearchError(f"another trace of this set runs on this host, process {holder} ({path})") from None
    try:
        os.write(handle, f"{os.getpid()} {platform.node()}\n".encode("ascii"))
        os.close(handle)
        yield
    finally:
        with contextlib.suppress(OSError):
            path.unlink()


def default_tracer(research_set, state, variant):
    """rt_channel.Tracer on the room of one clutter state. Needs the simulation environment."""
    from . import rt_channel

    with clutter_room(research_set.common["clutter"][state]["objects"]):
        return rt_channel.Tracer(research_set.tracer_config(state), research_set.base, variant)


def trace_set(research_set, output_dir, variant, excluded=(), progress=None, tracer_factory=default_tracer):
    """Trace every episode of a set into a new directory and return the set manifest.

    The trace can be stopped and started again: episodes are written one by one into
    <output_dir>.partial, an episode that is complete there is kept, and the directory gets its
    name when the manifest of the set is written. A set is never overwritten.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ResearchError(f"{output_dir} already exists. A research set is never overwritten.")
    plans = plan(research_set, excluded)
    staging = output_dir.with_name(output_dir.name + PARTIAL)
    (staging / "episodes").mkdir(parents=True, exist_ok=True)
    with trace_lock(staging):
        for leftover in (staging / "episodes").iterdir():
            if not leftover.name.startswith("ep-"):
                shutil.rmtree(leftover)  # the staging directory of an entry that an earlier start was writing
        began, timing, kept = time.monotonic(), [], 0
        done = 0
        for state in research_set.common["clutter"]:
            todo = [item for item in plans if item["condition"]["clutter"] == state]
            waiting = [item for item in todo if not _complete(staging / "episodes" / item["episode_id"])]
            kept += len(todo) - len(waiting)
            done += len(todo) - len(waiting)
            if not waiting:
                continue
            tracer = tracer_factory(research_set, state, variant)
            try:
                for number, item in enumerate(waiting):
                    target = staging / "episodes" / item["episode_id"]
                    if target.exists():
                        shutil.rmtree(target)  # an entry that was cut short: only this trace wrote it
                    started = time.monotonic()
                    arrays, truth, measured, parts = tracer.pair(item["schedule"], item["motion"], item["noise"])
                    labels = _labels(research_set, item, truth)
                    description = tracer.description(file_sha256(research_set.path), parts, labels=labels,
                                                     motion=item["motion"])
                    episodes.export(target, item["episode_id"], item["schedule"], description, arrays, truth, measured)
                    timing.append({"episode_id": item["episode_id"], "clutter": state, "first_of_tracer": number == 0,
                                   "opportunities": len(item["schedule"].opportunities),
                                   "seconds": time.monotonic() - started})
                    done += 1
                    if progress:
                        progress(done, len(plans), item)
            finally:
                tracer.close()
        manifest = write_manifest(staging, research_set, plans, excluded, variant,
                                  {"seconds": time.monotonic() - began, "episodes_traced": len(timing),
                                   "episodes_kept_from_an_earlier_start": kept, "per_episode": timing,
                                   "seconds_per_opportunity": seconds_per_opportunity(timing), "node": platform.node(),
                                   "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    staging.rename(output_dir)
    return manifest


def seconds_per_opportunity(timing):
    """Median wall time per opportunity over the traced episodes, without the first episode of each tracer
    where another exists: that one loads the scene and compiles the kernels."""
    steady = [row for row in timing if not row["first_of_tracer"]] or timing
    rates = sorted(row["seconds"] / row["opportunities"] for row in steady)
    return rates[len(rates) // 2] if rates else None


def write_manifest(directory, research_set, plans, excluded, variant, trace):
    """Write manifest.json of a set whose episodes are complete under directory/episodes."""
    directory, rows = Path(directory), []
    common = research_set.common
    visited = {group: set() for group in GROUPS}
    for item in plans:
        path = directory / "episodes" / item["episode_id"] / "manifest.json"
        entry = json.loads(path.read_text(encoding="ascii"))
        labels, present = entry["labels"], entry["cases"][1]
        visited[item["group"]].update(tuple(value) for value in labels["cells"])
        rows.append({"episode_id": item["episode_id"], "pair_key": item["pair_key"], "trajectory": item["trajectory"],
                     "group": item["group"], "index": item["index"], "condition": item["condition"],
                     "directory": f"episodes/{item['episode_id']}", "manifest_sha256": file_sha256(path),
                     "files": {name: {"sha256": record["sha256"], "bytes": record["bytes"]}
                               for name, record in sorted(entry["files"].items())},
                     "realizations": {case["id"]: case["realization_id"] for case in entry["cases"]},
                     "opportunities": len(entry["opportunities"]), "cells": labels["cells"],
                     "scattered_to_direct_db": present["measured"]["scattered_to_direct_db"]["median"]})
    total = common["position_grid"]["rows"] * common["position_grid"]["cols"]
    manifest = {
        "schema": SET_SCHEMA, "set_id": research_set.set_id, "status": research_set.config["status"],
        "access": "offline_stimulus_and_evaluator", "kind": research_set.kind, "cell": research_set.cell,
        "probe_of": research_set.probe_of, "config": research_set.config, "config_sha256": research_set.config_sha256,
        "common": common, "common_sha256": research_set.common_sha256,
        "profile_sha256": cells.profile_sha256(research_set.profile),
        "trace_schedule": {"cell_pattern": research_set.cell_pattern, "pattern": research_set.pattern,
                           "slots": research_set.slot_sources(), "periods": research_set.periods,
                           "base_grant": research_set.base.grant_id},
        "position_grid": sets.grid_record(common),
        "groups": {group: [t["id"] for t in common["trajectories"] if t["group"] == group and t["id"] not in excluded]
                   for group in GROUPS},
        "excluded_trajectories": sorted(excluded),
        "assignment_sha256": assignment_sha256(common),
        "assignment_rule": "an episode has the group of its trajectory; the assignment is part of the common file of "
                           "the sets and was fixed before an episode was traced or a window was cut",
        "conditions": conditions(common), "episodes": rows,
        "counts": {"episodes": len(rows), "target_present_runs": len(rows), "target_absent_runs": len(rows),
                   "by_group": {group: sum(row["group"] == group for row in rows) for group in GROUPS},
                   "opportunities": sum(row["opportunities"] for row in rows),
                   "bytes": sum(entry["bytes"] for row in rows for entry in row["files"].values())},
        "coverage": {"cells": total, "by_group": {group: len(visited[group]) for group in GROUPS},
                     "training_fraction": len(visited["training"]) / total,
                     "minimum_training_fraction": research_set.config["min_training_coverage"]},
        "calibration_episodes": "case a of every episode of the training group",
        "mitsuba_variant": variant, "trace": trace}
    (directory / "manifest.json").write_bytes(_text(manifest))
    return manifest


# ---------------------------------------------------------------- reading a set
def load_manifest(directory):
    manifest = _read(Path(directory) / "manifest.json", SET_SCHEMA)
    try:
        declared = {t["id"]: t["group"] for t in manifest["common"]["trajectories"]}
        groups, rows = manifest["groups"], manifest["episodes"]
        named = [name for group in GROUPS for name in groups[group]]
        if set(groups) != set(GROUPS) or len(set(named)) != len(named) \
                or any(declared.get(name) != group for group in GROUPS for name in groups[group]):
            raise ResearchError(f"{directory}: the groups are not a partition of the trajectories")
        if manifest["assignment_sha256"] != assignment_sha256(manifest["common"]):
            raise ResearchError(f"{directory}: the trajectory assignment changed after it was fixed")
        for row in rows:
            if declared.get(row["trajectory"]) != row["group"] or row["trajectory"] not in groups[row["group"]]:
                raise ResearchError(f"{directory}: episode {row['episode_id']} is not in the group of its trajectory")
        counts = manifest["counts"]
        if counts["episodes"] != len(rows) or len({row["episode_id"] for row in rows}) != len(rows) \
                or counts["by_group"] != {group: sum(row["group"] == group for row in rows) for group in GROUPS}:
            raise ResearchError(f"{directory}: the counts of the set manifest differ from its episodes")
    except (KeyError, TypeError) as error:
        raise ResearchError(f"{directory}: the set manifest is incomplete: {error!r}") from None
    return manifest


def rows_of(manifest, group, protocol, named_sha256=None):
    """The episodes of one group, for a run that may read it (rule 1 of the study).

    training and validation are open. held_out is read only by a run that names the frozen
    protocol by its hash, and reserve by no run of protocol version 1.
    """
    try:
        ws.check_read(group, protocol, named_sha256)
    except ws.WorkshopError as error:
        raise ResearchError(f"the set {manifest['set_id']}: {error}") from None
    return [row for row in manifest["episodes"] if row["group"] == group]


def _verify_row(directory, row):
    path = directory / row["directory"]
    try:
        if file_sha256(path / "manifest.json") != row["manifest_sha256"]:
            return f"the manifest of episode {row['episode_id']} differs from the set manifest"
        for name, entry in row["files"].items():
            if (path / name).stat().st_size != entry["bytes"] or file_sha256(path / name) != entry["sha256"]:
                return f"{name} of episode {row['episode_id']} differs from the size or hash in the set manifest"
    except OSError as error:
        return f"episode {row['episode_id']} cannot be read: {error}"
    return None


def verify_set(directory, workers=8):
    """Verify every file of every episode of a set against its manifests. Returns (manifest, facts).

    Every hash is computed again. The entries are opened by the accepted reader in check_entry,
    one of each set at the gate, because that reader scans every sample in Python.
    """
    directory = Path(directory)
    manifest = load_manifest(directory)
    began = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        problems = [found for found in pool.map(lambda row: _verify_row(directory, row), manifest["episodes"]) if found]
    if problems:
        raise ResearchError(f"{directory}: {problems[0]}" + (f" (and {len(problems) - 1} more)" if len(problems) > 1 else ""))
    files = sum(len(row["files"]) for row in manifest["episodes"])
    return manifest, {"episodes": len(manifest["episodes"]), "files": files + len(manifest["episodes"]),
                      "bytes": manifest["counts"]["bytes"], "seconds": time.monotonic() - began,
                      "manifest_sha256": file_sha256(directory / "manifest.json")}


def check_entry(directory, row, tolerance):
    """The analytic checks that Sprint 2.2 accepted for an entry of a room set, on one entry.

    The accepted reader verifies the entry. The shortest path of the target-absent case has the
    free-space delay, gain and per-element phase of the recorded geometry, every opportunity of the
    target-present case has a scattered path, and the paths agree with Paths.cfr of the solver.
    Returns (problems, facts).
    """
    entry = episodes.open_episode(Path(directory) / row["directory"])
    absent, present = (case["measured"] for case in entry.manifest["cases"])
    amplitude, delay, phases = episodes.free_space_paths(entry.manifest["geometry"], entry.manifest["target"], 0.0,
                                                         entry.grant.carrier_hz, False)[0]
    got = absent["direct_path"]
    errors = [abs(got["delay_ns"] - 1e9 * delay) / (1e9 * delay)]
    errors += [abs(value - amplitude) / amplitude for value in got["amplitude"]]
    errors += [abs(math.remainder(value - wanted, 2 * math.pi)) for value, wanted in zip(got["phase_rad"], phases)]
    solver = max(absent["solver_cfr_max_relative_error"], present["solver_cfr_max_relative_error"])
    validity = present["path_validity"]["max_relative_error"]
    facts = {"episode_id": row["episode_id"], "direct_error": max(errors), "solver_error": solver,
             "scattered_paths": present["scattered_paths"], "background_paths": present["background_paths"],
             "scattered_to_direct_db": present["scattered_to_direct_db"]["median"], "path_validity": validity,
             "h_shape": entry.h_shape, "snr_db": entry.manifest["noise"]["snr_db"],
             "sigma": entry.manifest["noise"]["sigma"], "scene_sha256": entry.manifest["scene"]["sha256"],
             "clutter": row["condition"]["clutter"], "opportunities": len(entry.schedule.opportunities)}
    problems = []
    if max(errors) > 10 * tolerance["direct_relative"]:
        problems.append(f"the direct path departs from free space by {max(errors):.1e}")
    if present["scattered_paths"][0] < 1 or solver > tolerance["solver_cfr_relative"]:
        problems.append(f"{present['scattered_paths'][0]} scattered path(s) at the poorest opportunity, Paths.cfr "
                        f"agreement {solver:.1e}")
    if entry.h_shape[-1] != cells.derived(_profile_of(entry))["subcarriers"]:
        problems.append("the arrays do not cover the whole carrier of the cell")
    if entry.manifest["labels"]["condition"] != row["condition"] \
            or entry.manifest["noise"]["snr_db"] != row["condition"]["snr_db"]:
        problems.append("the condition of the entry is not that of its row")
    return problems, facts


def _profile_of(entry):
    return cells.load(entry.manifest["labels"]["cell"])


# ---------------------------------------------------------------- the index and the parameter table
def episode_index(found):
    """episode_index.json: every set with its hash, its counts and what identifies its arrays.

    found maps a set_id to (directory, manifest, facts of verify_set).
    """
    listed = {}
    for set_id, (directory, manifest, facts) in sorted(found.items()):
        first = json.loads((Path(directory) / manifest["episodes"][0]["directory"] / "manifest.json")
                           .read_text(encoding="ascii"))
        by_condition = {}
        for row in manifest["episodes"]:
            key = f"{row['condition']['clutter']}/snr{row['condition']['snr_db']:g}"
            by_condition.setdefault(row["group"], {}).setdefault(key, 0)
            by_condition[row["group"]][key] += 1
        listed[set_id] = {
            "directory": str(directory), "sha256": facts["manifest_sha256"], "config_sha256": manifest["config_sha256"],
            "common_sha256": manifest["common_sha256"], "profile_sha256": manifest["profile_sha256"],
            "cell": manifest["cell"], "kind": manifest["kind"], "sources": manifest["config"]["sources"],
            "assignment_sha256": manifest["assignment_sha256"], "counts": manifest["counts"],
            "by_condition": by_condition, "coverage": manifest["coverage"], "trace_schedule": manifest["trace_schedule"],
            "excluded_trajectories": manifest["excluded_trajectories"],
            "verified": {key: facts[key] for key in ("episodes", "files", "bytes", "seconds")},
            "axes": first["axes"], "geometry_frame": first["geometry"]["frame"], "software": first["software"],
            "solver": first["solver"], "calibration_rule": first["calibration"]["grid_gain_rule"],
            "noise_definition": first["noise"]["definition"], "time_evolution": first["time_evolution"]["method"],
            "exporter_modules": first["provenance"]["modules"],
            "episodes_sha256": sha256_of([[row["episode_id"], row["manifest_sha256"]] for row in manifest["episodes"]]),
            "trace_seconds": manifest["trace"]["seconds"], "mitsuba_variant": manifest["mitsuba_variant"]}
    return {"schema": INDEX_SCHEMA, "index": "I-03", "sets": listed,
            "total": {"sets": len(listed), "episodes": sum(item["counts"]["episodes"] for item in listed.values()),
                      "opportunities": sum(item["counts"]["opportunities"] for item in listed.values()),
                      "bytes": sum(item["counts"]["bytes"] for item in listed.values())}}


def parameters(research_sets):
    """The parameter table of the generator, which the paper prints: one record and its rows."""
    common = research_sets[0].common
    scene, solver, target = common["scene"], common["solver"], common["target"]
    states = {name: [{"id": item["id"], "material": item["material"],
                      "size_m": [round(b - a, 6) for a, b in zip(item["min_m"], item["max_m"])],
                      "min_m": item["min_m"]} for item in state["objects"]] for name, state in common["clutter"].items()}
    by_group = {group: sum(t["group"] == group for t in common["trajectories"]) for group in GROUPS}
    speeds = sorted({t["speed_m_s"] for t in common["trajectories"]})
    rows = [
        ["Scene", f"{common['scene_entry']}: a procedural room of {scene['size_m'][0]:g} by {scene['size_m'][1]:g} by "
                  f"{scene['size_m'][2]:g} m, the room of the demonstration"],
        ["Materials (ITU-R P.2040)", f"floor {scene['materials']['floor']}, ceiling {scene['materials']['ceiling']}, walls "
                                     f"{scene['materials']['walls']}, thickness {scene['thickness_m']:g} m"],
        ["Transmitter (UE)", f"one element at {common['endpoints']['ue_tx_m']} m"],
        ["Receiver (gNB)", f"{research_sets[0].profile['antennas']['rx_ports']} elements at "
                           f"{common['array']['spacing_wavelengths']:g} wavelengths, pattern {common['array']['pattern']}, "
                           f"polarization {common['array']['polarization']}, at {common['endpoints']['gnb_rx_m']} m, yaw "
                           f"{common['endpoints']['gnb_yaw_rad']:.4f} rad"],
        ["Target", f"{target['model']}: TR 38.901 sensing target of the type human with its RCS model, random components "
                   f"off, center at {target['center_height_m']:g} m, facing its walking direction"],
        ["Solver", f"Sionna RT 2.2.0, PathSolver for the background and RCSSolver for the target, joined by Paths.concat; "
                   f"depth {solver['background']['max_depth']} and {solver['background']['samples_per_src']} samples for "
                   f"the background, depth {solver['scattered']['max_depth']} and {solver['scattered']['samples_per_sp']} "
                   f"samples for the target; line of sight and specular reflection, no refraction, no diffraction, no "
                   f"diffuse reflection; seed {solver['seed']}, deterministic"],
        ["Time evolution", "the geometry is traced again at the slot start of every opportunity; inside the slot each "
                           "path phase advances by its Doppler shift, at the useful start of every symbol"],
        ["Trajectories", f"{len(common['trajectories'])} in an area of {common['area']['x_m']} by {common['area']['y_m']} "
                         "m: " + ", ".join(f"{by_group[group]} {group}" for group in GROUPS)
                         + f"; walking speeds {', '.join(f'{speed:g}' for speed in speeds)} m/s"],
        ["Clutter states", "; ".join(f"{name}: " + (", ".join(f"{item['material']} box {item['size_m']} m"
                                                             for item in objects) or "nothing added")
                                     for name, objects in states.items())],
        ["Noise", "circular complex Gaussian on every resource element and receive port, one realization shared by both "
                  "members of a pair; SNR " + ", ".join(f"{level:g}" for level in common["noise"]["levels_snr_db"])
                  + " dB against the mean power of the target-absent channel on the occupied elements of the first "
                    "opportunity"],
        ["Conditions", f"{NOISE_LEVELS} noise levels by {CLUTTER_STATES} clutter states; an episode has one, and both "
                       "members of its pair share it"],
    ]
    for item in research_sets:
        rows.append([f"Set {item.set_id}", f"{item.cell}, {item.profile['carrier']['grid_size_rb']} blocks at "
                                           f"{item.profile['carrier']['scs_khz']} kHz, carrier "
                                           f"{item.profile['carrier']['carrier_hz'] / 1e9:g} GHz; {item.periods} TDD periods "
                                           f"on slot(s) {item.slots} for {', '.join(item.config['sources'])}"])
    return {"schema": PARAMETERS_SCHEMA, "index": "I-03", "common_sha256": research_sets[0].common_sha256,
            "label": "generator parameters, as configured: a parameter is no result",
            "scene": scene, "endpoints": common["endpoints"], "array": common["array"], "target": target,
            "solver": solver, "area": common["area"], "position_grid": common["position_grid"], "clutter": states,
            "noise": common["noise"], "trajectories": by_group, "rows": rows}


def parameters_markdown(record):
    lines = ["| Parameter | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in record["rows"]]
    return "\n".join(lines) + "\n"
