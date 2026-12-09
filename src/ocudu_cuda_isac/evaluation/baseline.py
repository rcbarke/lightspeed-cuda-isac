"""The record of the accepted demonstration and the comparison of a later tree with it (Sprint 4.7, selector demo_guard).

The demonstration that Sprints 0 to 4.5 and 5.2 accepted is what reviewers are shown while the
study behind it is built. Rule G1 of the plan of the study defines it by one record,
demo-baseline/v1 in experiments/demo/baseline.json, which is written once at the accepted tree
and replaced only by an amendment that names its reason. This module holds the record and
everything that is decided from it without hardware:

  Groups       the files that the record lists by hash, each group with its rule:
                 frozen   rule G2: the profile, the configurations it names, the episode set
                          and the grant records of the demonstration, the page and the receiver
                          patch series. A file that changed or is gone is amended.
                 native   rule G3: every file of the three native trees. A file that the record
                          does not hold is added; a build list or a README that only gained
                          lines is wired; both pass, with the rebuild they call for. Any other
                          change of a file the record holds is amended.
                 suite    rule G9: the test modules of the demonstration suite and every file
                          under tests/ that they read. A change is amended.
                 shared   rule G8: the code that a deployment runs and may gain entries and
                          options. A change is touched: it passes, and the demonstration suite
                          is owed on the new bytes before the patch is accepted.
  Recipes      the Makefile recipes of the demonstration, of what the three top-level scripts
               call and of every gate of Sprints 0 to 4.5 and 5.2. A recipe that changed fails,
               a new target passes.
  Schemas      every schema name that the package and the scripts hold as a constant.
  Launch       the specification that scripts/run_demo.py resolves for each scenario, with host
               paths removed. scripts/demo_guard.py resolves it through a bench double, so
               that the comparison needs no hardware; this module compares two of them.
  Hardware     what only the DGX Spark can say, recorded by write: the tools by hash, the units
               of the cuSense plan and the engine, the recorded inputs, the counts that the
               schedule fixes, and the reference: the kept O3 records of one capture-only visit
               with the logit and the location cell of each of their windows.
  Suites       tests/suites.json names the modules of the demonstration suite. Every other
               test module is of the twin suite, which runs with every patch. The demonstration
               suite runs at the end of a stage, and before that whenever a file it reads has
               other bytes than at its last pass on this host: the receipt
               build/demo/suite.json holds the hashes of that pass.
  Lock         rule G5: one deployment or one experiment on a host.

Nothing here starts a process, imports a script or reads a clock: scripts/demo_guard.py holds
the side that asks the machine. Standard library only. ASCII only.
"""

import ast
import hashlib
import json
import os
from pathlib import Path
import re

SCHEMA = "demo-baseline/v1"
BASELINE_FILE = "experiments/demo/baseline.json"
TAG_PREFIX = "demo-baseline-"
SUITES_SCHEMA = "test-suites/v1"
SUITES_FILE = "tests/suites.json"
RECEIPT_SCHEMA = "demo-suite-receipt/v1"
RECEIPT_FILE = "build/demo/suite.json"
HOLD_SCHEMA = "host-hold/v1"
DEMO_STATE = "build/demo/current"
STUDY_STATE = "build/study/current"
PROFILE = "experiments/demo/profile.json"
MAKEFILE = "Makefile"

# Rule G2. The profile names its launch and level configurations; its stream and page settings are sections of it.
FROZEN_FILES = (PROFILE, "configs/episodes/demo_set.json", "gui/index.html", "patches/ocudu/series.json")
FROZEN_GLOBS = ("configs/grants/*.json", "patches/ocudu/*.patch")
# Rule G3. The rebuild that a file added to a tree, or wired into it, calls for: a receipt binds every file.
NATIVE_TREES = {"native/ocudu_adapter": ("make adapter-build-o3",),
                "native/obs_ring": ("make adapter-build-o3", "make core-build"),
                "native/sense_core": ("make core-build",)}
WIRABLE = ("CMakeLists.txt", "README.md")
# Rule G8. What a deployment runs and its unit suite reads, beside the groups above.
SHARED_TREES = ("src", "scripts", "configs", "environments", "patches", "gui")
SHARED_FILES = ("pyproject.toml", "build-demo.sh", "start-demo.sh", "stop-demo.sh", "ext/lock.json", ".gitmodules")
SUITE_TREE = "tests"
# What a receipt of the demonstration suite takes the hashes of: every tree a group lists files of.
WATCHED_TREES = SHARED_TREES + tuple(NATIVE_TREES) + (SUITE_TREE, "experiments/demo")
# What tests of the demonstration suite read and no deployment runs: the Makefile, the documents that their
# tree cases check and the hosted workflow. No group of a record lists them, and a receipt of the suite does.
READ_FILES = (MAKEFILE, "README.md")
READ_TREES = ("docs", ".github/workflows")
# The Makefile lines of the demonstration: its targets, what the three top-level scripts call, and the gates.
DEMO_TARGETS = ("demo", "demo-test", "demo-page", "demo-show", "demo-kpi", "gui-replay")
SCRIPT_TARGETS = ("env", "hydrate", "env-full", "core-env", "native-build-o3", "adapter-build-o3", "core-build",
                  "mps-stop", "relink")
GATE_TARGETS = ("accept-s0", "accept-s1", "accept-s1.1", "accept-s1.2", "accept-s2", "accept-s2.1", "accept-s2.2",
                "accept-s2.3", "accept-s2.4", "accept-s3.1", "accept-s3.2", "accept-s3.3", "accept-s3.4", "accept-s3.5",
                "accept-s3.6", "accept-s4.1", "accept-s4.2", "accept-s4.3", "accept-s4.4", "accept-s4.5", "accept-s5.2")
RECORDED_TARGETS = DEMO_TARGETS + SCRIPT_TARGETS + GATE_TARGETS
SCHEMA_TREES = ("src/ocudu_cuda_isac", "scripts")
# The counts of a scorecard that the offered schedule and the entries fix before a run: those of the Sprint 4.3 gate.
FIXED = ("radio.releases.offered", "radio.lead_in.decodes")
FIXED_ENDS = (".scheduled", ".offered_bits", ".windows.eligible", ".target_present.eligible", ".target_absent.eligible")
LOGIT_TOLERANCE = 1e-6
# Recorded and not graded: a median that moves by more than this is printed as a note. Proposed.
TRIPWIRES_US = {"pusch_service": 30.0, "cusense_boundary": 50.0}
RECORD_FIELDS = ("schema", "version", "previous", "reason", "written", "frozen", "native", "suite", "shared", "recipes",
                 "schemas", "launch", "hardware")
TARGET = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)\s*:(?!=)\s*(.*)$")
VARIABLE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\?=|:=|\+=|=)")
SCHEMA_VALUE = re.compile(r"^[a-z0-9][a-z0-9_.-]*(/[a-z0-9_.-]+)*/v\d+$")
RUNNER = re.compile(r"python[^ ]* [^ ]*scripts/run_demo\.py")


class BaselineError(ValueError):
    """A record cannot be written, read or amended as it was asked. Nothing was written."""


# ---------------------------------------------------------------- files and their hashes
def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_of(value):
    return hashlib.sha256(canonical(value).encode("ascii")).hexdigest()


def local_product(parts):
    """Is a path, by its parts, a product of this host and no file of the tree?

    The byte code of an interpreter, the metadata of an editable install and the directory of a
    tool whose name begins with a dot are made on each host and are never committed: a record
    that listed them would hold for one host alone.
    """
    return any(part == "__pycache__" or part.endswith(".egg-info") or (part.startswith(".") and part != ".github")
               for part in parts[:-1]) or parts[-1].endswith((".pyc", ".pyo", ".pyd"))


def listing(root, relative):
    """Every file under a tree of the checkout, as sorted paths relative to the checkout. A tree that is absent is empty.

    A product of the host is no file of the tree: see local_product().
    """
    root, tree = Path(root), Path(root) / relative
    if tree.is_file():
        return [Path(relative).as_posix()]
    return sorted(path.relative_to(root).as_posix() for path in tree.rglob("*")
                  if path.is_file() and not local_product(path.relative_to(root).parts))


def hashes(root, paths):
    """The hash of each path as the tree holds it now, and None for one that is gone."""
    root = Path(root)
    return {path: file_sha256(root / path) if (root / path).is_file() else None for path in paths}


def line_digests(path):
    """One short digest per line of a text file: enough to tell whether a later version only gained lines."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return [hashlib.sha256(line.encode("utf-8")).hexdigest()[:16] for line in text.split("\n")]


def lost_lines(before, now):
    """The numbers, from 1, of the lines of an earlier version that a later one no longer holds in their order."""
    lost, position = [], 0
    for number, digest in enumerate(before, 1):
        try:
            position = now.index(digest, position) + 1
        except ValueError:
            lost.append(number)
    return lost


def tree_sha256(root, paths):
    """One hash for a set of files: the text "path:sha256" of each, in the order of the paths, one per line."""
    found = hashes(root, sorted(paths))
    return text_sha256("".join(f"{path}:{found[path]}\n" for path in sorted(found)))


# ---------------------------------------------------------------- the two suites
def load_suites(root):
    """The suite list of the checkout, tests/suites.json, checked. Raises BaselineError."""
    path = Path(root) / SUITES_FILE
    try:
        suites = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise BaselineError(f"cannot read {SUITES_FILE}: {error}") from None
    listed = suites.get("demonstration") if isinstance(suites, dict) else None
    if not isinstance(suites, dict) or suites.get("schema") != SUITES_SCHEMA or not isinstance(listed, list) \
            or any(not isinstance(name, str) for name in listed) or len(set(listed)) != len(listed):
        raise BaselineError(f"{SUITES_FILE} is a {SUITES_SCHEMA} object whose list demonstration names each test module "
                            "of the demonstration suite once")
    return suites


def test_modules(root):
    """The test modules that discovery finds under tests/, as python -m unittest discover -s tests finds them.

    A module is a file test*.py at the top of tests/ or in a package below it: a directory
    that holds an __init__.py, as every directory above it does.
    """
    root, found = Path(root), []
    top = root / SUITE_TREE

    def walk(directory):
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.name.startswith("test") and path.suffix == ".py":
                found.append(path.relative_to(root).as_posix())
            elif path.is_dir() and (path / "__init__.py").is_file():
                walk(path)

    if top.is_dir():
        walk(top)
    return found


def suites_of(root):
    """Which test module is of which suite: {"demo": [...], "twin": [...]}. Raises BaselineError.

    A module that the list names and the tree does not hold is refused: a suite never
    shrinks by a file that went missing.
    """
    listed, found = load_suites(root)["demonstration"], test_modules(root)
    missing = sorted(set(listed) - set(found))
    if missing:
        raise BaselineError(f"{SUITES_FILE} names {missing[0]}, which is no test module of this checkout"
                            + (f", and {len(missing) - 1} more" if len(missing) > 1 else ""))
    return {"demo": [name for name in found if name in set(listed)],
            "twin": [name for name in found if name not in set(listed)]}


def count_cases(path):
    """How many test functions a module defines in its classes, by its syntax tree: nothing is imported."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return sum(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test")
               for node in tree.body if isinstance(node, ast.ClassDef) for item in node.body)


# ---------------------------------------------------------------- what the record lists
def frozen_files(root, strict=True):
    """The files of rule G2 as this tree holds them. With strict a member that is absent is refused."""
    root, found = Path(root), []
    try:
        profile = json.loads((root / PROFILE).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise BaselineError(f"cannot read the profile {PROFILE}: {error}") from None
    # The configurations that the profile names: every text of it that is the path of a JSON file of this tree.
    named = []

    def walk(value):
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and value.endswith(".json") and not os.path.isabs(value) and (root / value).is_file():
            named.append(Path(value).as_posix())

    walk(profile)
    for name in FROZEN_FILES:
        if (root / name).is_file():
            found.append(name)
        elif strict:
            raise BaselineError(f"the tree holds no {name}: rule G2 freezes it")
    globbed = [path.relative_to(root).as_posix() for pattern in FROZEN_GLOBS for path in sorted(root.glob(pattern))]
    if strict and (not named or not any(name.startswith("configs/grants/") for name in globbed)
                   or not any(name.endswith(".patch") for name in globbed)):
        raise BaselineError("the profile names no configuration, or the tree holds no grant record or no receiver patch: "
                            "rule G2 freezes them")
    return sorted(set(found + named + globbed))


def native_files(root):
    return sorted(path for tree in NATIVE_TREES for path in listing(root, tree))


def tree_of(path):
    """The native tree that a path lies in, or None."""
    return next((tree for tree in NATIVE_TREES if path == tree or path.startswith(tree + "/")), None)


def wirable(path):
    return tree_of(path) is not None and Path(path).name in WIRABLE


def suite_files(root, twin):
    """Every file under tests/ but the modules of the twin suite and the suite list: what rule G9 freezes."""
    return [path for path in listing(root, SUITE_TREE) if path not in set(twin) and path != SUITES_FILE]


def shared_files(root, taken):
    """The files of rule G8: what a deployment runs, without what another group lists and without the record itself."""
    found = [path for tree in SHARED_TREES for path in listing(root, tree)]
    found += [name for name in SHARED_FILES if (Path(root) / name).is_file()]
    return sorted(path for path in set(found) if path not in set(taken) and path != BASELINE_FILE)


def recipes_of(text):
    """The targets and the variables of a Makefile: ({target: {"prerequisites", "recipe"}}, {variable: its line}).

    A recipe is the lines that begin with a tab behind a target line, without that tab. A blank
    line and a comment end nothing, as in make. A special target, whose name begins with a dot,
    is not a target here.
    """
    targets, variables, current = {}, {}, None
    for line in text.split("\n"):
        if line.startswith("\t"):
            if current is not None:
                targets[current]["recipe"].append(line[1:])
            continue
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        current = None
        made = VARIABLE.match(line)
        if made:
            variables[made.group(1)] = line.rstrip()
            continue
        made = TARGET.match(line)
        if made:
            current = made.group(1)
            targets[current] = {"prerequisites": made.group(2).strip(), "recipe": []}
    return targets, variables


def makefile_record(root, strict=True):
    """What the record keeps of the Makefile: the recorded targets, every variable and the name of every target."""
    try:
        targets, variables = recipes_of((Path(root) / MAKEFILE).read_text(encoding="utf-8"))
    except OSError as error:
        raise BaselineError(f"cannot read the {MAKEFILE}: {error}") from None
    missing = [name for name in RECORDED_TARGETS if name not in targets]
    if strict and missing:
        raise BaselineError(f"the {MAKEFILE} holds no target {missing[0]}: the record keeps its recipe")
    return {"targets": {name: targets[name] for name in RECORDED_TARGETS if name in targets},
            "variables": variables, "names": sorted(targets)}


def schema_constants(root):
    """Every schema name that a module of the package or a script holds as a constant: {"file:NAME": name}."""
    root, found = Path(root), {}
    for tree in SCHEMA_TREES:
        for relative in listing(root, tree):
            if not relative.endswith(".py"):
                continue
            try:
                module = ast.parse((root / relative).read_text(encoding="utf-8"))
            except (SyntaxError, ValueError):
                continue
            for node in module.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                        and "SCHEMA" in node.targets[0].id and isinstance(node.value, ast.Constant) \
                        and isinstance(node.value.value, str) and SCHEMA_VALUE.match(node.value.value):
                    found[f"{relative}:{node.targets[0].id}"] = node.value.value
    return found


def collect(root, launch=None, strict=True):
    """The part of a record that a tree gives without hardware. Raises BaselineError.

    launch is the launch specification of every scenario as scripts/demo_guard.py resolved it.
    A record that is written on the reference host has one; strict refuses a tree without it.
    """
    root = Path(root)
    if strict and launch is None:
        raise BaselineError("a record holds the launch specification of every scenario")
    frozen, native, split = frozen_files(root, strict), native_files(root), suites_of(root)
    suite = suite_files(root, split["twin"])
    shared = shared_files(root, frozen + native + suite)
    modules = {name: count_cases(root / name) for name in split["demo"]}
    return {"frozen": hashes(root, frozen),
            "native": {"files": hashes(root, native),
                       "wirable": {path: line_digests(root / path) for path in native if wirable(path)}},
            "suite": {"files": hashes(root, suite), "modules": modules, "cases": sum(modules.values())},
            "shared": hashes(root, shared),
            "recipes": makefile_record(root, strict),
            "schemas": schema_constants(root),
            "launch": launch}


# ---------------------------------------------------------------- the record
def new_record(static, hardware, reason, written, version=1, previous=None):
    """One demo-baseline/v1 record. previous names the record it replaces: its version, its hash and its tag."""
    if not isinstance(reason, str) or not reason.strip():
        raise BaselineError("a record names its reason")
    return check_record(dict({"schema": SCHEMA, "version": version, "previous": previous, "reason": reason.strip(),
                              "written": written, "hardware": hardware}, **static))


def check_record(record):
    if not isinstance(record, dict) or record.get("schema") != SCHEMA or set(record) != set(RECORD_FIELDS):
        raise BaselineError(f"a baseline is a {SCHEMA} object with exactly: " + ", ".join(RECORD_FIELDS))
    version, previous = record["version"], record["previous"]
    if type(version) is not int or version < 1 or (version == 1) != (previous is None):
        raise BaselineError("version 1 has no record before it, and every later version names the one it replaced")
    if previous is not None and (not isinstance(previous, dict) or set(previous) != {"version", "sha256", "tag"}
                                 or previous["version"] != version - 1):
        raise BaselineError("a later version names the version, the hash and the tag of the record it replaced")
    for name in ("frozen", "shared"):
        if not isinstance(record[name], dict):
            raise BaselineError(f"the group {name} of a baseline maps a path to its hash")
    if not isinstance(record["native"], dict) or set(record["native"]) != {"files", "wirable"} \
            or not isinstance(record["suite"], dict) or set(record["suite"]) != {"files", "modules", "cases"} \
            or not isinstance(record["recipes"], dict) or set(record["recipes"]) != {"targets", "variables", "names"}:
        raise BaselineError("the groups native and suite and the recipes of a baseline are not whole")
    return record


def record_text(record):
    return json.dumps(check_record(record), indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def write_record(path, record):
    """Write a record into a file that does not exist. A record is never overwritten. Returns its hash."""
    path, text = Path(path), record_text(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="ascii") as stream:
            stream.write(text)
    except FileExistsError:
        raise BaselineError(f"{path} exists already. A baseline is written once and replaced only by an amendment "
                            "(rule G4)") from None
    return text_sha256(text)


def load_record(path):
    """(record, the hash of its file). Raises BaselineError."""
    try:
        data = Path(path).read_bytes()
        record = json.loads(data.decode("ascii"))
    except (OSError, ValueError) as error:
        raise BaselineError(f"cannot read the baseline {path}: {error}") from None
    return check_record(record), hashlib.sha256(data).hexdigest()


def tag_of(record):
    return f"{TAG_PREFIX}{record['version']}"


# ---------------------------------------------------------------- findings
def finding(name, state, detail, **more):
    """One line of a check: its name, pass, fail or note, and what it says."""
    return dict({"name": name, "state": state, "detail": detail}, **more)


def passed(findings):
    return bool(findings) and not any(item["state"] == "fail" for item in findings)


def _some(items, most=6):
    items = list(items)
    return ", ".join(items[:most]) + (f" and {len(items) - most} more" if len(items) > most else "")


def differences(recorded, found, prefix=""):
    """Where two JSON values differ: [(key path, recorded, found)], in the order of the keys."""
    if isinstance(recorded, dict) and isinstance(found, dict):
        made = []
        for key in sorted(set(recorded) | set(found)):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in found:
                made.append((path, recorded[key], None))
            elif key not in recorded:
                made.append((path, None, found[key]))
            else:
                made += differences(recorded[key], found[key], path)
        return made
    if isinstance(recorded, list) and isinstance(found, list) and len(recorded) == len(found):
        made = []
        for index, (left, right) in enumerate(zip(recorded, found)):
            made += differences(left, right, f"{prefix}[{index}]")
        return made
    return [] if recorded == found and type(recorded) is type(found) else [(prefix, recorded, found)]


# ---------------------------------------------------------------- static: a tree against the record
def compare_frozen(record, root):
    listed, now = record["frozen"], hashes(root, record["frozen"])
    amended = [f"{path} ({'gone' if now[path] is None else 'other bytes'})" for path in sorted(listed)
               if now[path] != listed[path]]
    return finding("frozen", "fail" if amended else "pass",
                   f"amended: {_some(amended)}. Rule G2 freezes these files: revert them, or follow rule G4" if amended else
                   f"the {len(listed)} files that rule G2 freezes have the bytes of the baseline: the profile and the "
                   "configurations it names, the episode set and the grant records of the demonstration, the page and "
                   "the receiver patch series", amended=amended)


def compare_native(record, root):
    """Rule G3: [finding]. Added and wired files pass, with the rebuild they call for."""
    root, listed, lines = Path(root), record["native"]["files"], record["native"]["wirable"]
    now = hashes(root, native_files(root))
    amended, wired, rebuilds = [], [], set()
    for path in sorted(listed):
        if now.get(path) == listed[path]:
            continue
        if path not in now:
            amended.append(f"{path} (gone)")
        elif path in lines:
            lost = lost_lines(lines[path], line_digests(root / path))
            if lost:
                amended.append(f"{path} (line {lost[0]} of the baseline is gone or changed"
                               + (f", and {len(lost) - 1} more" if len(lost) > 1 else "") + ")")
            else:
                wired.append(path)
                rebuilds.update(NATIVE_TREES[tree_of(path)])
        else:
            amended.append(f"{path} (other bytes)")
    added = sorted(path for path in now if path not in listed)
    for path in added:
        rebuilds.update(NATIVE_TREES[tree_of(path)])
    called = " and ".join(sorted(rebuilds))
    grown = ((f"; added: {_some(added)}" if added else "") + (f"; wired: {_some(wired)}" if wired else "")
             + (f". A receipt binds every file of its tree: rebuild with {called}, and the built check verifies it"
                if rebuilds else ""))
    return finding("native", "fail" if amended else "pass",
                   f"amended: {_some(amended)}. Rule G3: a native tree grows by new files, and an existing one changes "
                   f"only by an amendment under rule G4{grown}" if amended else
                   f"the {len(listed)} files of the three native trees have the bytes of the baseline{grown}"
                   if not (added or wired) else
                   f"every source file of the {len(listed)} that the baseline holds of the three native trees is unchanged"
                   f"{grown}", amended=amended, added=added, wired=wired, rebuilds=sorted(rebuilds))


def compare_suite(record, root):
    """Rule G9: the demonstration suite keeps its modules, its files and its count."""
    root, held = Path(root), record["suite"]
    now = hashes(root, held["files"])
    amended = [f"{path} ({'gone' if now[path] is None else 'other bytes'})" for path in sorted(held["files"])
               if now[path] != held["files"][path]]
    try:
        split = suites_of(root)
        dropped = sorted(set(held["modules"]) - set(split["demo"]))
        cases = sum(count_cases(root / name) for name in split["demo"])
        problem = None
    except (BaselineError, SyntaxError, OSError) as error:
        split, dropped, cases, problem = {"demo": [], "twin": []}, [], 0, str(error)
    wrong = problem or (f"amended: {_some(amended)}" if amended else None) \
        or (f"{SUITES_FILE} no longer lists {_some(dropped)}" if dropped else None) \
        or (f"the suite holds {cases} cases, and the baseline {held['cases']}" if cases < held["cases"] else None)
    return finding("suite", "fail" if wrong else "pass",
                   f"{wrong}. Rule G9: no test of the demonstration is edited, and its suite does not shrink" if wrong else
                   f"the demonstration suite holds the {len(held['modules'])} modules of the baseline with their bytes, "
                   f"and the {len(held['files']) - len(held['modules'])} files beside them that they read: {cases} "
                   f"cases, {held['cases']} in the baseline; the twin suite holds {len(split['twin'])} module(s)",
                   amended=amended, dropped=dropped, cases=cases, twin=split["twin"])


def compare_shared(record, root):
    """Rule G8: a file that a deployment runs may gain entries. One that changed is touched, and passes."""
    now = hashes(root, record["shared"])
    touched = sorted(path for path in record["shared"] if now[path] != record["shared"][path])
    gone = [path for path in touched if now[path] is None]
    return finding("shared", "note" if touched else "pass",
                   f"touched: {_some(touched)}" + (f" ({len(gone)} of them gone)" if gone else "")
                   + ". Rule G8 lets a shared tool gain entries and options: what a deployment resolves is compared "
                     "below, and the demonstration suite is owed on these bytes" if touched else
                   f"the {len(record['shared'])} files that a deployment runs beside the frozen ones have the bytes of "
                   "the baseline", touched=touched)


def compare_recipes(record, root):
    held = record["recipes"]
    try:
        now = makefile_record(root, strict=False)
    except BaselineError as error:
        return finding("recipes", "fail", str(error))
    wrong = []
    for name in sorted(held["targets"]):
        if name not in now["targets"]:
            wrong.append(f"the target {name} is gone")
        elif now["targets"][name] != held["targets"][name]:
            wrong.append(f"the recipe of {name} changed")
    for name in sorted(held["variables"]):
        if now["variables"].get(name) != held["variables"][name]:
            wrong.append(f"the variable {name} is defined otherwise")
    new = sorted(set(now["names"]) - set(held["names"]))
    return finding("recipes", "fail" if wrong else "pass",
                   f"{_some(wrong)}. The record keeps the Makefile lines of the demonstration: a later target is a new "
                   "one" if wrong else
                   f"the {len(held['targets'])} recipes that the record keeps are those of the baseline: the "
                   f"{len(DEMO_TARGETS)} targets of the demonstration, the {len(SCRIPT_TARGETS)} that the three "
                   f"top-level scripts call and the {len(GATE_TARGETS)} gates of Sprints 0 to 4.5 and 5.2, with "
                   f"{len(held['variables'])} variable(s)"
                   + (f"; new targets: {_some(new)}" if new else ""), changed=wrong, new=new)


def compare_schemas(record, root):
    held, now = record["schemas"], schema_constants(root)
    wrong = [f"{key} is {now[key]!r} and was {held[key]!r}" if key in now else f"{key} ({held[key]}) is gone"
             for key in sorted(held) if now.get(key) != held[key]]
    return finding("schemas", "fail" if wrong else "pass",
                   f"{_some(wrong, 4)}. Rule G8: the schemas that a deployment writes do not change" if wrong else
                   f"the {len(held)} schema names that the package and the scripts held at the baseline are unchanged"
                   + (f"; {len(set(now) - set(held))} were added since" if set(now) - set(held) else ""), changed=wrong)


def compare_launch(recorded, found):
    """The launch specification of every scenario against the record: a finding that names the scenario and the key."""
    if recorded is None:
        return finding("launch", "note", "the baseline holds no launch specification: it was not written by the guard")
    if found is None or "problem" in found:
        return finding("launch", "fail", "the launch specifications cannot be resolved: "
                       + str((found or {}).get("problem", "the runner was not asked")))
    wrong = []
    if found["order"] != recorded["order"]:
        wrong.append(f"the list names {', '.join(found['order'])} and the baseline {', '.join(recorded['order'])}")
    for name in recorded["order"]:
        if name not in found["scenarios"]:
            continue
        for path, before, now in differences(recorded["scenarios"][name], found["scenarios"][name])[:3]:
            wrong.append(f"{name}: {path} is {json.dumps(now)} and the baseline holds {json.dumps(before)}")
    for path, before, now in differences(recorded.get("double"), found.get("double"))[:2]:
        wrong.append(f"the bench double: {path} is {json.dumps(now)} and the baseline holds {json.dumps(before)}")
    return finding("launch", "fail" if wrong else "pass",
                   f"{_some(wrong, 4)}. Rule G8: what the runner resolves for a scenario does not change" if wrong else
                   f"scripts/run_demo.py resolves for each of {len(recorded['order'])} scenarios the launch specification "
                   "of the baseline, on a bench double and with host paths removed: " + ", ".join(recorded["order"]),
                   changed=wrong)


def compare_static(record, root, launch):
    """Every finding of the check static but those that ask the machine: the suite receipt and the tag."""
    return [compare_frozen(record, root), compare_native(record, root), compare_suite(record, root),
            compare_recipes(record, root), compare_schemas(record, root), compare_launch(record["launch"], launch),
            compare_shared(record, root)]


# ---------------------------------------------------------------- the receipt of the demonstration suite
def read_files(root):
    """The documents, the Makefile and the workflow of a tree: what tests of the suite read and no deployment runs."""
    found = [path for tree in READ_TREES for path in listing(root, tree)]
    return sorted(set(found + [name for name in READ_FILES if (Path(root) / name).is_file()]))


def is_read(path):
    return path in READ_FILES or any(path.startswith(tree + "/") for tree in READ_TREES)


def snapshot(root):
    """The hash of every file that a pass of the demonstration suite ran on.

    Those are the files that a group of a record may list, and the documents, the Makefile and
    the workflow that tests of the suite read beside them.
    """
    paths = [path for tree in WATCHED_TREES for path in listing(root, tree)]
    paths += [name for name in SHARED_FILES if (Path(root) / name).is_file()]
    paths += read_files(root)
    return hashes(root, sorted(path for path in set(paths) if path not in (BASELINE_FILE, SUITES_FILE)))


def receipt(root, ran, skipped, seconds, context):
    return dict({"schema": RECEIPT_SCHEMA, "suite": "demo", "ran": ran, "skipped": skipped, "seconds": seconds,
                 "files": snapshot(root)}, **context)


def load_receipt(root):
    """The receipt of the last pass of the demonstration suite on this host, or None."""
    try:
        found = json.loads((Path(root) / RECEIPT_FILE).read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and found.get("schema") == RECEIPT_SCHEMA \
        and isinstance(found.get("files"), dict) else None


def suite_state(record, root, found):
    """Is the demonstration suite owed? A finding: a note when a file that a deployment runs changed since its last pass.

    The files are those that the record lists in its four groups, and every file of a native
    tree as it is now. A file of the twin is none of them, so a patch that only adds files
    owes nothing. A document, the Makefile and the workflow are read by tests of the suite and
    run by no deployment: where only they changed, the suite is not owed before the patch is
    accepted. It is named as due, and runs at the end of the stage as it always does.
    """
    watched = set(record["frozen"]) | set(record["native"]["files"]) | set(record["suite"]["files"]) | set(record["shared"])
    watched |= set(native_files(root))
    if found is None:
        return finding("demonstration suite", "note",
                       f"owed: {RECEIPT_FILE} holds no pass of the demonstration suite on this host. Run it: make "
                       "test-demo", owed=True, changed=[], documents=[])
    now = hashes(root, sorted(watched))
    changed = sorted(path for path in watched if now[path] != found["files"].get(path))
    read = hashes(root, read_files(root))
    documents = sorted(path for path in set(read) | {path for path in found["files"] if is_read(path)}
                       if read.get(path) != found["files"].get(path))
    if changed:
        return finding("demonstration suite", "note",
                       f"owed: {_some(changed)} " + ("has" if len(changed) == 1 else "have") + " other bytes than at its "
                       f"last pass on this host ({found.get('utc')}). Run it before this patch is accepted: make test-demo",
                       owed=True, changed=changed, documents=documents)
    return finding("demonstration suite", "pass",
                   f"its last pass on this host, {found.get('utc')}, ran on the bytes that this tree holds of the "
                   f"{len(watched)} files that a deployment runs and its tests cover: {found['ran']} tests, "
                   f"{found['skipped']} skipped. "
                   + (f"Since then {_some(documents)} changed, which its tests read and no deployment runs: it is not "
                      "owed for that, and runs on these bytes at the end of the stage" if documents else
                      "It is owed again at the end of the stage"), owed=False, changed=[], documents=documents)


def receipt_state(root, found, record=None, complete=False):
    """Did the demonstration suite pass on the bytes of this tree? (current, what to say).

    This is the strict reading, for a gate that would otherwise run the suite: every file
    that the suite ran on counts, a document as much as a source. With a record the files are
    those it lists and the documents, as suite_state() reads them. Without one, on a tree
    whose baseline is not written yet, every file of a watched tree counts. With complete a
    pass that skipped a test is none: a gate needs every test to run.
    """
    if found is None:
        return False, f"{RECEIPT_FILE} holds no pass of the demonstration suite on this host"
    if record is not None:
        state = suite_state(record, root, found)
        changed = state["changed"] + state["documents"]
    else:
        now = snapshot(root)
        changed = sorted(path for path in set(now) | set(found["files"]) if now.get(path) != found["files"].get(path))
    if changed:
        return False, (f"{_some(changed, 4)} " + ("has" if len(changed) == 1 else "have") + " other bytes than at its last "
                       f"pass on this host ({found.get('utc')})")
    if complete and found["skipped"]:
        return False, (f"its last pass on this host ({found.get('utc')}) skipped {found['skipped']} of {found['ran']} "
                       "tests: a gate needs a pass without a skip")
    return True, (f"it passed on the bytes of this tree on {found.get('utc')}: {found['ran']} tests, {found['skipped']} "
                  f"skipped, {found.get('seconds')} s ({RECEIPT_FILE})")


# ---------------------------------------------------------------- deployed: a deployment against the record
def fixed_counts(counts):
    """The counts of one scorecard that the schedule and the entries fix before a run."""
    return {key: value for key, value in sorted((counts or {}).items()) if key in FIXED or key.endswith(FIXED_ENDS)}


def functioning(visits, names, loops):
    """Did every scenario function in every loop, once and in list order? [problems]."""
    wrong = []
    for loop in range(loops):
        mine = [item for item in visits if item.get("loop") == loop]
        order = [item["scenario"] for item in mine]
        if order != list(names):
            wrong.append(f"loop {loop} visited {', '.join(order) or 'nothing'} and the list names {', '.join(names)}")
        for item in mine:
            if item.get("verdict") != "functions":
                wrong.append(f"{item['visit']} does not function: it "
                             + (f"fails at {item.get('first_failed')}: {str(item.get('detail'))[:200]}"
                                if item.get("state") == "ended" else "was interrupted"))
    return wrong


def decodes(visits, resident=True):
    """Every released block of every visit with a receiver decodes to its original bytes: (released, decoded, problems)."""
    released = decoded = 0
    wrong = []
    for item in visits:
        counts = item.get("counts") or {}
        if "radio.releases.released" not in counts:
            continue
        mine = (counts["radio.releases.released"], counts["radio.tb.cuda.decoded"], counts["radio.tb.cuda.resident"])
        released, decoded = released + mine[0], decoded + mine[1]
        if mine[0] != mine[1] or counts["radio.tb.cuda.payload_mismatch"] or (resident and mine[2] != mine[1]):
            wrong.append(f"{item['visit']}: {mine[1]} of {mine[0]} released blocks decoded, {mine[2]} on the resident path, "
                         f"{counts['radio.tb.cuda.payload_mismatch']} with other bytes")
    return released, decoded, wrong


def compare_counts(recorded, found):
    """The fixed counts of each scenario against the record: [problems]."""
    wrong = []
    for name in sorted(recorded):
        if name not in found:
            wrong.append(f"{name}: no visit of the graded loop")
            continue
        for key in sorted(set(recorded[name]) | set(found[name])):
            if recorded[name].get(key) != found[name].get(key):
                wrong.append(f"{name}: {key} is {found[name].get(key)} and the baseline holds {recorded[name].get(key)}")
    return wrong


def window_of(decision):
    """What the record keeps of one scored decision of a sensor: its window, the digest of its input, its logit, its cell."""
    return {"id": decision["window"]["id"], "input_sha256": decision["input"]["sha256"],
            "logit": decision["score"]["logit"], "cell": list(decision["location"]["cell"])}


def compare_windows(reference, replayed, tolerance=LOGIT_TOLERANCE):
    """The windows of a replay against those of the reference, each by the digest of its input.

    The same input gives the same logit within the tolerance and the same location cell. A
    window whose input has another digest was given another input: it is counted and is no
    finding. A window of the reference that the replay did not score is one. Returns
    {"reference", "replayed", "compared", "other_input", "largest", "problems"}.
    """
    mine = {item["id"]: item for item in replayed}
    compared, other, largest, wrong = 0, [], 0.0, []
    for item in reference:
        found = mine.get(item["id"])
        if found is None:
            wrong.append(f"the replay scored no window {item['id']}")
            continue
        if found["input_sha256"] != item["input_sha256"]:
            other.append(item["id"])
            continue
        compared += 1
        apart = abs(float(found["logit"]) - float(item["logit"]))
        largest = max(largest, apart)
        if not apart <= tolerance:
            wrong.append(f"window {item['id']}: the same input gives the logit {found['logit']!r} and the baseline holds "
                         f"{item['logit']!r}, {apart:.3g} apart")
        elif list(found["cell"]) != list(item["cell"]):
            wrong.append(f"window {item['id']}: the same input gives the cell {found['cell']} and the baseline holds "
                         f"{item['cell']}")
    if reference and not compared and not wrong:
        wrong.append(f"none of the {len(reference)} windows was given the input of the reference: nothing was compared")
    return {"reference": len(reference), "replayed": len(replayed), "compared": compared, "other_input": other,
            "largest": largest, "problems": wrong}


def medians_of(visit):
    """The three medians of one visit that the record keeps beside a later one, in microseconds, or None each."""
    figures = (visit or {}).get("figures") or {}
    sensing = (figures.get("sensing") or {}).get("cusense_like") or {}
    return {"pusch_service": (figures.get("service_us") or {}).get("p50"),
            "cusense_boundary": (sensing.get("boundary_us") or {}).get("p50"),
            "first_sample_to_decision": (sensing.get("latency_us") or {}).get("p50")}


def moved(recorded, found, tripwires=None):
    """The medians that moved by more than their tripwire: [(name, recorded, found, tripwire)]. Recorded, not graded."""
    tripwires = TRIPWIRES_US if tripwires is None else tripwires
    return [(name, recorded.get(name), found.get(name), limit) for name, limit in sorted(tripwires.items())
            if recorded.get(name) is not None and found.get(name) is not None
            and abs(found[name] - recorded[name]) > limit]


# ---------------------------------------------------------------- lock: one deployment or one experiment
class Host:
    """What the lock asks of the machine: the arguments of a process, when it started and where it runs."""

    def pids(self):
        try:
            return sorted(int(name) for name in os.listdir("/proc") if name.isdigit())
        except OSError:
            return []

    def args_of(self, pid):
        """The command line of a process as ps prints it, or None when there is no such process."""
        try:
            return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except (OSError, ValueError):
            return None

    def start_of(self, pid):
        """When a process started, in clock ticks since boot: what tells it from a later one with its number."""
        try:
            return int(Path(f"/proc/{int(pid)}/stat").read_text().rsplit(") ", 1)[1].split()[19])
        except (OSError, ValueError, IndexError):
            return None

    def cwd_of(self, pid):
        try:
            return os.readlink(f"/proc/{int(pid)}/cwd")
        except (OSError, ValueError):
            return None


def state_of(path):
    """The lines key=value of a state file, the last value of a key, or None for a file that is absent."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def lock_findings(root, host, clients, me=None):
    """Rule G5: may a run of the study start on this host? [finding], failed when something holds it.

    clients is what the MPS control daemon of the checkout lists: the process numbers of its
    clients, or None when no daemon answers. me is the process that asks, which its own hold
    does not refuse.
    """
    root, found = Path(root), []
    # ---- The deployment that start-demo.sh started: the make of the deployment leads its session.
    demo = state_of(root / DEMO_STATE)
    if demo is None:
        found.append(finding("deployment", "pass", f"{DEMO_STATE} names no deployment"))
    else:
        pid, run = demo.get("pid"), demo.get("run", "a deployment without a name")
        live = pid is not None and "make demo-page" in (host.args_of(pid) or "")
        found.append(finding("deployment", "fail" if live else "pass",
                             f"the deployment {run} is live (process {pid}, make demo-page): one deployment or one "
                             "experiment runs on a host. End it: ./stop-demo.sh" if live else
                             f"{DEMO_STATE} names {run}, and its process {pid} is gone: no deployment is live", run=run,
                             pid=pid))
    # ---- A runner of this checkout that the scripts did not start: make demo in a terminal, or a gate.
    here = str(root.resolve())
    runners = [pid for pid in host.pids() if pid != me and RUNNER.search(host.args_of(pid) or "")
               and host.cwd_of(pid) == here]
    found.append(finding("runner", "fail" if runners else "pass",
                         f"a deployment of this checkout runs that ./start-demo.sh did not start (process "
                         f"{', '.join(str(pid) for pid in runners)}): end it where it was started, with Ctrl-C" if runners
                         else "no runner of the demonstration of this checkout is a process of this host", pids=runners))
    # ---- The clients of the MPS control daemon: every CUDA process of a visit is one.
    found.append(finding("mps", "fail" if clients else "pass",
                         f"the MPS server lists the client(s) {', '.join(str(pid) for pid in clients)}: the GPU is in "
                         "use. Read it: make mps-status" if clients else
                         "no MPS control daemon of this checkout answers: no client" if clients is None else
                         "the MPS control daemon of this checkout lists no client", clients=list(clients or [])))
    # ---- A run of the study that holds the host.
    held = state_of(root / STUDY_STATE)
    if held is None:
        found.append(finding("study", "pass", f"{STUDY_STATE} names no run of the study"))
    else:
        pid, run = held.get("pid"), held.get("run", "a run without a name")
        began = host.start_of(pid) if pid is not None else None
        live = began is not None and str(began) == held.get("start") and str(pid) != str(me)
        found.append(finding("study", "fail" if live else "pass",
                             f"the run {run} of the study holds this host (process {pid}): it ends before another one "
                             "starts" if live else
                             f"{STUDY_STATE} names {run}, " + ("which is the process that asks" if str(pid) == str(me)
                                                              else f"and its process {pid} is gone: nothing holds the host"),
                             run=run, pid=pid))
    return found


def hold(root, run, pid, host, utc):
    """Write the state that tells start-demo.sh and the next launcher that a run of the study holds this host."""
    began = host.start_of(pid)
    if began is None:
        raise BaselineError(f"process {pid} is no process of this host: it cannot hold it")
    if not isinstance(run, str) or not run.strip() or "\n" in run or "=" in run:
        raise BaselineError("a hold names its run in one line")
    path = Path(root) / STUDY_STATE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"schema={HOLD_SCHEMA}\nrun={run.strip()}\npid={int(pid)}\nstart={began}\nsince={utc}\n",
                    encoding="ascii")
    return path


def release(root, pid=None):
    """Remove the hold of a run. With pid only the hold of that process is removed. Returns whether one was."""
    path = Path(root) / STUDY_STATE
    held = state_of(path)
    if held is None or (pid is not None and held.get("pid") != str(pid)):
        return False
    path.unlink()
    return True


# ---------------------------------------------------------------- amend: the next record
def changes(previous, record):
    """What a record changed against the one before it, by group: {group: [what]}."""
    made = {}
    for name, before, now in (("frozen", previous["frozen"], record["frozen"]),
                              ("native", previous["native"]["files"], record["native"]["files"]),
                              ("suite", previous["suite"]["files"], record["suite"]["files"]),
                              ("shared", previous["shared"], record["shared"])):
        found = [f"{path}: " + ("added" if path not in before else "removed" if path not in now else "other bytes")
                 for path in sorted(set(before) | set(now)) if before.get(path) != now.get(path)]
        if found:
            made[name] = found
    for name in ("recipes", "schemas", "launch", "hardware"):
        found = [path for path, _, _ in differences(previous[name], record[name])]
        if found:
            made[name] = found[:40]
    return made


def check_amendment(previous, previous_sha256, reason, tag, tagged_sha256):
    """Refuse an amendment without a reason, without a tag, or behind a tag that does not hold the record in force."""
    if not isinstance(reason, str) or not reason.strip():
        raise BaselineError("an amendment names its reason: why an accepted source changed")
    if not tag:
        raise BaselineError("an amendment needs a tag of the tree before it: the tag is the fallback for a showing "
                            f"(git tag {tag_of(previous)}, after the baseline in force was committed)")
    if tagged_sha256 != previous_sha256:
        raise BaselineError(f"the tag {tag} does not hold the baseline in force, version {previous['version']} "
                            f"{previous_sha256[:16]}: it holds " + (f"{tagged_sha256[:16]}" if tagged_sha256 else "none"))


def amend(previous, previous_sha256, static, hardware, reason, written, tag, tagged_sha256):
    """The record that replaces the one in force, under rule G4. Raises BaselineError.

    tag names the tree before the amendment, and tagged_sha256 is the hash of the baseline
    that this tag holds: it has to be the record in force. Returns (record, what changed).
    """
    check_amendment(previous, previous_sha256, reason, tag, tagged_sha256)
    record = new_record(static, hardware, reason, written, previous["version"] + 1,
                        {"version": previous["version"], "sha256": previous_sha256, "tag": tag})
    listed = changes(previous, record)
    if not listed:
        raise BaselineError("nothing that the record lists changed: there is nothing to amend")
    return record, listed
