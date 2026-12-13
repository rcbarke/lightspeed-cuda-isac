#!/usr/bin/env python3
"""The Framework's receiver on the grids of the study (implementation index I-10, selector framework_pusch).

The pinned Aerial Framework is built in a copy of its tree and run in its own container, never
in isac (rule G7). This tool makes the copy, the image and the build, proves them by the tests of
the pin, exports a stimulus, lowers the engines and replays, and reads what the container wrote.
The two stacks exchange files: nothing of the Framework is imported here.

    python scripts/framework_replay.py plan
        resolve the study, the pin, the paths and the kept runs of this host. Launch nothing
    python scripts/framework_replay.py env [--untimed]
        the copy of the pinned tree with its large-file objects and the recorded patch, the
        image of the pin's own Dockerfile, the configure step and the build: make framework-env
    python scripts/framework_replay.py verify [--untimed]
        the environment proven by the tests of the pin, and the tree held against the pin
    python scripts/framework_replay.py status

The gate of the step, tests/integration/framework_pusch.py, calls the functions of this tool for
the stimuli, the engines, the replays and the timed runner, each in a directory of its run.

    python scripts/framework_replay.py research --capture DIR --output DIR [--filter NAME]
        by hand, and accepting nothing: one kept capture of the matrix of I-06 through the
        Framework, with the frozen chain of that job on the estimates of both receivers

A run of the replay is untimed and supports no latency statement. On the GPU it holds the lock
of rule G5: pass --host-held where a gate holds it already.
"""

import argparse
import difflib
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import framework_pusch as records  # noqa: E402

STUDY = ROOT / "experiments/infocom_ws/framework/framework.json"
RUNS = ROOT / "results/runs"
LFS_HEAD = b"version https://git-lfs.github.com/spec/v1"
TREE_RECORD = "tree.json"
BUILD_RECORD = "build.json"
VERIFY_RECORD = "verify.json"
PATCH_FILE = "isac_ws.patch"
SKIP = (".git", "out")
# The layout of the build area. 2 (2026-12-11): the caches that the build of the pin keeps in the home of its
# container, the source cache of CPM first among them, are directories of the build area and outlive a container.
ENV_LAYOUT = 2
HOME_DIR = "home"
ERROR_WORDS = ("CMake Error", "FAILED:", "error:", "Error:", "fatal:", "Traceback", "No such file",
               "not an existing directory", "Permission denied", "Could not")


class JobError(RuntimeError):
    """The tool cannot do what was asked. The message says why, with the log where there is one."""


def digest(path):
    made = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            made.update(block)
    return made.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")
    os.replace(partial, path)
    return path


def shown(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def printable(text, limit=600):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def run_logged(command, log, timeout, env=None, cwd=None):
    """One command with its output in a log. Returns (status, its last line)."""
    command = [str(word) for word in command]
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "wb") as stream:
        stream.write((shlex.join(command) + "\n").encode())
        stream.flush()
        try:
            status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, env=env, cwd=cwd,
                                    check=False).returncode
        except subprocess.TimeoutExpired:
            stream.write(f"the command did not end within {timeout} s\n".encode())
            status = 124
        except OSError as error:
            stream.write(f"{type(error).__name__}: {error}\n".encode())
            status = 127
    text = Path(log).read_text(errors="replace").strip().splitlines()
    return status, (printable(text[-1], 300) if len(text) > 1 else "")


ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PYTEST_SUMMARY = re.compile(r"^=+ (.*\b(?:passed|failed|skipped|error|errors|deselected)\b.*) in [0-9.]+s.*=+$")
PYTEST_COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?|deselected|xfailed|xpassed)")
CTEST_LINE = re.compile(r"^\s*\d+/\d+ Test\s+#\d+: (\S+) \.+\s*(\*{3}[A-Za-z: ]+?|Passed)\s+[0-9.]+ sec")


def plain(text):
    """A line of a log without the colour codes of a terminal."""
    return ANSI.sub("", text)


def pytest_summary(log):
    """The last summary line of pytest in a log: {"line", "passed", "failed", "skipped", "errors"}, or None.

    The tests of the pin run pytest with colours on, so the line is read without its colour codes.
    """
    try:
        text = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(text):
        found = PYTEST_SUMMARY.match(plain(line).strip())
        if found:
            counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
            for count, word in PYTEST_COUNT.findall(found.group(1)):
                key = "errors" if word.startswith("error") else word
                if key in counts:
                    counts[key] += int(count)
            return dict(counts, line=found.group(1))
    return None


def ctest_results(log):
    """The tests that ctest ran, in order, each with its result: [(name, result)]. The fixtures are among them."""
    try:
        text = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return []
    made = []
    for line in text:
        found = CTEST_LINE.match(plain(line))
        if found:
            made.append([found.group(1), found.group(2).strip("* ")])
    return made


def excerpt(log, limit=24):
    """The lines of a log that say what failed: each line that names an error with the two after it, the earliest
    first, and the last lines of the log. Each with its line number. The last line of a build is often the command
    that failed and not the reason, so a failure is reported with these."""
    try:
        text = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return []
    named = []
    for number, line in enumerate(text):
        if number and any(word in plain(line) for word in ERROR_WORDS):
            named += [other for other in range(number, min(number + 3, len(text))) if other not in named]
    last = [number for number in range(max(len(text) - 6, 1), len(text)) if number not in named[:limit - 6]]
    return [f"{number + 1}: {printable(plain(text[number]), 240)}" for number in sorted(named[:limit - 6] + last)]


def failure(what, status, last, log):
    """The message of a command that failed: its status, its log, and the lines of the log that say why."""
    lines = [f"{what} ended with status {status}: {last} ({shown(log)})"]
    return "\n".join(lines + [f"    | {line}" for line in excerpt(log)])


def need(status, last, log, what):
    if status != 0:
        raise JobError(failure(what, status, last, log))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the plan
def resolve(study_path=None):
    """Everything a run needs, by name and by path. Launches nothing and writes nothing."""
    study = records.load_study(study_path or STUDY)
    lock = load_script("check_pins").load_lock(ROOT)[study["framework"]["pin"]]
    settings = study["framework"]
    area = ROOT / settings["build_area"] / lock["commit"][:12]
    return {"study": study, "study_sha256": digest(study_path or STUDY), "lock": lock, "source": ROOT / lock["path"],
            "area": area, "tree": area / "tree", "engines": area / "engines", "logs": area / "logs",
            "image": f"{settings['image']}:{lock['commit'][:12]}", "stimuli": ROOT / study["stimuli"]["root"],
            "adapter": ROOT / "adapters/aerial_framework", "docker": shutil.which("docker")}


def kept_run(pattern, below, marker):
    """The newest run directory of this host that matches a pattern and holds a file below it, or None."""
    found = [path / below for path in sorted(RUNS.glob(pattern)) if (path / below / marker).is_file()]
    return found[-1] if found else None


def describe(plan, say=print):
    study, lock = plan["study"], plan["lock"]
    say(f"  study: {shown(STUDY)} ({plan['study_sha256'][:16]}), cell {study['cell']}, uplink slot indices "
        f"{study['slots']}, channel filters {', '.join(study['filters'])}")
    say(f"  pin: {lock['name']} {lock['source_ref']} at {lock['commit'][:12]}, checkout {shown(plan['source'])} "
        + ("present" if plan["source"].is_dir() else "absent on this host"))
    say(f"  tree: {shown(plan['tree'])} " + ("made" if (plan["area"] / TREE_RECORD).is_file() else
                                             "not made: make framework-env"))
    say(f"  image: {plan['image']} from {study['framework']['dockerfile']} of the copy; docker "
        + (plan["docker"] or "is not on this host"))
    built = plan["area"] / BUILD_RECORD
    parts = read_json(built).get("parts", {}) if built.is_file() else {}
    say("  build: " + (f"recorded in {shown(built)}: " + (", ".join(f"{name} status {item['status']}"
                                                                    for name, item in parts.items()) or "no part ran")
                       if built.is_file() else "not recorded: make framework-env"))
    absent = 0
    for name in ("reference_pair", "smoke_set"):
        item = study["stimuli"][name]
        marker = "plan.json" if item["kind"] == "capture" else "manifest.json"
        found = kept_run(item["run"], item["below"], marker)
        absent += found is None
        say(f"  kept {name.replace('_', ' ')}: results/runs/{item['run']}/{item['below']} "
            + (f"is {shown(found)}" if found else "is not on this host"))
    return absent


# ---------------------------------------------------------------- the copy of the pinned tree
def lfs_pointer(path):
    """(oid, size) of a large-file pointer, or None for any other file."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 512:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if not data.startswith(LFS_HEAD):
        return None
    fields = dict(line.split(" ", 1) for line in data.decode("ascii", "replace").splitlines() if " " in line)
    oid = fields.get("oid", "")
    return (oid[7:], int(fields.get("size", "0"))) if oid.startswith("sha256:") else None


def patch_of(plan):
    """The recorded patch: the directory of the runner as new files and one add_subdirectory line. Text, as a diff."""
    settings = plan["study"]["framework"]["patch"]
    parts = []
    for path in sorted((ROOT / settings["source"]).iterdir()):
        if path.is_file():
            lines = path.read_text(encoding="ascii").splitlines(keepends=True)
            parts += difflib.unified_diff([], lines, "/dev/null", f"b/{settings['directory']}/{path.name}")
    before = (plan["source"] / settings["cmake"]).read_text(encoding="ascii")
    after = before + ("" if before.endswith("\n") else "\n") + settings["line"] + "\n"
    parts += difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                  f"a/{settings['cmake']}", f"b/{settings['cmake']}")
    return "".join(parts), after


def apply_patch(plan):
    """Apply the recorded patch to the copy and write it beside the copy as a diff. Returns its record."""
    area, tree, settings = plan["area"], plan["tree"], plan["study"]["framework"]["patch"]
    text, after = patch_of(plan)
    (area / PATCH_FILE).write_text(text, encoding="ascii")
    (tree / settings["directory"]).mkdir(parents=True)
    for path in sorted((ROOT / settings["source"]).iterdir()):
        if path.is_file():
            shutil.copyfile(path, tree / settings["directory"] / path.name)
    (tree / settings["cmake"]).write_text(after, encoding="ascii")
    return {"file": shown(area / PATCH_FILE), "sha256": digest(area / PATCH_FILE), "adds": settings["directory"],
            "line": settings["line"], "in": settings["cmake"], "changes_no_source_file": True}


def make_tree(plan, say=print):
    """The copy of the pinned tree in the build area: verified, with its large-file objects, with the patch applied."""
    area, tree, logs = plan["area"], plan["tree"], plan["logs"]
    if (area / TREE_RECORD).is_file():
        say(f"  tree: {shown(tree)} exists and is kept")
        return read_json(area / TREE_RECORD)
    if not plan["source"].is_dir():
        raise JobError(f"the checkout {shown(plan['source'])} of the pin is not on this host")
    status, last = run_logged([sys.executable, ROOT / "scripts/check_pins.py", "--worktrees", "--references"],
                              logs / "check-pins.log", 1800)
    need(status, last, logs / "check-pins.log", "check_pins.py on the checkouts")
    fetched = {"where": None, "objects": 0, "bytes": 0}
    if tree.exists():
        raise JobError(f"{shown(tree)} holds what an interrupted attempt left: remove {shown(area)}, and run again")
    shutil.copytree(plan["source"], tree, symlinks=True, ignore=shutil.ignore_patterns(*SKIP))
    pointers = {path: lfs_pointer(path) for path in tree.rglob("*")}
    pointers = {path: found for path, found in pointers.items() if found}
    if pointers:
        # The checkout holds pointers where the pin holds objects. The checkout is left as it is: a clone of the
        # pinned commit in the build area supplies the objects, and each is held to the hash that its pointer names.
        clone = area / "lfs-clone"
        if clone.exists():
            shutil.rmtree(clone)
        quiet = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
        for command, name, env in ((["git", "clone", "--no-checkout", plan["lock"]["url"], clone], "lfs-clone.log", quiet),
                                   (["git", "-C", clone, "checkout", plan["lock"]["commit"]], "lfs-checkout.log", quiet),
                                   (["git", "-C", clone, "lfs", "pull"], "lfs-pull.log", None)):
            status, last = run_logged(command, logs / name, 7200, env)
            need(status, last, logs / name, "the clone of the pinned commit for its large-file objects (it needs git-lfs "
                                            "and the network)")
        for path, (oid, size) in sorted(pointers.items()):
            source = clone / path.relative_to(tree)
            if not source.is_file() or digest(source) != oid:
                raise JobError(f"{path.relative_to(tree)} of the clone is not the object {oid[:16]} that the pin names")
            shutil.copyfile(source, path)
        shutil.rmtree(clone)
        fetched["where"] = f"a clone of {plan['lock']['url']} at the pinned commit, in the build area"
    fetched["objects"], fetched["bytes"] = len(pointers), sum(size for _, size in pointers.values())
    record = {"schema": "framework-tree/v1", "pin": {key: plan["lock"][key] for key in ("name", "url", "commit", "source_ref")},
              "tree": shown(tree), "made_utc": utc_now(), "host": platform.node(), "patch": apply_patch(plan),
              "large_files": fetched}
    write_json(area / TREE_RECORD, record)
    say(f"  tree: {shown(tree)} made from {shown(plan['source'])}; {fetched['objects']} large-file object(s) placed; "
        f"patch {record['patch']['sha256'][:16]}")
    return record


def check_tree(plan):
    """The copy against the pin: every file of the checkout is in the copy, byte for byte, but the one CMake line.

    A large-file pointer of the checkout is held against the object of the copy by its hash.
    Returns the counts and the files that differ: none, where no file of the pin was edited.
    """
    settings = plan["study"]["framework"]["patch"]
    source, tree = plan["source"], plan["tree"]
    counts, differing = {"files": 0, "identical": 0, "large_files": 0, "patched": 0}, []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if relative.parts[0] in SKIP or path.is_dir() or path.is_symlink():
            continue
        counts["files"] += 1
        other = tree / relative
        pointer = lfs_pointer(path)
        if str(relative) == settings["cmake"]:
            counts["patched"] += other.is_file() and other.read_text(encoding="ascii") == patch_of(plan)[1]
        elif not other.is_file():
            differing.append(str(relative))
        elif pointer and digest(other) == pointer[0]:
            counts["large_files"] += 1
        elif digest(other) == digest(path):
            counts["identical"] += 1
        else:
            differing.append(str(relative))
    added = sorted(path.name for path in (tree / settings["directory"]).iterdir())
    mine = sorted(path.name for path in (ROOT / settings["source"]).iterdir() if path.is_file())
    same = added == mine and all(digest(tree / settings["directory"] / name) == digest(ROOT / settings["source"] / name)
                                 for name in mine)
    return dict(counts, differing=differing[:8], differing_count=len(differing), runner_current=same,
                ok=not differing and counts["patched"] == 1 and same)


# ---------------------------------------------------------------- the container
def docker(plan, script, log, timeout, mounts=(), env=None, detach_name=None, extra=()):
    """One shell command in the container of the pin, on the copy of the tree. Returns (status, last line).

    The container is started as the compose file of the pin starts it, without the devices of a
    fronthaul, which this step does not exercise: the user of the caller through fixuid, the
    network of the host, and the GPU. mounts are directories that the command reads or writes,
    each under its own path.

    The pin is built and used in one container that lives as long as the work, and its build keeps
    state in the home of that container: the source cache of CPM, $HOME/.cache/CPM, holds the script
    of CPM and the source of every dependency that the configure step fetched, and the build reads
    them from there. This tool starts a container for each command and removes it, so those
    directories of the home are directories of the build area, mounted into every container: what
    one command fetched, the next one finds.
    """
    if not plan["docker"]:
        raise JobError("docker is not on this host: the Framework runs in its own container")
    settings = plan["study"]["framework"]
    command = [plan["docker"], "run", "--rm", "--network", "host", "--shm-size", "1g", *settings["gpu_arguments"],
               "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/home/aerial", "-e", "USER=aerial",
               "-e", "NVIDIA_DRIVER_CAPABILITIES=all", "-e", f"AERIAL_FRAMEWORK_ROOT={settings['mount']}",
               "-v", f"{plan['tree']}:{settings['mount']}", "-v", f"{plan['adapter']}:{settings['adapter_mount']}:ro",
               "-w", settings["mount"]]
    for name, inside in sorted(settings["persist"].items()):
        kept = plan["area"] / HOME_DIR / name
        kept.mkdir(parents=True, exist_ok=True)
        command += ["-v", f"{kept}:{inside}"]
    for path in mounts:
        Path(path).mkdir(parents=True, exist_ok=True)
        command += ["-v", f"{Path(path).resolve()}:{Path(path).resolve()}"]
    for name, value in (env or {}).items():
        command += ["-e", f"{name}={value}"]
    if detach_name:
        command += ["--name", detach_name]
    command += [*extra, plan["image"], "-q", "bash", "-lc", script]
    return run_logged(command, log, timeout)


def python_in(plan, arguments):
    """The command line of the adapter's replay.py under the Python of the environment that the pin's build made."""
    settings = plan["study"]["framework"]
    words = [f"{settings['mount']}/{settings['python']}", f"{settings['adapter_mount']}/replay.py", *arguments]
    return f"RAN_ENV_PYTHON_FILE={settings['mount']}/{settings['env_file']} " + shlex.join(str(word) for word in words)


def build_record(plan, say=print):
    """The build record of this host, or a new one of this layout.

    A build directory that was configured before the caches of the container were kept is not
    continued: its configure step fetched the dependencies into a container that no longer exists,
    and its build files name them there. It is removed, the record of that attempt is set aside,
    and the configure step runs again.
    """
    area, settings = plan["area"], plan["study"]["framework"]
    path = area / BUILD_RECORD
    known = read_json(path) if path.is_file() else None
    if known is not None and known.get("layout") == ENV_LAYOUT:
        return known
    stale = plan["tree"] / settings["build_dir"]
    if stale.exists() and not (area / HOME_DIR).is_dir():
        say(f"  build: {shown(stale)} was configured in a container whose caches were not kept. It is removed, and "
            "the configure step runs again")
        shutil.rmtree(stale)
    if known is not None:
        os.replace(path, area / f"build-layout-{known.get('layout', 1)}.json")
    return {"schema": "framework-build/v1", "layout": ENV_LAYOUT, "parts": {}}


def make_env(plan, timed=True, say=print):
    """The image, the configure step and the build, each once and logged. Returns the build record.

    The untimed part, the Python environment with the plugin library and the lowering, is built
    first and is required. The C++ pipeline with the runner is built after it: where it does not
    build, the record holds the message and the untimed part stands without it.
    """
    area, logs, settings = plan["area"], plan["logs"], plan["study"]["framework"]
    times = settings["timeouts_s"]
    tree = make_tree(plan, say)
    known = build_record(plan, say)
    known.update(pin=tree["pin"], patch_sha256=tree["patch"]["sha256"], host=platform.node(), image=plan["image"])
    if not plan["docker"]:
        raise JobError("docker is not on this host: the Framework is built in its own container")
    present = subprocess.run([plan["docker"], "image", "inspect", plan["image"]], capture_output=True, check=False)
    if present.returncode != 0:
        say(f"  image: building {plan['image']} from the Dockerfile of the pin (log: {shown(logs / 'image.log')})")
        status, last = run_logged([plan["docker"], "build", "-t", plan["image"], "-f", plan["tree"] / settings["dockerfile"],
                                   plan["tree"] / settings["context"]], logs / "image.log", times["image"])
        need(status, last, logs / "image.log", "docker build of the image of the pin")
        say("  image: built, status 0")
    else:
        say(f"  image: {plan['image']} exists and is kept")
    inspect = subprocess.run([plan["docker"], "image", "inspect", "--format", "{{.Id}}", plan["image"]],
                             capture_output=True, text=True, check=False)
    known["image_id"] = inspect.stdout.strip() or None

    def part(name, script, timeout, required):
        before = known["parts"].get(name, {})
        if before.get("status") == 0 and before.get("command", script) == script:
            say(f"  {name}: done before, kept")
            return True
        say(f"  {name}: running (log: {shown(logs / (name + '.log'))})")
        status, last = docker(plan, script, logs / f"{name}.log", timeout)
        known["parts"][name] = {"status": status, "last": last, "log": shown(logs / f"{name}.log"), "utc": utc_now(),
                                "command": script, "excerpt": excerpt(logs / f"{name}.log") if status else []}
        write_json(area / BUILD_RECORD, known)
        if status != 0 and required:
            raise JobError(failure(f"{name}, in the container", status, last, logs / f"{name}.log"))
        say(f"  {name}: status {status}")
        for line in known["parts"][name]["excerpt"]:
            say(f"    | {line}")
        return status == 0

    configure = shlex.join(["cmake", "--preset", settings["preset"], *settings["configure_arguments"]])
    build = f"cmake --build {settings['build_dir']} --target "
    part("configure", configure, times["configure"], True)
    part("build-untimed", build + " ".join(settings["targets"]["untimed"]), times["build"], True)
    if timed:
        # The pipeline of the pin first, alone: where it does not build, that is a fact of the pin on this host.
        # The runner of this step after it: where it does not build, that is a fault of this step.
        if not part("build-timed", build + " ".join(settings["targets"]["timed"]), times["build"], False):
            say("  build-timed: the C++ pipeline of the pin did not build on this host; the record holds the message, "
                "and the untimed part stands without it")
        elif part("build-runner", build + " ".join(settings["targets"]["runner"]), times["build"], False):
            say("  build-runner: the C++ pipeline and the runner of this step are built")
        else:
            say("  build-runner: the pipeline of the pin is built and the runner of this step is NOT: send its log")
    # What the configure step fetched: the sources in the cache of CPM, by the name of their directory, and those
    # that FetchContent keeps in the build directory.
    cache = area / HOME_DIR / "cache" / "CPM"
    fetched = sorted(path.name for path in cache.iterdir() if path.is_dir() and path.name != "cpm") if cache.is_dir() else []
    fetched += sorted(path.name for path in (plan["tree"] / settings["build_dir"] / "_deps").glob("*-src"))
    known["fetched"] = fetched
    write_json(area / BUILD_RECORD, known)
    return known


def own_tests(plan, timed=True, say=print, untimed=True):
    """The tests of the pin on this host: the proof that a run of the product counts. Returns {name: record}.

    The tests of the untimed part are the targets that the pin defines for its Python tests of the channel
    estimator and of the inner receiver. Its macro add_trt_engine_python_test appends _fixture to the name it
    is given, and its own script build_trt_engines.py builds them under that name. A target runs the test
    each time: the test of the same name under ctest is a fixture that is skipped where its engines exist.
    Each is run with RAN_ENV_PYTHON_FILE, as ctest runs it. A test of this part is proven where its target
    ends with status 0 and pytest reports at least one test that passed and none that failed.

    The test of the pipeline is run by ctest, which runs the fixtures it requires before it: the record
    names every test that ctest ran with its result.
    """
    logs, settings = plan["logs"], plan["study"]["framework"]
    made = {}

    def report(name, record):
        made[name] = record
        say(f"  {name}: status {record['status']}, {record['states']} (log: {record['log']})")
        for line in record["excerpt"]:
            say(f"    | {line}")

    for target in settings["own_tests"]["untimed"] if untimed else ():
        log = logs / f"own-{target}.log"
        script = (f"RAN_ENV_PYTHON_FILE={settings['mount']}/{settings['env_file']} "
                  f"cmake --build {settings['build_dir']} --target {target}")
        status, last = docker(plan, script, log, settings["timeouts_s"]["tests"])
        summary = pytest_summary(log)
        if summary is None:
            ok, states = status == 0, "no summary line of pytest in the log"
        else:
            ok = status == 0 and summary["passed"] >= 1 and not summary["failed"] and not summary["errors"]
            states = "pytest: " + summary["line"] + ("" if summary["passed"] else ": no test ran, which proves nothing")
        report(target, {"status": status, "last": last, "log": shown(log), "required": True, "ok": ok, "summary": summary,
                        "states": states, "command": script, "excerpt": [] if ok else excerpt(log)})
    if timed:
        name = settings["own_tests"]["timed"]
        log = logs / f"own-{name}.log"
        script = f"ctest --preset {settings['preset']} -R {name} --output-on-failure"
        status, last = docker(plan, script, log, settings["timeouts_s"]["tests"])
        tests = ctest_results(log)
        states = "ctest ran " + (", ".join(f"{test} {result}" for test, result in tests) or "no test that its log names")
        report(name, {"status": status, "last": last, "log": shown(log), "required": False, "ok": status == 0,
                      "tests": tests, "states": states, "command": script, "excerpt": [] if status == 0 else excerpt(log)})
    return made


def describe_container(plan, log):
    """What the container says of itself: the GPU, the versions and the plugin library. A dict, or a JobError."""
    status, last = docker(plan, python_in(plan, ["describe"]) + " > /tmp/describe.json && cat /tmp/describe.json", log, 900)
    need(status, last, log, "the description of the container")
    text = Path(log).read_text(errors="replace")
    try:
        return json.JSONDecoder().raw_decode(text, text.index("\n{") + 1)[0]
    except ValueError:
        raise JobError(f"the container gave no description ({shown(log)})") from None


def proven(plan, about):
    """What the last verification of this build says: {"ok", "states", "utc", "own_tests"}.

    The tests of the pin are run on a build once, by the command verify, and a gate reads their record
    and does not run them again. The record holds the hash of the plugin library that the tests ran
    with: a build whose library has another hash was not verified, and neither was one whose copy of
    the tree differed from the pin.
    """
    path = plan["area"] / VERIFY_RECORD
    again = "run: python scripts/framework_replay.py verify"
    if not path.is_file():
        return {"ok": False, "utc": None, "own_tests": None,
                "states": f"{shown(path)} is absent: this build was not verified. {again}"}
    record = read_json(path)
    tests = record.get("own_tests") or {}
    library = ((record.get("container") or {}).get("plugin") or {}).get("sha256")
    now = ((about or {}).get("plugin") or {}).get("sha256")
    failed = [name for name, item in tests.items() if item.get("required") and not item.get("ok")]
    problems = []
    if not (record.get("tree") or {}).get("ok"):
        problems.append("the copy of the tree differed from the pin when it was verified")
    if not library or library != now:
        problems.append(f"the tests ran with the plugin library {str(library)[:16]} and the build of now holds {str(now)[:16]}")
    if failed or not any(item.get("required") for item in tests.values()):
        problems.append("not every required test of the pin passed: " + (", ".join(failed) or "none is recorded"))
    said = "; ".join(f"{name}: {str(item.get('states', item.get('status')))[:160]}" for name, item in tests.items())
    if problems:
        return {"ok": False, "utc": record.get("utc"), "own_tests": tests,
                "states": f"{shown(path)} of {record.get('utc')} does not prove this build: {'; '.join(problems)}. {again}"}
    return {"ok": True, "utc": record.get("utc"), "own_tests": tests,
            "states": f"the tests of the pin passed on this build, with the plugin library {library[:16]} that the container "
                      f"holds now, as {shown(path)} of {record.get('utc')} records: {said}"}


# ---------------------------------------------------------------- stimuli, engines and replays
def replay_tool(plan, command, arguments, log, timeout, mounts):
    status, last = docker(plan, python_in(plan, [command, *arguments]), log, timeout, mounts)
    need(status, last, log, f"replay.py {command} in the container")
    return last


def lower(plan, stimulus, channel_filter, log, kind="tap", level=None, slots=None):
    """One engine for each uplink slot index of a stimulus, or for the given ones. An engine that exists is kept."""
    arguments = ["--stimulus", stimulus, "--engines", plan["engines"], "--filter", channel_filter, "--kind", kind,
                 "--compile-timeout", plan["study"]["framework"]["timeouts_s"]["lower"]]
    if level is not None:
        arguments += ["--level", level]
    for slot in slots or ():
        arguments += ["--slot", slot]
    return replay_tool(plan, "lower", arguments, log, 4 * plan["study"]["framework"]["timeouts_s"]["lower"],
                       [stimulus, plan["engines"]])


def lower_vector(plan, log):
    settings = plan["study"]["framework"]
    return replay_tool(plan, "lower-vector", ["--tree", settings["mount"], "--engines", plan["engines"], "--level",
                                               plan["study"]["levels"]["timed"], "--compile-timeout",
                                               settings["timeouts_s"]["lower"]],
                       log, 2 * settings["timeouts_s"]["lower"], [plan["engines"]])


def replay(plan, stimulus, channel_filter, output, log, reference="first", limit=0):
    """Every grid of a stimulus through the engine of its slot, into a new directory."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    arguments = ["--stimulus", stimulus, "--engines", plan["engines"], "--filter", channel_filter, "--output", output,
                 "--level", plan["study"]["levels"]["tap"], "--reference", reference]
    if limit:
        arguments += ["--limit", limit]
    return replay_tool(plan, "replay", arguments, log, plan["study"]["framework"]["timeouts_s"]["replay"],
                       [stimulus, plan["engines"], Path(output).parent])


def reference_decode(plan, stimulus, output, log):
    """Every grid through the NumPy reference receiver of the pin: no engine and no GPU."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    return replay_tool(plan, "reference", ["--stimulus", stimulus, "--output", output], log,
                       plan["study"]["framework"]["timeouts_s"]["replay"], [stimulus, Path(output).parent])


def engines_of(plan, cell):
    """The engine records of one cell that this host holds, each with the hash of its record file."""
    made = []
    for path in sorted((plan["engines"] / cell).glob("*/engine.json")) if (plan["engines"] / cell).is_dir() else []:
        made.append(dict(read_json(path), directory=shown(path.parent), record_sha256=digest(path)))
    return made


def timed(plan, workload, mode, schedule, output, log, engine=None, grant=None, extra=()):
    """One run of the timed runner. Returns (status, last line); the lines and the summary are in output.

    workload vector reads the engine that engine names, a file, through RAN_TRT_ENGINE_PATH.
    workload grant is handed grant: {"parameters", "engines", "grids", "payload"}, four files.
    """
    settings, output = plan["study"]["framework"], Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "schedule.txt").write_text(records.schedule_text(schedule), encoding="ascii")
    words = [f"{settings['mount']}/{settings['runner']}", "--workload", workload, "--mode", mode, "--schedule",
             output / "schedule.txt", "--lines", output / "calls.jsonl", "--summary", output / "timed.json", "--warmup",
             plan["study"]["timed"]["warmup_calls"]]
    mounts, env = [output, plan["engines"]], {}
    if workload == "vector":
        env["RAN_TRT_ENGINE_PATH"] = engine
    else:
        for name in ("parameters", "engines", "grids", "payload"):
            words += [f"--{name}", grant[name]]
        mounts.append(Path(grant["stimulus"]))
    return docker(plan, shlex.join(str(word) for word in words), log, settings["timeouts_s"]["timed"], mounts, env,
                  extra=extra)


# ---------------------------------------------------------------- commands
class Host:
    """Rule G5 of the guard: one run of the study launches on this host at a time."""

    def __init__(self, run_id, held, log):
        self.run_id, self.held, self.log, self.mine = run_id, held, log, False

    def __enter__(self):
        if self.held:
            return self
        status, last = run_logged([sys.executable, ROOT / "scripts/demo_guard.py", "lock", "--hold", self.run_id, "--pid",
                                   os.getpid()], self.log, 600)
        if status != 0:
            raise JobError(f"the host is not free for a run of the study: {last} ({shown(self.log)}). Inside a gate that "
                           "holds the host, pass --host-held")
        self.mine = True
        return self

    def __exit__(self, *unused):
        if self.mine:
            run_logged([sys.executable, ROOT / "scripts/demo_guard.py", "lock", "--release", "--pid", os.getpid()],
                       Path(str(self.log) + ".release"), 600)
        return False


def command_plan(plan, args):
    absent = describe(plan)
    print(f"framework_replay: the plan resolves; {absent} kept input(s) are not on this host; nothing was launched or written")
    return 0


def command_env(plan, args):
    with Host("framework-env", args.host_held, plan["logs"] / "lock.log"):
        made = make_env(plan, timed=not args.untimed)
    failed = [name for name, item in made["parts"].items() if item["status"] != 0]
    print(f"framework_replay: the environment is recorded in {shown(plan['area'] / BUILD_RECORD)}"
          + (f"; not built: {', '.join(failed)}" if failed else "") + ". Prove it with: python scripts/framework_replay.py verify")
    return 0


def command_verify(plan, args):
    with Host("framework-verify", args.host_held, plan["logs"] / "lock.log"):
        tree = check_tree(plan)
        print(f"  tree: {tree['identical'] + tree['large_files']} of {tree['files'] - 1} files of the pin are in the copy "
              f"byte for byte, {tree['large_files']} of them large-file objects; {tree['differing_count']} differ; the "
              f"one CMake line is {'there' if tree['patched'] else 'not there'}")
        about = describe_container(plan, plan["logs"] / "describe.log")
        print(f"  container: {about['gpu'].get('name')} (compute capability {about['gpu'].get('compute_capability')}), "
              f"plugin library {str(about['plugin'].get('sha256'))[:16]}")
        tests = own_tests(plan, timed=not args.untimed)
    write_json(plan["area"] / VERIFY_RECORD, {"schema": "framework-verify/v1", "utc": utc_now(), "tree": tree,
                                              "container": about, "own_tests": tests})
    failed = [name for name, item in tests.items() if item["required"] and not item["ok"]]
    ok = tree["ok"] and not failed
    if ok:
        print("framework_replay: the environment is proven by the tests of the pin "
              f"({shown(plan['area'] / VERIFY_RECORD)})")
    else:
        print("framework_replay: the environment is NOT proven: "
              + ("; ".join(f"{name}: {tests[name]['log']}" for name in failed) or "the copy differs from the pin"))
    return 0 if ok else 1


def command_status(plan, args):
    describe(plan)
    for cell in sorted(path.name for path in plan["engines"].iterdir()) if plan["engines"].is_dir() else []:
        for engine in engines_of(plan, cell):
            print(f"  engine {cell}/{engine['name']}: level {engine['builder_level']}, {engine['gpu'].get('name')}")
    return 0


def command_research(plan, args):
    """One kept capture of the matrix of I-06 through the Framework, with the frozen chain. By hand; accepts nothing."""
    from ocudu_cuda_isac.episodes import framework_pusch as importer

    capture_dir, out = Path(args.capture).resolve(), Path(args.output).resolve()
    if out.exists():
        raise JobError(f"{out} already exists. Evidence is never overwritten.")
    cell_dir, study = capture_dir.parents[1], plan["study"]
    capture = importer.Capture(capture_dir / "plan.json", capture_dir / "consumer-o2", capture_dir / "consumer-o3",
                               capture_dir / "channel-plan.json")
    filters = args.filter or list(study["filters"])
    result = {"schema": "framework-research/v1", "accepts": "nothing", "capture": shown(capture_dir), "filters": filters,
              "labels": study["labels"], "rows": [], "pairs": [], "frozen": None,
              "timing": "untimed: this run supports no latency statement"}
    with Host("framework-research", args.host_held, out.parent / f"{out.name}-lock.log"):
        imports, result["pairs"], o2, executed = replay_capture(plan, capture, f"research-{capture_dir.name}", out, filters,
                                                                 args.limit)
        try:
            result["frozen"] = frozen_rows(plan, cell_dir, capture, capture_dir, {"deepsig_ocudu": {"o2": o2, "o3": executed}},
                                           imports, out, result["rows"])
        except Exception as error:  # noqa: BLE001 - the comparison of the estimates stands without the chain
            import traceback
            (out / "frozen-error.txt").write_text(traceback.format_exc())
            result["frozen"] = {"problem": f"{type(error).__name__}: {error}", "trace": "frozen-error.txt"}
    write_json(out / "research.json", result)
    print(f"framework_replay: {len(result['pairs'])} pair(s) and {len(result['rows'])} row(s) of F9 on "
          f"{shown(capture_dir)}; it accepts nothing ({shown(out / 'research.json')})")
    return 0


def replay_capture(plan, capture, stimulus_id, out, filters, limit=0):
    """One kept capture of DeepSig-OCUDU through the Framework under some channel filters, into a new directory.

    capture is the framework_pusch.Capture of the kept replay. The grids of its opportunities
    are exported as one stimulus, replayed through the engine of each filter and imported as
    observation records. Returns (imports, pairs, o2, executed): the two archives of the import
    of each filter, the comparison of each estimate with that of DeepSig-OCUDU with its fidelity
    against the stored channel, and the two estimates of DeepSig-OCUDU, the executed one as a
    view on the O2 record of its opportunity. limit keeps the first opportunities of the capture.
    """
    from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli
    from ocudu_cuda_isac.episodes import framework_pusch as importer
    from ocudu_cuda_isac.evaluation import receivers

    study, out = plan["study"], Path(out)
    stimulus_dir = out / "stimulus"
    out.mkdir(parents=True)
    stimuli.export(capture.channel, stimulus_dir, stimulus_id, study["cell"], limit or None)
    stimulus = importer.stimulus_of(stimulus_dir)
    channel = importer.Channel(capture.channel)
    o2, o3 = capture.archives["o2"].records, capture.archives["o3"].records
    by_o2 = {record.header["opportunity"]: record for record in o2}
    executed = [importer.views.view_record(by_o2[record.header["opportunity"]],
                                           *importer.views.o3_view(record, by_o2[record.header["opportunity"]]),
                                           importer.views.steps_of(record))
                for record in o3 if record.header["opportunity"] in by_o2]
    imports, pairs = {}, []
    try:
        for name in filters:
            lower(plan, stimulus_dir, name, out / f"lower-{name}.log")
            replay(plan, stimulus_dir, name, out / "replay" / name, out / f"replay-{name}.log")
            importer.import_replay(stimulus, out / "replay" / name, out / "import" / name)
            imports[name] = importer.open_import(out / "import" / name)[1]
            grant_of = {int(importer.reference.opaque_key(item["record_sha256"]), 16): grant
                        for grant, item in stimulus.record["grants"].items()}
            for estimate, mine, theirs in (("o2", imports[name]["o2"].records, o2), ("o3", imports[name]["o3"].records,
                                                                                    executed)):
                found = receivers.parity(mine, theirs, study["tolerance"]["control"] if estimate == "o2" else None)
                pairs.append(dict(found, id=f"{name}-{estimate}", rows=[
                    receivers.cell_id("aerial_framework", estimate, name), receivers.cell_id("deepsig_ocudu", estimate)],
                    fidelity=receivers.fidelity(mine, channel, capture.lattices,
                                                lambda record: grant_of[record.header["grant"]])))
    finally:
        channel.close()
    return imports, pairs, o2, executed


def frozen_rows(plan, cell_dir, capture, capture_dir, deepsig, imports, out, rows):
    """The frozen cuSense-like models of the kept job on the windows of both receivers. Fits nothing."""
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import presence_head
    from ocudu_cuda_isac.episodes import stage_views as views
    from ocudu_cuda_isac.evaluation import domain_matrix as dm
    from ocudu_cuda_isac.evaluation import receivers
    from ocudu_cuda_isac.sensing import cusense

    def as_view(base, record):
        # An import holds the filtered estimate on the pilot support already, under the stage O3. The frozen model reads
        # the stage of its specification, so the estimate is handed to it as that of DeepSig-OCUDU is: under the header
        # of the least-squares record of its opportunity, with its own values and its own producer steps.
        return views.view_record(base, *views.o2_view(record), views.steps_of(record))

    study = plan["study"]
    frozen, fits, table = study["frozen"], read_json(cell_dir / "fits.json"), read_json(cell_dir / "split.json")
    arm = dm.arm_name(frozen["trained_on"], dm.PAIRED_SUPPORT)
    spec = read_json(cell_dir / "specs" / f"{frozen['chain']}-{arm}.json")
    role = read_json(capture_dir / "capture.json")["role"]
    context = dmx.Replay(capture.channel, capture.plan)
    keys, point, used, held_by = presence_head.keys_of(capture.channel), frozen["operating_point"], [], {}
    formed = []   # handed on when every model has its rows: a fault leaves no part of them
    try:
        for fit in [fit for fit in fits["fits"] if fit["chain"] == frozen["chain"] and fit["trained_on"] == frozen["trained_on"]
                    and fit["support"] == dm.PAIRED_SUPPORT]:
            registry = {"artifact_sha256": fit["artifact_sha256"], "cell": study["cell"], "chain": fit["chain"],
                        "trained_on": fit["trained_on"], "seed": fit["seed"]}
            artifact = cusense.open_artifact(cell_dir / fit["directory"] / "artifact", fit["artifact_sha256"])
            refusal = receivers.frozen_refusal(registry, {"artifact_sha256": artifact.sha256, "cell": study["cell"],
                                                          "chain": fit["chain"], "trained_on": fit["trained_on"]})
            if refusal:
                raise JobError(refusal)
            model = cusense.Model(artifact, "cpu")
            used.append(fit["artifact_sha256"])
            arms = [("deepsig_ocudu", estimate, None, records_) for estimate, records_ in deepsig["deepsig_ocudu"].items()]
            for name, archives in imports.items():
                arms += [("aerial_framework", "o2", name, archives["o2"].records)] if name == study["default_filter"] else []
                arms.append(("aerial_framework", "o3", name,
                             receivers.on_matched(archives["o3"].records, archives["o2"].records, as_view)))
            # Every arm is scored on what it holds. The rows are then formed on the windows that every arm holds: a run
            # with --limit replays a part of the capture through the Framework, and the records of DeepSig-OCUDU are
            # those of the whole capture. The operating point is that of the study at the same share of those windows.
            scored, of_arm, streams = {}, {}, {}
            for host, estimate, name, held in arms:
                label = f"{host}-{estimate}" + (f"-{name}" if name and estimate == "o3" else "")
                path = out / "samples" / f"seed-{fit['seed']}" / f"{label}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                logits, labels, windows, account = receivers.frozen_scores(model, held, spec, table, role, context.truth,
                                                                           keys, path)
                if not windows:
                    # An arm without a window is said with the reason of the stream, before it is joined with another.
                    raise JobError(receivers.no_window(label, len(held), account))
                scored[label], of_arm[label], streams[label] = (logits, labels, windows), (host, estimate, name), \
                    account["counts"]
            common, shared = receivers.on_common(scored)
            held_by[f"seed-{fit['seed']}"] = {"windows": {label: len(item[2]) for label, item in scored.items()},
                                              "common": shared, "stream": streams}
            if not shared:
                raise JobError("the arms of the two receivers hold no window in common: no row of F9 is formed")
            for label, (logits, labels, windows) in common.items():
                host, estimate, name = of_arm[label]
                at = receivers.point_at(point, sum(label_ == 0 for label_ in labels))
                formed.append(receivers.row(host, estimate, name if estimate == "o3" else None, False, registry, logits,
                                            labels, at, windows, platform.node()))
    finally:
        context.close()
    rows.extend(formed)
    return {"models": used, "arm": arm, "role": role, "windows": held_by,
            "note": "every row of a model is formed on the windows that all of its arms hold, so that the two receivers "
                    "are read on the same windows. A capture holds a part of the validation group, and a run with "
                    "--limit a part of a capture: where the target-absent windows of a row are not the count of the "
                    "operating point, its threshold is that of the same share of them, rounded down, and the row says "
                    "which point of the study that is a share of"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("status")
    for name in ("env", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--untimed", action="store_true", help="leave the C++ pipeline and the runner out")
        command.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    research = commands.add_parser("research")
    research.add_argument("--capture", required=True, type=Path, help="a capture directory of the kept job of I-06")
    research.add_argument("--output", required=True, type=Path, help="a new directory")
    research.add_argument("--filter", action="append", choices=records.FILTERS)
    research.add_argument("--limit", type=int, default=0, help="the first N opportunities of the capture")
    research.add_argument("--host-held", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = resolve(args.study)
        return {"plan": command_plan, "env": command_env, "verify": command_verify, "status": command_status,
                "research": command_research}[args.command](plan, args)
    except (JobError, records.FrameworkRecordError, ValueError, OSError) as error:
        print(f"framework_replay: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
