"""The short chain of a further host: its profile, its list of gates, what is copied and what is scored again.

Sprint 0.4, selector host_chain, in the lean pass of implementation index I-12 of the workshop
paper (docs/dev/DEVELOPMENT_INFOCOM_WS.md). The whole chain of gates, the bundle, the session and
the roles stay with the twin. This module asks nothing of a machine: scripts/host_chain.py does
that and hands the answers in, so every rule here has a unit vector on a host without a GPU.

  host-profile/v1       configs/hosts/<name>.json: the PHY CPU set, the core of the sensor, the core
                        of the second consumer, the CPUs of the tools, the MPS pipe directory, the
                        CPU target and the CUDA architecture of its builds
  host-overlay/v1       a frozen configuration with the values of a profile in place of its own.
                        An overlay replaces values and adds no key; the frozen file is not edited
  host-chain-list/v1    experiments/infocom_ws/hosts/chain.json: the ordered gates of the chain
  host-carry/v1         what the reference host hands on: every file by its hash
  host-chain-state/v1   which gate passed in which attempt: what a second call resumes from
  host-scores/v1        a copied artifact scored on this host beside the scores of the reference host
  host-chain/v1         the record of a host: the verdict of every gate, what was rebuilt and what
                        was copied, and every difference from the reference host

Three rules of the card are functions here. A chain stops at the first gate that fails, does not
start the next, and a second call resumes at that gate: run_chain. A file that differs from its
reference by one byte is refused before anything is replayed: verify_files. Two scores are
compared within a declared tolerance and every difference is listed with its value, and a
decision that flips between two hosts is listed with its margin and is no failure:
compare_scores. Standard library only. ASCII only.
"""

import copy
import hashlib
import json
import math
from pathlib import Path
import re

PROFILE_SCHEMA = "host-profile/v1"
OVERLAY_SCHEMA = "host-overlay/v1"
LIST_SCHEMA = "host-chain-list/v1"
CARRY_SCHEMA = "host-carry/v1"
STATE_SCHEMA = "host-chain-state/v1"
SCORES_SCHEMA = "host-scores/v1"
TOLERANCES = ("equal_input", "other_input", "other_stage")
RECORD_SCHEMA = "host-chain/v1"
INDEX, SELECTOR, TICKET = "I-12", "host_chain", "S0.4"

ROLES = ("reference", "station")
CPU_SETS = ("phy", "sensor", "observer", "tools")
MACHINES = ("spark", "local")
ACTIONS = ("carried", "facts", "packages", "place", "scores", "engines", "verdict")
NAME = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
PLACEHOLDER = re.compile(r"\{([a-z_]+)(?::([^{}]+))?\}")
# What a word of a command may name. The tool fills each of them and refuses a word that names another.
PLACEHOLDERS = ("python", "root", "jobs", "gate", "chain", "carry", "profile", "overlay", "carried", "passed", "host")
PROFILE_FIELDS = ("schema", "host", "role", "protocol_host", "model", "cpus", "gpu", "receiver", "mps", "recorded",
                  "basis")
GATE_FIELDS = ("id", "ticket", "title", "holds_host", "needs", "steps", "rebuilds", "copies", "note")
STEP_FIELDS = ("label", "log", "command", "grade", "hardware_gate", "overlay", "timeout_s", "env", "optional",
               "accept_status", "action", "with")


class HostChainError(ValueError):
    """A profile, a list, a carry or a comparison is refused. The message says why."""


def sha256_of(value):
    """The hash of a JSON value in its canonical form."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                          .encode("ascii")).hexdigest()


def digest(path):
    checksum = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def load_json(path, what="the file"):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise HostChainError(f"{what} {path} cannot be read: {error}") from None


# ---------------------------------------------------------------- CPU sets
def parse_cpus(text):
    """The CPUs of a set written as "5-9,15-19": a sorted list without a repeat."""
    if not isinstance(text, str) or not text.strip():
        raise HostChainError("a CPU set is text such as 5-9,15-19")
    found = []
    for part in text.split(","):
        match = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", part)
        if not match:
            raise HostChainError(f"the CPU set {text!r} holds {part!r}, which is neither a CPU nor a range")
        first, last = int(match[1]), int(match[2] if match[2] is not None else match[1])
        if last < first:
            raise HostChainError(f"the CPU set {text!r} holds the range {part.strip()}, which runs backwards")
        found.extend(range(first, last + 1))
    if len(set(found)) != len(found):
        raise HostChainError(f"the CPU set {text!r} names a CPU twice")
    return sorted(found)


# ---------------------------------------------------------------- the profile of a host
def check_profile(profile, online=None, node=None):
    """A host-profile/v1 object, checked. online is the CPU count of the host it is used on, node its name.

    The PHY CPU set holds neither the core of the sensor, nor that of the second consumer, nor a
    CPU of the tools: a sensor that waits on a core of the receiver is measured as contention
    that no cell declared. A set that names a CPU the host does not have is refused with the
    count. Returns the profile.
    """
    if not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA:
        raise HostChainError(f"the profile is no {PROFILE_SCHEMA} object")
    missing = [name for name in PROFILE_FIELDS if name not in profile]
    extra = sorted(set(profile) - set(PROFILE_FIELDS) - {"note"})
    if missing or extra:
        raise HostChainError("the profile " + (f"lacks the field {missing[0]}" if missing else
                                               f"holds the field {extra[0]}, which it does not define"))
    if not isinstance(profile["host"], str) or not profile["host"].strip() or profile["role"] not in ROLES:
        raise HostChainError(f"a profile names its host and its role, one of {', '.join(ROLES)}")
    if node is not None and profile["host"] != node:
        raise HostChainError(f"the profile is that of the host {profile['host']}, and this host is {node}")
    cpus = profile["cpus"]
    if not isinstance(cpus, dict) or set(cpus) != set(CPU_SETS) | {"online"} or type(cpus["online"]) is not int \
            or cpus["online"] < 1:
        raise HostChainError("cpus names online, the count of the host, and the sets " + ", ".join(CPU_SETS))
    sets = {name: parse_cpus(cpus[name]) for name in CPU_SETS}
    if len(sets["sensor"]) != 1 or len(sets["observer"]) != 1:
        raise HostChainError("the sensor and the second consumer are each given one core")
    count = cpus["online"]
    if online is not None and online != count:
        raise HostChainError(f"the profile says that the host has {count} CPUs, and it has {online}")
    for name in CPU_SETS:
        beyond = [cpu for cpu in sets[name] if cpu >= count]
        if beyond:
            raise HostChainError(f"the set {name} names CPU {beyond[0]} on a host of {count}: its CPUs are 0 to "
                                 f"{count - 1}")
    for name in ("sensor", "observer", "tools"):
        shared = sorted(set(sets["phy"]) & set(sets[name]))
        if shared:
            what = {"sensor": "the core of its sensor", "observer": "the core of its second consumer",
                    "tools": "a CPU of its tools"}[name]
            raise HostChainError(f"the PHY CPU set {cpus['phy']} holds {what}, CPU {shared[0]}")
    if sets["sensor"] == sets["observer"]:
        raise HostChainError("the sensor and the second consumer are given two cores")
    gpu = profile["gpu"]
    if not isinstance(gpu, dict) or set(gpu) != {"name", "compute_capability", "cuda_architecture"} \
            or type(gpu["cuda_architecture"]) is not int \
            or str(gpu["compute_capability"]).replace(".", "") != str(gpu["cuda_architecture"]):
        raise HostChainError("gpu names the device, its compute capability as 10.3 and the CUDA architecture that "
                             "follows from it, as 103")
    receiver = profile["receiver"]
    if not isinstance(receiver, dict) or set(receiver) != {"machine", "mcpu", "build", "patched_build"} \
            or receiver["machine"] not in MACHINES:
        raise HostChainError("receiver names the machine profile of the build, spark or local, its CPU target and "
                             "its two build directories")
    if (receiver["machine"] == "spark") != (receiver["mcpu"] is None):
        raise HostChainError("the machine profile spark fixes its CPU target, and the profile local names one")
    for name in ("build", "patched_build"):
        check_relative(receiver[name], f"receiver.{name}")
    mps = profile["mps"]
    if not isinstance(mps, dict) or set(mps) != {"pipe_dir", "log_dir"}:
        raise HostChainError("mps names the pipe directory and the log directory of the control daemon")
    for name in ("pipe_dir", "log_dir"):
        check_relative(mps[name], f"mps.{name}")
    if mps["pipe_dir"] == mps["log_dir"]:
        raise HostChainError("the pipe directory and the log directory of MPS are two directories")
    return profile


def check_relative(value, what):
    """A path of a profile or a list is relative to the checkout: no address, no home and no parent."""
    if not isinstance(value, str) or not value or value.startswith(("/", "~")) or ".." in Path(value).parts \
            or not value.isascii():
        raise HostChainError(f"{what} is a path inside the checkout, relative to it: {value!r} is not")
    return value


def profile_value(profile, dotted):
    value = profile
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise HostChainError(f"the profile of {profile.get('host')} holds no {dotted}")
        value = value[part]
    return value


# ---------------------------------------------------------------- the overlay of a frozen configuration
def overlay(config, rules, profile, fill=None):
    """A frozen configuration with the values of a profile: (the new configuration, the changes).

    rules maps a dotted key of the configuration to a value. A value "@cpus.phy" is that field of
    the profile, a text with a placeholder is filled by fill, and anything else is taken as it
    is. A key that the configuration does not hold is refused: an overlay replaces values and
    adds none, so the drivers read the fields they were accepted with. The changes list every
    key whose value differs, with both values. A profile that states the values of the frozen
    file changes nothing.
    """
    if not isinstance(config, dict) or not isinstance(rules, dict) or not rules:
        raise HostChainError("an overlay names the keys of a configuration that take a value of the profile")
    made, changes = copy.deepcopy(config), []
    for dotted in sorted(rules):
        value = rules[dotted]
        if isinstance(value, str) and value.startswith("@"):
            value = profile_value(profile, value[1:])
        elif isinstance(value, str) and fill is not None:
            value = fill(value)
        where, parts = made, dotted.split(".")
        for depth, part in enumerate(parts):
            last = depth == len(parts) - 1
            if isinstance(where, list):
                if not part.isdigit() or int(part) >= len(where):
                    raise HostChainError(f"the configuration holds no {dotted}: {'.'.join(parts[:depth])} is a list of "
                                         f"{len(where)}")
                key = int(part)
            elif isinstance(where, dict) and part in where:
                key = part
            else:
                raise HostChainError(f"the configuration holds no {dotted}: an overlay replaces a value and adds no key")
            if last:
                if where[key] != value:
                    changes.append({"key": dotted, "frozen": where[key], "host": value})
                    where[key] = value
            else:
                where = where[key]
    return made, changes


def overlay_record(name, source, source_sha256, written, changes):
    return {"schema": OVERLAY_SCHEMA, "name": name, "of": source, "of_sha256": source_sha256, "sha256": written,
            "changes": changes, "identity": not changes}


# ---------------------------------------------------------------- the list of gates
def gate_sha256(gate):
    """What a gate is: a gate whose definition changed is another gate, and it has not passed."""
    return sha256_of(gate)


def placeholders_of(word):
    return [(match[1], match[2]) for match in PLACEHOLDER.finditer(word)]


def check_list(listing):
    """A host-chain-list/v1 object, checked: the ordered gates of a short chain. Returns it.

    A gate has a name, a ticket and a title, says whether it holds the host, and holds one or
    more steps. A step has a label and a log, and is either a command, a list of words, or an
    action of the tool. A step that runs a driver names the grade that says it passed: a gate
    without a step closes nothing. A gate may need gates that stand before it, and it reads the
    directory of no other gate. No gate is named twice.
    """
    if not isinstance(listing, dict) or listing.get("schema") != LIST_SCHEMA or listing.get("index") != INDEX:
        raise HostChainError(f"the list is no {LIST_SCHEMA} object of {INDEX}")
    for name in ("selector", "title", "tolerance", "gates"):
        if name not in listing:
            raise HostChainError(f"the list lacks the field {name}")
    gates = listing["gates"]
    if not isinstance(gates, list) or not gates:
        raise HostChainError("the list holds the gates of the chain, in their order")
    check_tolerance(listing["tolerance"], "the list")
    seen = []
    for gate in gates:
        if not isinstance(gate, dict) or not isinstance(gate.get("id"), str) or not NAME.match(gate["id"]):
            raise HostChainError("a gate has an id of lower-case letters, digits and hyphens")
        where = f"the gate {gate['id']}"
        if gate["id"] in seen:
            raise HostChainError(f"{where} is named twice")
        extra = sorted(set(gate) - set(GATE_FIELDS))
        if extra:
            raise HostChainError(f"{where} holds the field {extra[0]}, which a gate does not define")
        for name in ("ticket", "title", "holds_host", "steps"):
            if name not in gate:
                raise HostChainError(f"{where} lacks the field {name}")
        if not isinstance(gate["holds_host"], bool) or not isinstance(gate["title"], str) or not gate["title"].strip() \
                or not gate["title"].isascii() or not isinstance(gate["ticket"], str):
            raise HostChainError(f"{where} has a ticket, a title in ASCII and says whether it holds the host")
        needs = gate.get("needs", [])
        if not isinstance(needs, list) or any(need not in seen for need in needs):
            raise HostChainError(f"{where} needs a gate that does not stand before it: "
                                 f"{[need for need in needs if need not in seen][:1]}")
        for name in ("rebuilds", "copies"):
            if not isinstance(gate.get(name, []), list) or any(not isinstance(item, str) for item in gate.get(name, [])):
                raise HostChainError(f"{where}: {name} is a list of names")
        steps = gate["steps"]
        if not isinstance(steps, list) or not steps:
            raise HostChainError(f"{where} holds no step: a gate without a check closes nothing")
        logs = []
        for step in steps:
            check_step(step, where, needs)
            logs.append(step["log"])
        if len(set(logs)) != len(logs):
            raise HostChainError(f"{where} names one log for two steps")
        if all(step.get("optional") for step in steps):
            raise HostChainError(f"{where} holds optional steps alone: a gate without a check closes nothing")
        seen.append(gate["id"])
    return listing


def check_tolerance(value, where):
    if not isinstance(value, dict) or not {"equal_input", "other_input"} <= set(value) <= set(TOLERANCES) \
            or any(type(item) not in (int, float) or not item > 0 for item in value.values()) \
            or value["equal_input"] > value["other_input"] \
            or value.get("other_stage", value["other_input"]) < value["other_input"]:
        raise HostChainError(f"{where} declares the tolerances of a score, equal_input for windows of equal bytes on "
                             "both hosts and other_input for windows that a receiver of this host formed, the first no "
                             "larger than the second; other_stage, where it is declared, holds for an artifact on such "
                             "windows of a stage it was not fitted on, and is no smaller than other_input")


def tolerance_of(tolerance, entry, own_stage=True):
    """The tolerance of one row and its name: by its input, and by whether the artifact reads the stage it was fitted on."""
    if entry == "other_input" and not own_stage and "other_stage" in tolerance:
        return "other_stage", tolerance["other_stage"]
    return entry, tolerance[entry]


def words_of(value):
    """Every text inside a value of a step, so that its placeholders are checked wherever they stand."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [word for item in value.values() for word in words_of(item)]
    if isinstance(value, list):
        return [word for item in value for word in words_of(item)]
    return []


def check_step(step, where, needs):
    if not isinstance(step, dict) or set(step) - set(STEP_FIELDS):
        raise HostChainError(f"{where} holds a step with a field it does not define: "
                             f"{sorted(set(step) - set(STEP_FIELDS))[:1] if isinstance(step, dict) else step!r}")
    if not isinstance(step.get("label"), str) or not step["label"].strip() or not step["label"].isascii() \
            or not isinstance(step.get("log"), str) or not NAME.match(step["log"]):
        raise HostChainError(f"{where}: a step has a label in ASCII and a short name for its log")
    said = f"{where}, step {step['label']!r}"
    if ("command" in step) == ("action" in step):
        raise HostChainError(f"{said} is a command or an action of the tool, and one of the two")
    if "command" in step:
        command = step["command"]
        if not isinstance(command, list) or not command or any(not isinstance(word, str) or not word for word in command):
            raise HostChainError(f"{said}: the command is a list of words")
        if "with" in step:
            raise HostChainError(f"{said}: a command takes its words, and an action takes what stands under with")
    else:
        if step["action"] not in ACTIONS:
            raise HostChainError(f"{said}: {step['action']!r} is no action of the tool: {', '.join(ACTIONS)}")
        if set(step) & {"grade", "overlay", "env", "timeout_s", "hardware_gate", "accept_status", "optional"} \
                or not isinstance(step.get("with", {}), dict):
            raise HostChainError(f"{said}: an action takes what stands under with, and no field of a command")
        if step["action"] == "verdict":
            item = step.get("with") or {}
            if set(item) != {"sprint", "reads", "reason"} \
                    or not all(isinstance(item[name], str) and item[name].strip() for name in item):
                raise HostChainError(f"{said}: a verdict names the sprint, who reads its line and the reason it is "
                                     "written here")
    for word in words_of({name: step[name] for name in ("command", "grade", "env", "overlay", "with") if name in step}):
        for name, argument in placeholders_of(word):
            if name not in PLACEHOLDERS:
                raise HostChainError(f"{said}: {{{name}}} is no placeholder of a step")
            if name in ("profile", "overlay", "carried", "passed") and not argument:
                raise HostChainError(f"{said}: {{{name}}} names what it reads, as {{{name}:NAME}}")
            if name == "passed" and argument not in needs:
                raise HostChainError(f"{said} reads the gate {argument}, which the gate does not name under needs")
    if step.get("grade") is not None and (not isinstance(step["grade"], str) or not step["grade"]):
        raise HostChainError(f"{said}: grade is the path of a grade.json")
    if step.get("hardware_gate", "closed") not in ("closed", "any"):
        raise HostChainError(f"{said}: hardware_gate is closed or any")
    if not isinstance(step.get("optional", False), bool):
        raise HostChainError(f"{said}: optional is true where the status of the step is recorded and decides nothing")
    statuses = step.get("accept_status", [0])
    if not isinstance(statuses, list) or not statuses or any(type(value) is not int for value in statuses):
        raise HostChainError(f"{said}: accept_status lists the exit statuses with which the command has done its part")
    if "overlay" in step:
        item = step["overlay"]
        if not isinstance(item, dict) or set(item) != {"of", "name", "set"} \
                or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", str(item["name"])) \
                or not isinstance(item["set"], dict) or not item["set"]:
            raise HostChainError(f"{said}: an overlay names the frozen configuration, a short name and the keys it sets")
        check_relative(item["of"], "the configuration of an overlay")


def fill(word, values):
    """A word of a step with its placeholders filled.

    values maps a name, or (name, argument), to text, or is a function of the two that answers
    with the text and raises HostChainError where it has none.
    """
    def one(match):
        name, argument = match[1], match[2]
        if callable(values):
            return str(values(name, argument))
        key = name if argument is None else (name, argument)
        if key not in values:
            raise HostChainError(f"nothing fills {match[0]}")
        return str(values[key])
    return PLACEHOLDER.sub(one, word)


# ---------------------------------------------------------------- a grade of an accepted driver
def grade_passed(grade, hardware_gate="closed"):
    """Did an accepted driver grade its run as passed? Returns (passed, what it said)."""
    try:
        cases, good = grade["cases"], grade["cases_passed"]
        checks, failed = grade["checks"], grade["checks_failed"]
        gate = str(grade.get("hardware_gate")).split(":")[0]
        said = (f"{good} of {cases} cases, {checks - failed} of {checks} checks, judgment {grade['judgment']}, hardware "
                f"gate {gate}")
        passed = grade["judgment"] == "pass" and cases >= 1 and good == cases and failed == 0 \
            and (hardware_gate == "any" or gate == "closed") and grade.get("rehearsal") in (None, False)
    except (KeyError, TypeError) as error:
        return False, f"no grade of a driver: it lacks {error}"
    return passed, said


# ---------------------------------------------------------------- the state of a chain, and its run
def new_state(host, listing_sha256):
    return {"schema": STATE_SCHEMA, "host": host, "list_sha256": listing_sha256, "gates": {}}


def passed_attempt(state, gate):
    """The attempt in which a gate passed as it is defined now, or None."""
    found = (state.get("gates") or {}).get(gate["id"]) or {}
    for attempt in found.get("attempts", []):
        if attempt.get("passed") and attempt.get("gate_sha256") == gate_sha256(gate):
            return attempt
    return None


def first_open(gates, state):
    """The index of the first gate that has not passed, or None where every gate has."""
    for index, gate in enumerate(gates):
        if passed_attempt(state, gate) is None:
            return index
    return None


def run_chain(gates, state, runner, through=None, say=print, after=None):
    """Run a chain from its first gate that has not passed. Returns (state, the gate that failed or None).

    runner(gate, number) runs one attempt of a gate and returns a dict with "passed" and
    "reason". The chain stops at the first gate that fails and names it: the gate behind it is
    not started. A second call starts at that gate, and a gate that passed is not run again. A
    gate whose definition changed since it passed has not passed. through names the last gate
    to run, and after is called with the state behind every attempt, so that a caller keeps it.
    """
    names = [gate["id"] for gate in gates]
    if through is not None and through not in names:
        raise HostChainError(f"the chain holds no gate {through}: {', '.join(names)}")
    start = first_open(gates, state)
    if start is None:
        say("host_chain: every gate of the list has passed on this host")
        return state, None
    if start:
        say(f"host_chain: resuming at the gate {names[start]}: {start} gate(s) before it passed")
    for gate in gates[start:]:
        if passed_attempt(state, gate) is not None:
            say(f"host_chain: {gate['id']}: passed before, and not run again")
        else:
            open_needs = [need for need in gate.get("needs", [])
                          if passed_attempt(state, next(item for item in gates if item["id"] == need)) is None]
            if open_needs:
                raise HostChainError(f"the gate {gate['id']} needs the gate {open_needs[0]}, which has not passed")
            entry = state["gates"].setdefault(gate["id"], {"attempts": []})
            number = len(entry["attempts"]) + 1
            say(f"host_chain: {gate['id']}: attempt {number}: {gate['title']}")
            found = dict(runner(gate, number))
            found.update(number=number, gate_sha256=gate_sha256(gate), passed=bool(found.get("passed")))
            entry["attempts"].append(found)
            if after is not None:
                after(state)
            if not found["passed"]:
                say(f"host_chain: the chain stops at the gate {gate['id']}: {found.get('reason')}")
                return state, gate["id"]
            say(f"host_chain: {gate['id']}: passed: {found.get('reason')}")
        if gate["id"] == through:
            break
    return state, None


def verdicts(gates, state):
    """One line per gate of the list: passed, failed or not started, with the attempt that says so."""
    made = []
    for gate in gates:
        attempts = ((state.get("gates") or {}).get(gate["id"]) or {}).get("attempts", [])
        good = passed_attempt(state, gate)
        last = attempts[-1] if attempts else None
        verdict = "passed" if good else "not started" if last is None else \
            "failed" if last.get("gate_sha256") == gate_sha256(gate) else "changed since its last attempt"
        shown = good or last or {}
        made.append({"id": gate["id"], "ticket": gate["ticket"], "title": gate["title"],
                     "verdict": verdict, "attempts": len(attempts), "attempt": shown.get("number"),
                     "directory": shown.get("directory"), "reason": shown.get("reason"), "commit": shown.get("commit"),
                     "began_utc": shown.get("began_utc"), "seconds": shown.get("seconds"),
                     "rebuilds": list(gate.get("rebuilds", [])), "copies": list(gate.get("copies", []))})
    return made


# ---------------------------------------------------------------- what is copied, by hash
def carry_manifest(host, commit, files, keys, recorded_roots, reference, created):
    """The host-carry/v1 record: every file with its size and its hash, and what the files are."""
    listed = {name: {"bytes": int(size), "sha256": value} for name, (size, value) in sorted(files.items())}
    made = {"schema": CARRY_SCHEMA, "index": INDEX, "host": host, "commit": commit, "created_utc": created,
            "keys": dict(keys), "recorded_roots": sorted(recorded_roots), "reference": reference, "files": listed,
            "bytes": sum(item["bytes"] for item in listed.values())}
    made["sha256"] = sha256_of(made)
    return made


def check_carry(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema") != CARRY_SCHEMA or not isinstance(manifest.get("files"), dict):
        raise HostChainError(f"the record is no {CARRY_SCHEMA} object with its files")
    if manifest.get("sha256") != sha256_of({key: value for key, value in manifest.items() if key != "sha256"}):
        raise HostChainError("the record of the carry does not have the hash that it names: it was altered after it was "
                             "written")
    for name, item in manifest["files"].items():
        check_relative(name, "a file of a carry")
        if not isinstance(item, dict) or type(item.get("bytes")) is not int or not HEX.match(str(item.get("sha256"))):
            raise HostChainError(f"the carry names {name} without its size and its hash")
    return manifest


def verify_files(root, files, hasher=digest):
    """Compare every file of a carry with the hash its record names. Returns the problems, none where all agree.

    A file that differs from the reference by one byte is refused here, by its name, before
    anything is replayed: the gate that calls this is the first of a chain.
    """
    problems = []
    for name in sorted(files):
        path, wanted = Path(root) / name, files[name]
        if not path.is_file():
            problems.append(f"{name} is absent")
        elif path.stat().st_size != wanted["bytes"]:
            problems.append(f"{name} holds {path.stat().st_size} bytes, and the reference host recorded {wanted['bytes']}")
        elif hasher(path) != wanted["sha256"]:
            problems.append(f"{name} does not have the hash that the reference host recorded for it")
    return problems


# ---------------------------------------------------------------- scores of a copied artifact on two hosts
def compare_scores(reference, host, tolerance, threshold=None, limit=20):
    """The scores of one artifact on the windows of one stage, on the reference host and on this one.

    reference and host map a window to its score. The windows are joined by their names, and a
    window that one side does not hold is counted and compared with nothing. Every difference
    beyond the tolerance is listed with both scores, and the largest difference is always
    stated with its window. With a threshold, a window on which the two hosts decide otherwise
    is a flip: it is listed with its margin, the distance of the nearer score from the
    threshold, and it fails nothing, since the estimate of a receiver is not reproducible bit
    for bit between two decodes. The comparison passes where no joined window lies beyond the
    tolerance and at least one was joined.
    """
    if type(tolerance) not in (int, float) or not tolerance > 0:
        raise HostChainError("a comparison of scores declares a positive tolerance")
    common = sorted(set(reference) & set(host))
    largest, beyond, flips = None, [], []
    for window in common:
        first, second = float(reference[window]), float(host[window])
        if not (math.isfinite(first) and math.isfinite(second)):
            beyond.append({"window": window, "reference": first, "host": second, "difference": None})
            continue
        gap = abs(second - first)
        if largest is None or gap > largest["difference"]:
            largest = {"window": window, "reference": first, "host": second, "difference": gap}
        if gap > tolerance:
            beyond.append({"window": window, "reference": first, "host": second, "difference": gap})
        if threshold is not None and (first > threshold) != (second > threshold):
            flips.append({"window": window, "reference": first, "host": second, "threshold": threshold,
                          "margin": min(abs(first - threshold), abs(second - threshold))})
    return {"windows": {"reference": len(reference), "host": len(host), "joined": len(common),
                        "reference_alone": len(set(reference) - set(host)), "host_alone": len(set(host) - set(reference))},
            "tolerance": tolerance, "largest": largest, "beyond": len(beyond), "beyond_listed": beyond[:limit],
            "threshold": threshold, "flips": len(flips), "flips_listed": flips[:limit],
            "flips_margin_largest": max((flip["margin"] for flip in flips), default=None),
            "passed": bool(common) and not beyond and len(common) == len(reference) == len(host)}


def scores_record(host, reference_host, rows, tolerance):
    """The host-scores/v1 record of one gate: its rows and what they add up to."""
    failed = [row["id"] for row in rows if not row["comparison"]["passed"]]
    return {"schema": SCORES_SCHEMA, "index": INDEX, "host": host, "reference_host": reference_host,
            "tolerance": tolerance, "rows": rows,
            "counts": {"rows": len(rows), "passed": len(rows) - len(failed),
                       "windows": sum(row["comparison"]["windows"]["joined"] for row in rows),
                       "beyond": sum(row["comparison"]["beyond"] for row in rows),
                       "flips": sum(row["comparison"]["flips"] for row in rows),
                       "flips_margin_largest": max((row["comparison"]["flips_margin_largest"] for row in rows
                                                    if row["comparison"].get("flips_margin_largest") is not None),
                                                   default=None),
                       "other_stage": sum(row.get("tolerance") == "other_stage" for row in rows),
                       "equal_input": sum(row["input"] == "equal_input" for row in rows),
                       "other_input": sum(row["input"] == "other_input" for row in rows)},
            "failed": failed, "graded": False,
            "note": "a copied artifact is scored on the windows that this host replayed, beside the scores that the "
                    "reference host kept. Nothing is fitted and no threshold is formed here. A flip is listed and fails "
                    "nothing; a difference beyond the declared tolerance fails its row"}


# ---------------------------------------------------------------- the differences of two hosts
def differences(here, reference, names=None):
    """Every fact that two hosts state otherwise: [{"fact", "here", "reference"}]. A difference is no failure."""
    made = []
    for name in (names if names is not None else sorted(set(here) | set(reference))):
        if here.get(name) != reference.get(name):
            made.append({"fact": name, "here": here.get(name), "reference": reference.get(name)})
    return made


def package_differences(here, reference):
    """The packages of two environments from their pip freeze: what differs, and what one side alone holds."""
    def parse(text):
        found = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "==" in line:
                name, _, version = line.partition("==")
            elif " @ " in line:
                name, _, version = line.partition(" @ ")
                version = "from a path or a URL"
            else:
                name, version = line, ""
            found[name.strip().lower().replace("_", "-")] = version.strip()
        return found
    mine, theirs = parse(here), parse(reference)
    return {"here": len(mine), "reference": len(theirs),
            "differ": [{"package": name, "here": mine[name], "reference": theirs[name]}
                       for name in sorted(set(mine) & set(theirs)) if mine[name] != theirs[name]],
            "here_alone": sorted(set(mine) - set(theirs)), "reference_alone": sorted(set(theirs) - set(mine))}


# ---------------------------------------------------------------- the record of a host
def chain_record(host, profile, listing, state, carry, facts, created):
    """The host-chain/v1 record: the verdict of every gate, what was rebuilt and copied, and the differences.

    The chain has passed where every gate of the list has passed as the list defines it now. A
    host produces evidence only after its chain has passed, so the record says so in one field.
    """
    lines = verdicts(listing["gates"], state)
    passed = all(line["verdict"] == "passed" for line in lines)
    made = {"schema": RECORD_SCHEMA, "index": INDEX, "selector": SELECTOR, "ticket": TICKET, "host": host,
            "created_utc": created, "pass": "the short chain of the workshop paper: the gates that the cells of family "
                                            "F11 execute. The whole chain of Sprint 0.4 is the twin's",
            "profile": {"host": profile["host"], "role": profile["role"], "sha256": sha256_of(profile)},
            "list": {"sha256": sha256_of(listing), "gates": len(lines)},
            "gates": lines, "passed": passed,
            "first_open": next((line["id"] for line in lines if line["verdict"] != "passed"), None),
            "rebuilt": sorted({name for line in lines if line["verdict"] == "passed" for name in line["rebuilds"]}),
            "copied": sorted({name for line in lines if line["verdict"] == "passed" for name in line["copies"]}),
            "carry": None if carry is None else {"host": carry["host"], "commit": carry["commit"],
                                                 "sha256": carry["sha256"], "files": len(carry["files"]),
                                                 "bytes": carry["bytes"], "keys": carry["keys"]},
            "graded": False}
    made.update(facts)
    made["evidence"] = ("this host may produce evidence: every gate of its list has passed" if passed else
                        f"this host produces no evidence yet: the gate {made['first_open']} has not passed")
    return made


def check_record(record):
    """A host-chain/v1 record, checked against itself. Returns the count of its gates."""
    if not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA or not isinstance(record.get("gates"), list):
        raise HostChainError(f"the record is no {RECORD_SCHEMA} object with its gates")
    for name in ("host", "profile", "list", "passed", "rebuilt", "copied", "differences", "overlays", "evidence"):
        if name not in record:
            raise HostChainError(f"the record lacks the field {name}")
    good = [line for line in record["gates"] if line.get("verdict") == "passed"]
    if record["passed"] != (len(good) == len(record["gates"]) and bool(good)):
        raise HostChainError("the record says that the chain passed, and a gate of it did not, or the other way round")
    if record["passed"] and record.get("first_open") is not None:
        raise HostChainError("a chain that passed names no open gate")
    return {"gates": len(record["gates"]), "passed": len(good)}
