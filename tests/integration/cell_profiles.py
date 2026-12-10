#!/usr/bin/env python3
"""Implementation index I-02 integration driver (selector cell_profiles). A command of the gate, not part of unit discovery.

It closes the second cell on the staged harness. The cell is a registered axis with the record
cell-profile/v1, and ota_100mhz is 273 blocks at 30 kHz on the DM-RS layout of the demonstration.
Nothing of the accepted chain is written again: every stage below is the accepted driver of its
sprint, run as a process on a configuration that this driver writes for the new cell from the
profile, from the grant records and from what the stage before it stored. Eleven cases, each
graded on its own:

  profiles   both records validate, they differ in bandwidth alone, the numbers of the card follow
             from them, each holds the default entry of every source, and the draft of protocol W
             holds their hashes. The frozen records of the demonstration have the bytes of its baseline
  grants     the grant records of the new cell name it by their carrier, and each is refused on
             the other cell with both names
  refusals   an artifact of demo_20mhz offered to a plan of ota_100mhz, an episode set on the
             grant of the other cell, a record that names another cell, a block count that does
             not fit its FFT size and two sources that claim one element: each is refused
  builds     the accepted receiver build, the adapter against it and the adapter against the
             patched receiver verify against their receipts. Nothing is built here
  realize    Sprint 2.1 at the cell: each grant through the fixture adapter and through Sionna NR,
             both transmit references compared and archived
  trace      Sprint 2.2 at the cell: the grant of every uplink slot, one reference pair and a
             smoke set, traced and compared with the analytic model
  decode     Sprint 2.3 and 2.4 at the cell: the channel application, then every grid decoded on
             the host path and on the resident CUDA path, through unity first
  parity     Sprint 3.1 and 5.2 at the cell: the stages O2 and O3 exported, and the three parity
             classes with the tolerances declared for this cell
  storage    the bytes per opportunity as stored against what the profile gives, and the PUSCH
             service time of the cell. Recorded, not graded
  table2     the Table II row of the pin at 100 MHz, one layer: correctness graded as Sprint 1.2
             graded it, the service times recorded beside the paper and not graded
  record     cell_profiles.json: both profiles, the grant records, the decode and parity results
             at the new cell and the storage a set needs. Where a stage did not run the profile
             it says which path executed and why, and what is blocked on that reason

    python tests/integration/cell_profiles.py --config configs/integration/cell_profiles.json \\
        --output-dir results/runs/i02-spark-001/cell_profiles
    python tests/integration/cell_profiles.py --config configs/integration/cell_profiles.json --plan

The output directory must be new. --plan resolves the configuration, both profiles, the grant
records, the episode configurations and the configuration of every stage by its hash, launches
nothing and writes nothing: the unit gate of the step runs it. --through STAGE stops after one
stage for a first look by hand: such a run is partial, its hardware gate stays open and it closes
nothing. The exit status is 0 only when every check of every case passed.
"""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import cell  # noqa: E402
from ocudu_cuda_isac.episodes import episode_set as sets  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.episodes.cell import CellError  # noqa: E402
from ocudu_cuda_isac.episodes.episode import EpisodeError  # noqa: E402
from ocudu_cuda_isac.episodes.grant import GrantError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.sensing import native_estimate as estimate  # noqa: E402

CONFIG_SCHEMA = "integration-config/cell_profiles/v1"
GRADE_SCHEMA = "integration-grade/v1"
RECORD_SCHEMA = "cell-profiles/v1"
SELECTOR, INDEX = "cell_profiles", "I-02"
CASES = ("profiles", "grants", "refusals", "builds", "realize", "trace", "decode", "parity", "storage", "table2",
         "record")
# The accepted drivers, in the order they are run, each with the case of this driver it belongs to.
STAGES = (("grant_fixture", "realize", "S2.1"), ("episode_pair", "trace", "S2.2"), ("grid_apply", "decode", "S2.3"),
          ("replay_pusch", "decode", "S2.4"), ("pilot_ls", "parity", "S3.1"), ("native_estimate", "parity", "S5.2"))
THROUGH = ("realize", "trace", "decode", "parity", "table2")
CONFIG_FIELDS = {"schema", "selector", "index", "cell", "beside", "records", "registry", "baseline", "builds",
                 "expect", "frozen", "grants", "episodes", "stages", "tolerance", "study", "element", "table2",
                 "blocks"}
ROLES = ("base", "table2", "offset")
CLASSES = ("flat", "varying", "noisy")


class DriverError(ValueError):
    """The configuration of the driver cannot be used. The message says why."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self._line(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self._line(f"NOTE  {INDEX} {case} {detail}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]

    def _line(self, line):
        self.lines.append(line)
        print(line, flush=True)


# ---------------------------------------------------------------- configuration
def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DriverError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX:
        raise DriverError(f"{path} is no {CONFIG_SCHEMA} object of the selector {SELECTOR}")
    if config["cell"] not in cell.CELLS or config["beside"] not in cell.CELLS or config["cell"] == config["beside"]:
        raise DriverError("the configuration names the cell it closes and the cell it stands beside: two entries of "
                          "the axis cell")
    for name in ("records", "registry", "baseline"):
        if not (ROOT / config[name]).exists():
            raise DriverError(f"the configuration names {config[name]}, which this tree does not hold")
    listed = config["grants"]
    if not isinstance(listed, list) or [item.get("role") for item in listed] != list(ROLES):
        raise DriverError("grants lists the base grant of the cell, the grant of the Table II row and the grant on an "
                          "offset allocation, in that order")
    for item in listed:
        if set(item) != {"role", "path", "pinned_dmrs_reference", "expect"} \
                or set(item["expect"]) != {"tbs_bits", "tb_sha256", "pilot", "data"} \
                or item["pinned_dmrs_reference"] not in (None, "differs", "identical"):
            raise DriverError("a grant names its role, its path, pinned_dmrs_reference and expect with tbs_bits, "
                              "tb_sha256, pilot and data")
        if not (ROOT / item["path"]).is_file():
            raise DriverError(f"the grant record {item['path']} is not in this tree")
    episodes = config["episodes"]
    if not isinstance(episodes, dict) or set(episodes) != {"pair", "set"}:
        raise DriverError("episodes names the reference pair and the smoke set of the cell")
    for name, fields in (("pair", {"config", "rehearsal_sha256"}), ("set", {"config"})):
        if set(episodes[name]) != fields or not (ROOT / episodes[name]["config"]).is_file():
            raise DriverError(f"episodes.{name} requires exactly {', '.join(sorted(fields))}, with a configuration of "
                              "this tree")
    stages = config["stages"]
    if not isinstance(stages, dict) or set(stages) != {name for name, _, _ in STAGES}:
        raise DriverError("stages names the accepted drivers: " + ", ".join(name for name, _, _ in STAGES))
    for name, stage in stages.items():
        if set(stage) != {"driver", "base", "timeout_s"} or type(stage["timeout_s"]) is not int or stage["timeout_s"] < 60:
            raise DriverError(f"stages.{name} requires exactly driver, base and timeout_s")
        for key in ("driver", "base"):
            if not (ROOT / stage[key]).is_file():
                raise DriverError(f"stages.{name} names {stage[key]}, which this tree does not hold")
    tolerance = config["tolerance"]
    if not isinstance(tolerance, dict) or set(tolerance) != {*CLASSES, "race_free_ulps"}:
        raise DriverError("tolerance declares flat, varying, noisy and race_free_ulps for the cell")
    if not isinstance(config["study"], dict) or not {"what", "blocks", "declared"} <= set(config["study"]):
        raise DriverError("study says what the declared tolerances rest on: what, blocks and declared")
    if not isinstance(config["element"], list) or len(config["element"]) != 4:
        raise DriverError("element is the index [dmrs_symbol, prb, rx_port, subcarrier_in_prb] of the element the "
                          "flat class recovers")
    table = config["table2"]
    needed = {"prb", "mcs", "mcs_table", "layers", "ports", "dmrs_symbols", "sinr_db", "iterations", "warmup",
              "timeout", "paper"}
    if not isinstance(table, dict) or set(table) != needed \
            or set(table["paper"]) != {"comparison", "revision", "tbs_kbit", "cpu_mean_us", "gpu_mean_us", "speedup",
                                       "cpu_crc_pass", "gpu_crc_pass", "measured"}:
        raise DriverError("table2 requires the workload of the row and the row of the paper")
    if not isinstance(config["blocks"], list) or not config["blocks"]:
        raise DriverError("blocks lists what of the paper waits for this cell")
    return config


def resolve(config):
    """Everything the driver reads of the tree, validated: profiles, grants, episode configurations and stage files.

    Raises CellError, GrantError, EpisodeError or DriverError. Launches nothing.
    """
    profiles = cell.registry(ROOT)
    name, beside = config["cell"], config["beside"]
    made = {"profiles": profiles, "profile": profiles[name], "derived": {key: cell.derived(profile)
                                                                         for key, profile in profiles.items()},
            "files": {key: {"path": str(cell.path_of(key, ROOT).relative_to(ROOT)),
                            "sha256": cell.file_sha256(cell.path_of(key, ROOT)),
                            "profile_sha256": cell.profile_sha256(profile)} for key, profile in profiles.items()},
            "grants": {}, "order": []}
    for item in config["grants"]:
        grant = grants.load(ROOT / item["path"])
        found, departs = cell.default_grant(profiles[name], grant.record())
        made["grants"][item["role"]] = {"grant": grant, "path": item["path"], "sha256": digest(ROOT / item["path"]),
                                        "cell": found, "departs": departs, "expect": item["expect"],
                                        "pinned_dmrs_reference": item["pinned_dmrs_reference"]}
        made["order"].append(grant.grant_id)
    base = made["grants"]["base"]
    if base["departs"]:
        raise DriverError(f"the base grant {base['grant'].grant_id} departs from the PUSCH layout of the profile "
                          f"{name} in: {', '.join(base['departs'])}")
    pair_config, pair_base, schedule = sets.load_pair_config(ROOT / config["episodes"]["pair"]["config"])
    set_config = sets.load_set_config(ROOT / config["episodes"]["set"]["config"])
    set_record, set_base = set_config[0], set_config[1]
    for label, grant in (("the reference pair", pair_base), ("the smoke set", set_base)):
        if grant.record() != base["grant"].record():
            raise DriverError(f"{label} of the cell is not traced on its base grant {base['grant'].grant_id}")
    if (schedule.pattern, list(schedule.ul_slots)) != (profiles[name]["tdd"]["pattern"], profiles[name]["tdd"]["ul_slots"]):
        raise DriverError("the reference pair is not scheduled on the TDD pattern of the profile")
    made["pair"] = {"config": pair_config, "schedule": schedule, "path": config["episodes"]["pair"]["config"],
                    "sha256": digest(ROOT / config["episodes"]["pair"]["config"])}
    made["set"] = {"config": set_record, "path": config["episodes"]["set"]["config"],
                   "sha256": digest(ROOT / config["episodes"]["set"]["config"])}
    made["stages"] = {key: {"driver": stage["driver"], "driver_sha256": digest(ROOT / stage["driver"]),
                            "base": stage["base"], "base_sha256": digest(ROOT / stage["base"]),
                            "config": read_json(ROOT / stage["base"])} for key, stage in config["stages"].items()}
    made["beside"] = beside
    return made


# ---------------------------------------------------------------- stage configurations
def o2_shape(grant):
    """The comb payload of the stage O2 for a grant: [rx_plane, reference_symbol, pilot]."""
    return [len(grant.rx_ports), len(grant.dmrs["symbols"]), estimate.PILOTS_PER_PRB * grant.prb_count]


def o3_shape(grant):
    """The estimate of the receiver for a grant: [dmrs_symbol, prb, rx_port, subcarrier_in_prb]."""
    return [len(grant.dmrs["symbols"]), grant.prb_count, len(grant.rx_ports), estimate.SUBCARRIERS_PER_PRB]


def stage_config(name, config, facts, measured=None):
    """The configuration of one accepted driver at the cell.

    It is the accepted configuration of that driver with every value that names the cell replaced:
    the grants, the episode configurations, and the expectations, which follow from the profile
    and from the grant records. Two things cannot be known before the stages before it ran: the
    grid gain of the stored pair, and the LDPC iteration count of each host loopback, which says
    which shipped grants the unity case of Sprint 2.4 can hold to its one value. measured holds
    both, from the stage that stored them.
    """
    made = copy.deepcopy(facts["stages"][name]["config"])
    by_role = facts["grants"]
    base, table, offset = (by_role[role]["grant"] for role in ROLES)
    derived = facts["derived"][config["cell"]]
    schedule = facts["pair"]["schedule"]
    opportunities = len(schedule.opportunities)
    pair = {"entry": "episode_pair/reference_pair/store", "grant_stores": ["episode_pair/grant_fixture"]}
    if name == "grant_fixture":
        made["cases"] = [dict({"grant": by_role[role]["path"], "expect": by_role[role]["expect"]},
                              **({"pinned_dmrs_reference": by_role[role]["pinned_dmrs_reference"]}
                                 if by_role[role]["pinned_dmrs_reference"] else {})) for role in ("offset", "base", "table2")]
    elif name == "episode_pair":
        span = [base.subcarrier_offset_hz(0) / 1e6, base.subcarrier_offset_hz(base.grid_subcarriers - 1) / 1e6]
        expect = {key: made["pair"]["expect"][key] for key in ("dmrs_spacing_us", "next_slot_gap_us",
                                                               "scattered_to_direct_db")}
        expect.update(opportunities=opportunities, grants=len(schedule.grants), span_mhz=span,
                      occupied_bandwidth_mhz=derived["occupied_hz"] / 1e6,
                      rehearsal_sha256=config["episodes"]["pair"]["rehearsal_sha256"])
        made["pair"] = {"config": facts["pair"]["path"], "expect": expect}
        made["set"] = {"config": facts["set"]["path"], "expect": made["set"]["expect"]}
    elif name in ("grid_apply", "replay_pusch"):
        if measured is None or "grid_gain" not in measured:
            raise DriverError(f"the stage {name} needs the grid gain of the stored pair, which the trace of this run "
                              "records")
        expect = {"opportunities": opportunities, "grants": len(schedule.grants), "grid_gain": measured["grid_gain"]}
        if name == "grid_apply":
            snr = facts["pair"]["config"]["noise"]["snr_db"]
            expect.update(g_sigma=10.0 ** (-snr / 20.0), snr_db=snr)
            made["pair"] = dict(pair, expect=expect)
            made["allocation"] = {"changed_grant": offset.grant_id}
        else:
            expect.update(tb_bytes=len(base.tb), tb_sha256=hashlib.sha256(base.tb).hexdigest())
            made["pair"] = dict(pair, expect=expect)
            kept, _ = unity_grants(made["unity"]["expect"]["ldpc_iterations"], (table, offset), measured.get("loopback"))
            made["unity"] = {"grants": kept,
                             "expect": dict(made["unity"]["expect"],
                                            bytes={grant.grant_id: len(grant.tb) for grant in (base, table, offset)})}
    elif name == "pilot_ls":
        made["unity"] = {"expect": {"estimate": made["unity"]["expect"]["estimate"],
                                    "shape": {grant.grant_id: o2_shape(grant) for grant in (base, table, offset)},
                                    "first_subcarrier": {grant.grant_id: grant.subcarrier_start
                                                         for grant in (base, table, offset)}}}
        made["pair"] = {"expect": {"opportunities": 2 * opportunities, "shape": o2_shape(base),
                                   "payload_bytes": derived["o2"]["bytes"]}}
    elif name == "native_estimate":
        shape, index = o3_shape(base), list(config["element"])
        made["tolerance"] = copy.deepcopy(config["tolerance"])
        made["study"] = copy.deepcopy(config["study"])
        made["expect"] = {
            "o2_unity": made["expect"]["o2_unity"], "o3_unity": made["expect"]["o3_unity"],
            "payload_bytes": derived["o3"]["bytes_fp16"], "pair_opportunities": 2 * opportunities,
            "shape": {grant.grant_id: o3_shape(grant) for grant in (base, table, offset)},
            "first_subcarrier": {grant.grant_id: grant.subcarrier_start for grant in (base, table, offset)},
            "element": {"grant": base.grant_id, "index": index, "position": estimate.element(shape, *index),
                        "subcarrier": estimate.SUBCARRIERS_PER_PRB * index[1] + index[3]}}
    else:
        raise DriverError(f"unknown stage {name!r}")
    return made


def unity_grants(expected, shipped, loopback):
    """The shipped grants that Sprint 2.4 decodes through unity beside the slot grants: (kept, left out).

    Its driver holds one LDPC iteration count for the host path of every unity decode: the value
    that the loopback of Sprint 2.1 recorded, which is 1 for every grant of the demonstration. A
    grant whose own loopback recorded another count cannot be held to that value, and the accepted
    driver takes no second one. Such a grant is left out of the unity case, with the count its
    loopback recorded: its decode on the host path is that loopback, and the row of Table II
    decodes its workload on both paths. loopback maps a grant to the count of its loopback in this
    run, or is None where no run recorded one, as in a plan.
    """
    kept, left = [], {}
    for grant in shipped:
        found = None if loopback is None else loopback.get(grant.grant_id)
        if loopback is None or found == expected:
            kept.append(grant.grant_id)
        else:
            left[grant.grant_id] = found
    return kept, left


def loopbacks(directory, grant_ids):
    """The LDPC iteration count that the host loopback of Sprint 2.1 recorded for each grant of this run."""
    found = {}
    for grant_id in grant_ids:
        try:
            found[grant_id] = read_json(Path(directory) / grant_id / "native" / "native.json")["loopback"][
                "ldpc_iterations_mean"]
        except (OSError, ValueError, KeyError, TypeError):
            found[grant_id] = None
    return found


# One record of a ring: its header, the host block of the staged harness, its validity bits and its payload.
RECORD_HEADER_BYTES, STAGED_HOST_BYTES, CONSUMER_RECORD_BYTES = 256, 40, 32768
RING_STAGES = ("native_estimate",)
LAUNCHER = "tests/integration/cell_stage.py"


def ring_record_bytes(derived):
    """The largest record that a ring of a cell carries, of the stage O2 or O3: (bytes, what the consumer is given).

    The consumer obs_tail holds a record in 32,768 bytes unless it is told otherwise, which a
    record of the demonstration cell fits. Where a record of the cell is larger, the consumer is
    given the next power of two that holds it.
    """
    largest = max(RECORD_HEADER_BYTES + STAGED_HOST_BYTES + -(-derived["o3"]["values"] // 8) + derived["o3"]["bytes_fp16"],
                  RECORD_HEADER_BYTES + STAGED_HOST_BYTES + -(-derived["o2"]["values"] // 8) + derived["o2"]["bytes"])
    given = CONSUMER_RECORD_BYTES
    while given < largest:
        given *= 2
    return largest, given


def stage_command(name, config, stages, config_path, record_bytes=None):
    """The command of one stage inside the directory of the stages. Every earlier stage lies beside it.

    record_bytes, where a stage reads a ring and a record of the cell is larger than the default
    of the consumer, runs the accepted driver through the launcher that names that size.
    """
    driver = [str(ROOT / config["stages"][name]["driver"])]
    if name in RING_STAGES and record_bytes is not None and record_bytes > CONSUMER_RECORD_BYTES:
        driver = [str(ROOT / LAUNCHER), "--driver", driver[0], "--record-bytes", str(record_bytes), "--"]
    command = [sys.executable, *driver, "--config", str(config_path), "--output-dir", str(stages / name)]
    if name == "episode_pair":
        command += ["--grant-store", str(stages / "grant_fixture")]
    elif name == "grid_apply":
        command += ["--s22-run", str(stages), "--grant-store", str(stages / "grant_fixture")]
    elif name == "replay_pusch":
        command += ["--s22-run", str(stages), "--s23-run", str(stages), "--grant-store", str(stages / "grant_fixture")]
    elif name == "pilot_ls":
        command += ["--s24-run", str(stages)]
    elif name == "native_estimate":
        command += ["--s31-run", str(stages), "--adapter-build", str(ROOT / config["builds"]["adapter"]),
                    "--o3-adapter-build", str(ROOT / config["builds"]["o3_adapter"])]
    if name in ("grant_fixture", "episode_pair", "grid_apply", "replay_pusch", "pilot_ls"):
        command += ["--adapter-build", str(ROOT / config["builds"]["adapter"])]
    return command


def stage_grade(directory):
    """What an accepted driver said of its run: its counts, its judgment and its failed checks."""
    try:
        grade = read_json(directory / "grade.json")
        made = {"judgment": grade["judgment"], "cases": grade["cases"], "cases_passed": grade["cases_passed"],
                "checks": grade["checks"], "checks_failed": grade["checks_failed"],
                "hardware_gate": grade.get("hardware_gate"), "reason": grade.get("reason"),
                "failed": [f"{item['case']} {item['check']}: {item['detail']}" for item in grade.get("results", [])
                           if not item["passed"]]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"judgment": None, "problem": f"no readable grade: {type(error).__name__}: {error}", "failed": []}
    made["passed"] = made["judgment"] == "pass" and made["cases"] >= 1 and made["cases_passed"] == made["cases"] \
        and made["checks_failed"] == 0 and made["hardware_gate"] in (None, "closed")
    return made


def last_line(path):
    try:
        lines = [line for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    except OSError:
        return "no log"
    return lines[-1][:300] if lines else "an empty log"


def run_stage(setup, grader, name, case, sprint, measured=None):
    """Write the configuration of one stage, run its accepted driver and grade what it said. Returns the stage record."""
    config, facts, stages = setup["config"], setup["facts"], setup["stages"]
    record = {"stage": name, "sprint": sprint, "driver": config["stages"][name]["driver"],
              "driver_sha256": facts["stages"][name]["driver_sha256"], "directory": f"stages/{name}", "passed": False}
    setup["records"][name] = record
    made = stage_config(name, config, facts, measured)
    config_path = stages / f"{name}.json"
    write_json(config_path, made)
    largest, given = ring_record_bytes(facts["derived"][config["cell"]])
    command = stage_command(name, config, stages, config_path, given)
    record.update(config=f"stages/{name}.json", config_sha256=digest(config_path), command=shlex.join(command))
    if LAUNCHER in record["command"]:
        record["ring_record_bytes"] = {"largest": largest, "consumer_default": CONSUMER_RECORD_BYTES, "given": given}
        grader.note(case, f"a record of a ring of {config['cell']} holds up to {largest} bytes, and the consumer of "
                          f"the ring holds {CONSUMER_RECORD_BYTES} by default, which a record of the demonstration "
                          f"cell fits: {sprint} is run through {LAUNCHER}, which gives every native consumer "
                          f"--record-bytes {given}. The driver, the consumer and the ring are not edited")
    log = stages / f"{name}.log"
    began = time.monotonic()
    grader.note(case, f"{sprint} at {config['cell']}: running {config['stages'][name]['driver']} (stages/{name}.log)")
    with log.open("w") as stream:
        stream.write(record["command"] + "\n")
        stream.flush()
        try:
            status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, check=False,
                                    env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                                    timeout=config["stages"][name]["timeout_s"]).returncode
        except subprocess.TimeoutExpired:
            status = None
            stream.write(f"stopped after {config['stages'][name]['timeout_s']} s\n")
        except OSError as error:
            status = -1
            stream.write(f"{type(error).__name__}: {error}\n")
    record["seconds"] = round(time.monotonic() - began, 1)
    record["exit_status"] = status
    grade = stage_grade(stages / name)
    record.update(grade=grade, passed=bool(status == 0 and grade.get("passed")))
    if record["passed"]:
        gate = "" if grade["hardware_gate"] is None else f", hardware gate {grade['hardware_gate']}"
        grader.check(case, f"{sprint} {name}", True,
                     f"the accepted driver of Sprint {sprint[1:]} on the grants and episodes of {config['cell']}: "
                     f"{grade['cases_passed']} of {grade['cases']} cases, {grade['checks'] - grade['checks_failed']} of "
                     f"{grade['checks']} checks{gate}, in {record['seconds']:.0f} s (stages/{name}/grade.txt)")
    else:
        if status is None:
            said = f"it was stopped after {config['stages'][name]['timeout_s']} s"
        elif grade["judgment"] is None:
            said = f"exit status {status}, {grade['problem']}; its log ends: {last_line(log)}"
        else:
            said = (f"{grade['cases_passed']} of {grade['cases']} cases, {grade['checks_failed']} failed check(s), "
                    f"judgment {grade['judgment']}, hardware gate {grade['hardware_gate']}")
        record["reason"] = grade["failed"][0] if grade["failed"] else said
        grader.check(case, f"{sprint} {name}", False,
                     f"the accepted driver of Sprint {sprint[1:]} did not close at {config['cell']}: {said} "
                     f"(stages/{name}.log, stages/{name}/grade.txt)")
        for line in grade["failed"][:6]:
            grader.note(case, f"{sprint} failed: {line[:700]}")
        if len(grade["failed"]) > 6:
            grader.note(case, f"{sprint} failed: {len(grade['failed']) - 6} more, in stages/{name}/grade.txt")
    return record


def not_run(grader, case, sprint, name, reason):
    grader.check(case, f"{sprint} {name}", False, f"not run: {reason}")


# ---------------------------------------------------------------- profiles
def close(first, second, relative=5e-4):
    return abs(first - second) <= relative * abs(second)


def number_problems(derived, srs, expect):
    """Where the numbers that follow from a profile differ from the numbers the card states."""
    found = {"subcarriers": derived["subcarriers"], "occupied_mhz": derived["occupied_hz"] / 1e6,
             "delay_bin_ns": round(derived["delay_bin_ns"], 1), "pilots_per_dmrs_symbol": derived["pilots_per_dmrs_symbol"],
             "unambiguous_delay_us": round(derived["unambiguous_delay_us"], 2),
             "estimate_values": derived["o3"]["values"], "estimate_bytes_fp16": derived["o3"]["bytes_fp16"],
             "grid_bytes_stored": derived["grid"]["bytes_stored"], "window_estimates": derived["window"]["estimates"],
             "fft_size": derived["fft_size"], "srs_blocks": srs["sounding_blocks"], "srs_pilots": srs["pilots"],
             "srs_zadoff_chu_length": srs["zadoff_chu_length"], "srs_occupied_mhz": srs["occupied_hz"] / 1e6,
             "srs_delay_bin_ns": round(srs["delay_bin_ns"], 1)}
    problems = [f"{key} is {found.get(key)!r}, the card states {wanted!r}" for key, wanted in expect.items()
                if key not in found or (found[key] != wanted and not (isinstance(wanted, float)
                                                                      and close(found[key], wanted, 1e-9)))]
    return found, problems


def run_profiles(setup, grader):
    name, config, facts = "profiles", setup["config"], setup["facts"]
    chosen, beside = config["cell"], config["beside"]
    profiles, files = facts["profiles"], facts["files"]
    grader.check(name, "records", set(profiles) == set(cell.CELLS),
                 "; ".join(f"{key}: a valid {cell.SCHEMA} record, {files[key]['path']} {files[key]['sha256'][:16]}, "
                           f"status {profiles[key]['status']}" for key in cell.CELLS))
    differs = cell.one_factor(profiles[beside], profiles[chosen])
    wanted = ["carrier.channel_bandwidth_mhz", "carrier.fft_size", "carrier.grid_size_rb"]
    grader.check(name, "one factor", differs == wanted,
                 f"{chosen} and {beside} differ in {', '.join(differs)} and in nothing else of the carrier, the TDD "
                 "pattern, the array and the PUSCH layout: bandwidth is the one factor between the two cells")
    problems, shown = [], []
    for key in (chosen, beside):
        found, wrong = number_problems(facts["derived"][key], cell.srs_facts(profiles[key]), config["expect"][key])
        problems += [f"{key}: {item}" for item in wrong]
        shown.append(f"{key} has {found['subcarriers']} subcarriers on {found['occupied_mhz']:.2f} MHz, a delay bin of "
                     f"{found['delay_bin_ns']} ns, {found['pilots_per_dmrs_symbol']} pilots per DM-RS symbol and port, "
                     f"an estimate of {found['estimate_values']} values and {found['estimate_bytes_fp16']} bytes in "
                     f"FP16, a stored grid of {found['grid_bytes_stored']} bytes and {found['window_estimates']} "
                     "estimates in a window of three slots")
    grader.check(name, "numbers", not problems, "; ".join(problems[:4]) if problems else
                 "; ".join(shown) + f"; the unambiguous delay is {facts['derived'][chosen]['unambiguous_delay_us']:.2f} "
                 "us in both")
    counts = {key: {source: facts["derived"][key]["sources"][source]["pilots_per_occasion"] for source in cell.SOURCES}
              for key in (chosen, beside)}
    srs = {key: cell.srs_facts(profiles[key]) for key in (chosen, beside)}
    grader.check(name, "sources", all(len(profiles[key]["sources"]) == len(cell.SOURCES) for key in profiles)
                 and all(item["baseline_refusal"] is None for item in srs.values()),
                 f"each profile holds the default entry of {len(cell.SOURCES)} sources, no two of which claim one "
                 f"element of a slot; pilots per occasion at {chosen}: "
                 + ", ".join(f"{source} {counts[chosen][source]}" for source in cell.SOURCES)
                 + f"; the default SRS entry sounds {srs[chosen]['sounding_blocks']} blocks with {srs[chosen]['pilots']} "
                   f"pilots and a sequence of {srs[chosen]['zadoff_chu_length']} at {chosen}, "
                   f"{srs[beside]['sounding_blocks']} blocks with {srs[beside]['pilots']} and {srs[beside]['zadoff_chu_length']} "
                   f"at {beside}, and is one that the baseline reads")
    try:
        records = ws.Records(ROOT / config["records"])
        slots = {key: records.protocol["cell_profiles"][key]["sha256"] for key in cell.CELLS}
        ws.check_protocol(records.protocol, records.directory)
        held = all(slots[key] == files[key]["sha256"] for key in cell.CELLS)
        axis = tuple(ws.AXES["cell"]) == tuple(cell.CELLS) and set(ws.AXES["source"]) == set(cell.SOURCES)
        grader.check(name, "protocol", held and axis,
                     f"the draft of protocol W holds the hash of both profiles ({', '.join(str(slots[key])[:16] for key in cell.CELLS)}) "
                     "and still validates; the axes cell and source of its validator name the cells and the sources of "
                     "the profiles" if held and axis else
                     f"the slots of the protocol hold {slots}, the profiles have {files}; or the axes of the validator "
                     "name other cells or sources than the module of the cell")
    except (ws.WorkshopError, KeyError, TypeError, OSError) as error:
        grader.check(name, "protocol", False, f"the draft of protocol W cannot be read against the profiles: {error}")
    baseline = read_json(ROOT / config["baseline"])["frozen"]
    changed = [path for path in config["frozen"] if baseline.get(path) != digest(ROOT / path)]
    grader.check(name, "frozen records", not changed and bool(config["frozen"]),
                 f"the records that define {beside} have the bytes of the baseline of the demonstration and were not "
                 f"touched: {', '.join(config['frozen'])}" if not changed else
                 f"a frozen record of the demonstration has other bytes than its baseline holds: {', '.join(changed)}")
    return {"differs_in": differs, "sources": counts}


# ---------------------------------------------------------------- grants and refusals
def refusal(action, *errors):
    """The words of the refusal of an action, or None where it was not refused."""
    try:
        action()
    except (errors or (CellError,)) as error:
        return str(error)
    return None


def run_grants(setup, grader):
    name, config, facts = "grants", setup["config"], setup["facts"]
    chosen, beside, profiles = config["cell"], config["beside"], facts["profiles"]
    shown, wrong = [], []
    for role in ROLES:
        item = facts["grants"][role]
        grant = item["grant"]
        if item["cell"] != chosen:
            wrong.append(f"{grant.grant_id} names the cell {item['cell']}")
        shown.append(f"{grant.grant_id} ({item['path']} {item['sha256'][:16]}): {grant.tbs_bits} bits on "
                     f"{len(grant.rx_ports)} receive port(s), CRB {grant.crb_start} to {grant.crb_start + grant.prb_count - 1}"
                     + (f", departing from the default layout in {', '.join(item['departs'])}" if item["departs"]
                        else ", the default grant of the cell"))
    grader.check(name, "records", not wrong, "; ".join(wrong) if wrong else
                 f"each grant record names {chosen} by its carrier: " + "; ".join(shown))
    base = facts["grants"]["base"]["grant"]
    expect = config["expect"][chosen]
    grader.check(name, "base grant", base.grid_subcarriers == expect["subcarriers"]
                 and len(base.pilot_index) == 2 * expect["pilots_per_dmrs_symbol"]
                 and estimate.elements(o3_shape(base)) == expect["estimate_values"],
                 f"{base.grant_id} fills the grid of the profile: {base.grid_subcarriers} subcarriers, "
                 f"{len(base.pilot_index)} pilots on symbols {base.dmrs['symbols']}, an estimate of the shape "
                 f"{o3_shape(base)}, MCS {base.mcs_index} of {base.mcs_table}, {len(base.tb)} bytes")
    said = {role: refusal(lambda item=facts["grants"][role]: cell.require(beside, item["grant"].record(),
                                                                         f"the grant record {item['grant'].grant_id}",
                                                                         profiles)) for role in ROLES}
    frozen = grants.load(ROOT / config["frozen"][0]).record()
    back = refusal(lambda: cell.require(chosen, frozen, f"the grant record {frozen['grant_id']}", profiles))
    ok = all(text and chosen in text and beside in text for text in list(said.values()) + [back])
    grader.check(name, "refused on another cell", ok,
                 f"each grant record of {chosen} is refused on {beside}, and the frozen grant record of {beside} on "
                 f"{chosen}, with both names: {back}" if ok else
                 f"a grant record was not refused on another cell with both names: {said}, {back}")
    return {role: {"grant_id": facts["grants"][role]["grant"].grant_id, "refused_on_other": said[role]} for role in ROLES}


def run_refusals(setup, grader):
    name, config, facts = "refusals", setup["config"], setup["facts"]
    chosen, beside, profiles = config["cell"], config["beside"], facts["profiles"]
    d_beside = facts["derived"][beside]
    # An artifact names its cell by the support of the windows it reads: here that of the demonstration cell.
    artifact = {"schema": "cusense-artifact/v1", "model_id": "an artifact of the demonstration cell",
                "input": {"spec": {"support": {"first_subcarrier": 0, "subcarrier_step": 1,
                                               "subcarriers": d_beside["subcarriers"],
                                               "dmrs_symbols": d_beside["dmrs_symbols"],
                                               "rx": profiles[beside]["antennas"]["rx_ports"]}}}}
    said = refusal(lambda: cell.require(chosen, artifact, "the artifact of a plan", profiles))
    own = refusal(lambda: cell.require(beside, artifact, "the artifact of a plan", profiles))
    grader.check(name, "artifact", bool(said) and chosen in said and beside in said and own is None,
                 f"an artifact whose windows span the {d_beside['subcarriers']} subcarriers of {beside} is accepted by a "
                 f"plan of {beside} and refused by a plan of {chosen}, with both names: {said}" if said and own is None
                 else f"an artifact of {beside} offered to a plan of {chosen} was not refused, or was refused on its own "
                      f"cell: {said}, {own}")
    plan = refusal(lambda: cell.require(chosen, {"schema": "a plan", "cell": beside}, "the plan", profiles))
    engine = refusal(lambda: cell.require(chosen, {"support": {"subcarrier_step": 2, "subcarriers":
                                                               d_beside["pilots_per_dmrs_symbol"]}},
                                          "the engine", profiles))
    unknown = refusal(lambda: cell.require(chosen, {"schema": "a record without a cell"}, "the record", profiles))
    grader.check(name, "plan and engine", all((plan, engine, unknown)),
                 f"a plan that names {beside} and an engine on its comb are refused on {chosen}, and a record that "
                 f"names no cell is refused: {unknown}" if all((plan, engine, unknown)) else
                 f"not refused: plan {plan}, engine {engine}, a record without a cell {unknown}")
    set_record = copy.deepcopy(facts["set"]["config"])
    set_record["grant"] = grants.load(ROOT / config["frozen"][0]).record()
    episode = refusal(lambda: cell.require(chosen, set_record, f"the episode set {set_record.get('set_id')}", profiles))
    grader.check(name, "episode set", bool(episode) and beside in episode,
                 f"an episode set names its cell by its grant, and one on the grant of {beside} is refused on {chosen}: "
                 f"{episode}" if episode else "an episode set on the grant of the other cell was not refused")
    small = copy.deepcopy(profiles[chosen])
    small["carrier"]["fft_size"] = 2048
    wide = copy.deepcopy(profiles[beside])
    wide["carrier"]["grid_size_rb"] = 106
    fft = refusal(lambda: cell.check_profile(small))
    grid = refusal(lambda: cell.check_profile(wide))
    grader.check(name, "FFT size", bool(fft) and bool(grid),
                 f"a profile whose block count does not fit its FFT size is refused: {fft}" if fft and grid else
                 f"not refused: {chosen} on 2048 points ({fft}), {beside} with 106 blocks ({grid})")
    clash = copy.deepcopy(profiles[chosen])
    clash["sources"]["csi_rs"]["slot"] = clash["sources"]["prs"]["slot"]
    clash["sources"]["csi_rs"]["segments"][0]["symbols"] = list(clash["sources"]["prs"]["segments"][0]["symbols"])
    element = refusal(lambda: cell.check_profile(clash))
    hop = copy.deepcopy(profiles[chosen])
    hop["sources"]["srs"]["configuration"]["bandwidth_index"] = 1
    entry = refusal(lambda: cell.check_profile(hop))
    baseline = cell.srs_baseline_refusal(hop["sources"]["srs"])
    grader.check(name, "sources", bool(element) and entry is None and bool(baseline),
                 f"two sources that claim one element of a slot are refused ({element}); an SRS entry with B_SRS 1 is "
                 f"accepted as an entry and refused as the input of the baseline ({baseline})"
                 if element and entry is None and baseline else
                 f"sources: shared element {element}, entry with B_SRS 1 {entry}, baseline {baseline}")
    return {"artifact": said, "plan": plan, "engine": engine, "episode_set": episode, "fft": fft, "element": element,
            "srs_baseline": baseline}


# ---------------------------------------------------------------- builds
def run_builds(setup, grader):
    name, config = "builds", setup["config"]
    import native_adapter
    found = {}
    for key in ("adapter", "o3_adapter"):
        try:
            receipt = native_adapter.verified_receipt(ROOT / config["builds"][key])
            found[key] = {"build": config["builds"][key], "ocudu_build": receipt["ocudu_build"],
                          "executables": {tool: entry["sha256"] for tool, entry in receipt["executables"].items()},
                          "cuda": bool((receipt.get("pin") or {}).get("cuda")),
                          "patched": bool(receipt.get("patch") or receipt.get("o3_route"))}
        except (native_adapter.AdapterError, OSError, KeyError, ValueError) as error:
            found[key] = {"build": config["builds"][key], "problem": str(error)}
    setup["builds"] = found
    plain, routed = found["adapter"], found["o3_adapter"]
    ok = "problem" not in plain and not plain["patched"] and plain["cuda"]
    grader.check(name, "adapter", ok,
                 f"{plain['build']} verifies against its receipt: built with CUDA against the accepted receiver build "
                 f"{plain['ocudu_build']}, {len(plain['executables'])} tools" if ok else
                 f"{plain['build']}: "
                 + plain.get("problem", "it carries a patch or was built without CUDA. Build it with: python "
                                        "scripts/native_adapter.py build"))
    ok = "problem" not in routed and routed["patched"] and routed["cuda"]
    grader.check(name, "adapter with the route to the estimate", ok,
                 f"{routed['build']} verifies against its receipt: built against the patched receiver "
                 f"{routed['ocudu_build']}, with the route to the stage O3" if ok else
                 f"{routed['build']}: "
                 + routed.get("problem", "it carries no route to the estimate. Build it with: make native-build-o3 "
                                         "adapter-build-o3"))
    return found


# ---------------------------------------------------------------- what the stages stored
def radio_records(directory):
    """Every radio/v1 record under one stage, from its radio.jsonl files. A file that cannot be read is skipped."""
    found = []
    for path in sorted(Path(directory).rglob("radio.jsonl")):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    found.append(json.loads(line))
        except (OSError, ValueError):
            continue
    return found


def decode_runs(directory):
    """The native runs of Sprint 2.4 that must decode, by name: [(name, records)]. Its manifest lists them.

    The runs of its case bad-input feed a zero channel and a broken phase, and a CRC failure is
    what they must show: they are no decodes of the cell and are left out here.
    """
    listed = read_json(Path(directory) / "manifest.json")["runs"]
    found = []
    for item in listed:
        if str(item["name"]).startswith("bad-input"):
            continue
        found.append((item["name"], radio_records(Path(directory) / item["directory"])))
    return found


def paths_of(records):
    """backend -> executed path -> count, with the reasons of every fallback."""
    paths, reasons = {}, set()
    for record in records:
        path = record.get("path") if isinstance(record.get("path"), dict) else {}
        executed = str(path.get("executed"))
        paths.setdefault(str(record.get("backend")), {})
        paths[str(record.get("backend"))][executed] = paths[str(record.get("backend"))].get(executed, 0) + 1
        if path.get("fallback"):
            reasons.add(str(path["fallback"]))
    return paths, sorted(reasons)


def service_times(records, blocks, rx):
    """The PUSCH service time by backend over the decodes of the full grid, the first of each run excluded."""
    made = {}
    for record in records:
        timing, allocation = record.get("timing") or {}, record.get("allocation") or {}
        if timing.get("service_us") is None or timing.get("first_use") or allocation.get("prb_count") != blocks \
                or len(allocation.get("rx_ports") or []) != rx or record.get("outcome") != "decoded":
            continue
        made.setdefault(str(record.get("backend")), []).append(float(timing["service_us"]))
    result = {}
    for backend, times in sorted(made.items()):
        times.sort()
        result[backend] = {"count": len(times), "mean": sum(times) / len(times), "p50": times[len(times) // 2],
                           "p99": times[min(len(times) - 1, math.ceil(0.99 * len(times)) - 1)], "max": times[-1]}
    return result


def text_paths(paths):
    return "; ".join(f"{backend}: " + ", ".join(f"{count} on the {path} path" for path, count in sorted(found.items()))
                     for backend, found in sorted(paths.items())) or "no radio record"


def run_decode_facts(setup, grader):
    """What the decodes of the cell executed, read from the radio records of Sprint 2.4."""
    name, config, facts = "decode", setup["config"], setup["facts"]
    runs = decode_runs(setup["stages"] / "replay_pusch")
    records = [record for _, found in runs for record in found]
    unity = [record for run, found in runs if str(run).startswith("unity") for record in found]
    paths, reasons = paths_of(records)
    decoded = sum(record.get("outcome") == "decoded" for record in records)
    first = sum(record.get("outcome") == "decoded" for record in unity)
    resident = set(paths.get("cuda", {})) == {"resident"} and set(paths.get("cpu", {})) == {"host"}
    ok = bool(unity) and first == len(unity) and resident and decoded == len(records)
    grader.check(name, "executed paths", ok,
                 f"through unity first, {first} of {len(unity)} decodes at {config['cell']} returned the original bytes, "
                 f"and {decoded} of {len(records)} over the {len(runs)} runs that must decode "
                 f"({', '.join(str(run) for run, _ in runs)}): {text_paths(paths)}; every decode requested from the "
                 "CUDA processor ran its resident path and every one requested from the host processor the host path"
                 if ok else
                 f"{first} of {len(unity)} decodes through unity and {decoded} of {len(records)} over the runs that "
                 f"must decode returned the original bytes: {text_paths(paths)}; reasons of a fallback: "
                 f"{'; '.join(reasons) or 'none recorded'}")
    blocks = facts["profile"]["carrier"]["grid_size_rb"]
    times = service_times(records, blocks, facts["profile"]["antennas"]["rx_ports"])
    for backend, item in times.items():
        grader.note(name, f"PUSCH service time of {backend} at {config['cell']}, not graded: mean {item['mean']:.0f} us, "
                          f"median {item['p50']:.0f} us, largest {item['max']:.0f} us over {item['count']} decodes of "
                          f"{blocks} blocks on four receive ports, the first decode of each run excluded; the host is "
                          "not tuned")
    return {"runs": {str(run): len(found) for run, found in runs}, "records": len(records), "decoded": decoded,
            "unity": {"records": len(unity), "decoded": first}, "paths": paths, "fallback_reasons": reasons,
            "service_us": times}


def run_parity_facts(setup, grader):
    """The three parity classes of Sprint 5.2 at the cell, from the grade of its driver."""
    name, config = "parity", setup["config"]
    made = {"classes": {}, "tolerance": config["tolerance"]}
    try:
        results = read_json(setup["stages"] / "native_estimate" / "grade.json")["results"]
    except (OSError, ValueError, KeyError) as error:
        grader.check(name, "classes", False, f"the grade of Sprint 5.2 holds no results: {error}")
        return made
    for kind in CLASSES:
        rows = [item for item in results if item["case"] == kind]
        made["classes"][kind] = {"checks": len(rows), "passed": sum(item["passed"] for item in rows),
                                 "lines": [f"{item['check']}: {item['detail']}"[:900] for item in rows]}
    ok = all(item["checks"] and item["passed"] == item["checks"] for item in made["classes"].values())
    grader.check(name, "classes", ok,
                 "; ".join(f"{kind} {item['passed']} of {item['checks']} checks" for kind, item in made["classes"].items())
                 + f" at {config['cell']}, with the tolerances declared for this cell: flat within "
                   f"{config['tolerance']['flat']['abs_ulps']} FP16 spacing, varying and noisy within an NMSE of "
                   f"{config['tolerance']['noisy']['nmse']:g} or {config['tolerance']['noisy']['smoothing_fraction']} of "
                   "what smoothing changes")
    for kind in CLASSES:
        for line in made["classes"][kind]["lines"][:2]:
            grader.note(name, f"{kind}: {line[:600]}")
    records = radio_records(setup["stages"] / "native_estimate")
    made["paths"], made["fallback_reasons"] = paths_of(records)
    return made


# ---------------------------------------------------------------- storage
def tree_bytes(directory):
    return sum(path.stat().st_size for path in Path(directory).rglob("*") if path.is_file())


def run_storage(setup, grader):
    name, config, facts = "storage", setup["config"], setup["facts"]
    chosen, beside = config["cell"], config["beside"]
    derived, other = facts["derived"][chosen], facts["derived"][beside]
    store = setup["stages"] / "episode_pair" / "reference_pair" / "store"
    manifest = read_json(store / "manifest.json")
    opportunities = len(facts["pair"]["schedule"].opportunities)
    arrays = {key: (store / key).stat().st_size for key in ("a_h.npy", "b_h.npy", "w.npy")}
    payload = sum(arrays.values())
    per_opportunity = payload / opportunities
    wanted = derived["episode"]["bytes_per_opportunity"]
    # A .npy file holds its header before its values: at most a few hundred bytes of a file of megabytes.
    grader.check(name, "bytes per opportunity", 0 <= payload - wanted * opportunities <= 3 * 4096,
                 f"the stored pair of {chosen} holds {payload} bytes in its three arrays for {opportunities} "
                 f"opportunities, {per_opportunity:.0f} bytes each: the channel of both members and the noise they "
                 f"share, as complex64, where the profile gives {wanted}; that is "
                 f"{wanted / other['episode']['bytes_per_opportunity']:.2f} times the {other['episode']['bytes_per_opportunity']} "
                 f"bytes of {beside}")
    set_store = setup["stages"] / "episode_pair" / "episode_set" / "store"
    set_bytes = tree_bytes(set_store)
    set_manifest = read_json(set_store / "manifest.json")
    set_opportunities = set_manifest["counts"]["opportunities"]
    grader.note(name, f"the smoke set of {chosen} holds {set_manifest['counts']['episodes']} pairs and {set_opportunities} "
                      f"opportunities in {set_bytes} bytes on disk, {set_bytes / set_opportunities:.0f} per opportunity "
                      "with its manifests: what a set of N opportunities needs is N times that, and the budget of I-03 "
                      "is written from it")
    grids = sorted((setup["stages"] / "grid_apply" / "reference_pair" / "native" / "ingress").glob("*.c64"))
    grid_bytes = grids[0].stat().st_size if grids else None
    if grids:
        grader.check(name, "grid", grid_bytes == derived["grid"]["bytes_complex64"]
                     and len({path.stat().st_size for path in grids}) == 1,
                     f"each of the {len(grids)} grids of the pair read back from the receiver is {grid_bytes} bytes as "
                     f"complex64, {derived['grid']['values']} values, and {derived['grid']['bytes_stored']} bytes as "
                     f"the pin stores it; an exported estimate is {derived['o3']['bytes_fp16']} bytes and the comb of "
                     f"the stage O2 {derived['o2']['bytes']} bytes, which Sprint 3.1 and 5.2 verify on every record")
    else:
        grader.note(name, "the channel application archived no grid file under reference_pair/native/ingress: the "
                          f"profile gives {derived['grid']['bytes_stored']} bytes for a stored grid of {chosen}, and "
                          "no file was measured against it")
    return {"pair": {"opportunities": opportunities, "array_bytes": arrays, "bytes_per_opportunity": per_opportunity,
                     "profile_bytes_per_opportunity": wanted, "grid_gain": manifest["calibration"]["grid_gain"]},
            "smoke_set": {"episodes": set_manifest["counts"]["episodes"], "opportunities": set_opportunities,
                          "bytes_on_disk": set_bytes},
            "grid_bytes_complex64": grid_bytes, "grid_bytes_stored": derived["grid"]["bytes_stored"],
            "estimate_bytes_fp16": derived["o3"]["bytes_fp16"], "o2_bytes": derived["o2"]["bytes"],
            "ratio_to_beside": wanted / other["episode"]["bytes_per_opportunity"]}


# ---------------------------------------------------------------- the Table II row
def table_profile(table, tbs_bits=None):
    """The header that the pinned test prints for the row, in the form scripts/verify_pusch_log.py grades."""
    symbols = ",".join(str(symbol) for symbol in table["dmrs_symbols"])
    return {"label": f"{INDEX} table2", "iterations": table["iterations"], "json": "table-ii-100mhz.json",
            "workload": f"the Table II 100 MHz one-layer row: {table['prb']} PRB, MCS {table['mcs']} "
                        f"({table['mcs_table']}), {table['layers']} layer, {table['ports']} RX port",
            "config": f"Config: {table['prb']} PRB, {table['sinr_db']:.1f} dB SINR, MCS {table['mcs']} "
                      f"(table={table['mcs_table']}), {table['layers']} layer(s), {table['ports']} RX port(s), "
                      f"DMRS Type1 [{symbols}], transform_precoding=off, {table['iterations']} iterations, "
                      f"{table['warmup']} warmup, rx_device_grid=direct-managed, gpu_output=pinned",
            "tbs": None}


def table_command(table, test, cpus, gpu_uuid):
    """The command of the row: that of the paper profile of scripts/native_ocudu.py, at the block count of the cell."""
    return ["timeout", "--kill-after=10s", table["timeout"], "taskset", "-c", cpus, "env",
            f"CUDA_VISIBLE_DEVICES={gpu_uuid}", "OCUDU_PUSCH_ACCELERATION_TIMING=1", str(test),
            "--prb", str(table["prb"]), "--sinr", f"{table['sinr_db']:g}", "--mcs", str(table["mcs"]),
            "--mcs-table", table["mcs_table"], "--layers", str(table["layers"]), "--ports", str(table["ports"]),
            "--dmrs-type", "type1", "--dmrs-symbols", ",".join(str(symbol) for symbol in table["dmrs_symbols"]),
            "--iterations", str(table["iterations"]), "--warmup", str(table["warmup"]), "--cpu-every", "1",
            "--rx-device-grid", "direct-managed", "--require-gpu-resident", "--gpu-output-buffer", "pinned", "--quiet"]


def grade_table(text, table):
    """Grade one transcript of the row with the gates of Sprint 1.2. Returns (failed, lines, record).

    The verifier of Sprint 1.2 grades a profile by name. The row of this cell is registered for
    the call and removed after it: the file of the verifier is not edited.
    """
    import verify_pusch_log
    if table["warmup"] != verify_pusch_log.WARMUP:
        raise DriverError(f"the verifier of Sprint 1.2 grades {verify_pusch_log.WARMUP} warmup iterations")
    name, kept = "table2_100mhz", verify_pusch_log.PROFILES
    verify_pusch_log.PROFILES = dict(kept, **{name: table_profile(table)})
    try:
        return verify_pusch_log.grade_transcript(text, name)
    finally:
        verify_pusch_log.PROFILES = kept


def table_comparison(record, table, tbs_bits):
    """The row of this host beside the row of the paper. Nothing of it is graded."""
    paper = table["paper"]
    times = record.get("service_time_us") or {}
    cpu, gpu = ((times.get(key) or {}).get("mean") for key in ("cpu", "gpu"))
    made = {"graded": False, "paper": paper, "tbs_bits": (record.get("workload") or {}).get("tbs_bits"),
            "tbs_bits_of_the_grant": tbs_bits, "cpu_mean_us": cpu, "gpu_mean_us": gpu,
            "reported_speedup": record.get("reported_speedup")}
    if cpu and gpu:
        made.update(cpu_mean_delta_percent=100 * (cpu / paper["cpu_mean_us"] - 1),
                    gpu_mean_delta_percent=100 * (gpu / paper["gpu_mean_us"] - 1),
                    gpu_faster_on_this_run=gpu < cpu)
    return made


def run_table2(setup, grader):
    name, config, facts = "table2", setup["config"], setup["facts"]
    table = config["table2"]
    import native_adapter
    import native_ocudu
    run = setup["out"] / "table2"
    run.mkdir()
    grant = facts["grants"]["table2"]["grant"]
    measured = {"directory": "table2", "graded": "correctness, as Sprint 1.2 graded its row"}
    try:
        build = native_adapter.accepted_build()
        gpu = native_ocudu.selected_gpu()
        native_ocudu.record_command(["nvidia-smi", "-q", "-i", gpu["uuid"]], run, "nvidia-smi.txt")
        native_ocudu.checked_build(build, run, gpu, native_ocudu.locked_source("ocudu")["commit"])
        pinned = native_ocudu.AFFINITY.issubset(os.sched_getaffinity(0))
    except (native_adapter.AdapterError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        grader.check(name, "build", False, f"the accepted receiver build cannot be measured on this host: {error}")
        return measured
    grader.check(name, "build", pinned,
                 f"the accepted receiver build {build} has the identity of its receipt, on {gpu['name']} with driver "
                 f"{gpu['driver']}; the cores {native_ocudu.SPARK['cpus']} of the paper are "
                 f"{'allowed to this process' if pinned else 'NOT in the allowed CPU set of this process'}")
    if not pinned:
        return measured
    command = table_command(table, build / native_ocudu.TEST, native_ocudu.SPARK["cpus"], gpu["uuid"])
    conditions = native_ocudu.measurement_conditions(run)
    conditions.update(profile="table2_100mhz", command=[str(word) for word in command])
    write_json(run / "measurement-conditions.json", conditions)
    status = None
    try:
        native_ocudu.record_command(command, run, "pusch.log")
    except native_ocudu.CommandFailed as error:
        status = str(error)
    text = native_ocudu.read_log(run / "pusch.log")
    failed, lines, record = grade_table(text, table)
    (run / "verification.txt").write_text("\n".join(lines) + "\n", encoding="ascii", errors="backslashreplace")
    comparison = table_comparison(record, table, grant.tbs_bits)
    record["comparison"] = comparison
    write_json(run / "table-ii-100mhz.json", record)
    gates = record["gates"]
    same_tbs = comparison["tbs_bits"] == grant.tbs_bits and round(grant.tbs_bits / 1000, 1) == table["paper"]["tbs_kbit"]
    grader.check(name, "workload", status is None and gates.get("workload") and same_tbs,
                 f"the pinned test ran the row at {table['prb']} blocks: MCS {table['mcs']} of {table['mcs_table']}, one "
                 f"layer, one receive port, {comparison['tbs_bits']} bits, the {table['paper']['tbs_kbit']} kb of the "
                 f"paper and the size of the grant record {grant.grant_id}, {table['iterations']} measured iterations"
                 if status is None and gates.get("workload") and same_tbs else
                 f"the row did not run as planned: {status or 'the header or the block size differs'}; "
                 f"{comparison['tbs_bits']} bits against {grant.tbs_bits} of the grant record (table2/pusch.log)")
    correct = all(gates.get(key) for key in ("cpu_decodes", "gpu_decodes", "decoded_bytes", "cuda_work",
                                             "native_verdict"))
    decodes = record.get("decodes") or {}
    grader.check(name, "correctness", status is None and correct,
                 f"{decodes.get('cpu_crc_pass')} of {table['iterations']} CPU and {decodes.get('gpu_crc_pass')} of "
                 f"{table['iterations']} GPU decodes with {decodes.get('cpu_gpu_byte_mismatches')} differing bytes, on "
                 f"the resident path with a producer-owned grid ({decodes.get('producer_owned_grid')} of "
                 f"{table['iterations']}): the paper reports {table['paper']['cpu_crc_pass']}/{table['paper']['measured']}"
                 if status is None and correct else
                 "; ".join(line for line in lines if line.startswith("FAIL"))[:900] or str(status))
    measured.update(gates=gates, comparison=comparison, command=shlex.join(str(word) for word in command),
                    correctness=bool(status is None and correct))
    if status is None and correct and gates.get("service_times") and comparison.get("cpu_mean_us"):
        paper = table["paper"]
        grader.note(name, f"performance, not graded: CPU mean {comparison['cpu_mean_us']} us here and "
                          f"{paper['cpu_mean_us']} us in the paper ({comparison['cpu_mean_delta_percent']:+.1f} percent); "
                          f"GPU mean {comparison['gpu_mean_us']} us here and {paper['gpu_mean_us']} us in the paper "
                          f"({comparison['gpu_mean_delta_percent']:+.1f} percent); speedup "
                          f"{comparison['reported_speedup']:.2f}x here and {paper['speedup']}x in the paper "
                          f"({paper['comparison']}, {paper['revision']}). The host is not tuned")
    else:
        grader.note(name, "the comparison with the paper is withheld: a time measured on a path that fell back or "
                          "decoded wrongly compares nothing")
    return measured


# ---------------------------------------------------------------- the record
def run_record(setup, grader, measured, partial):
    name, config, facts = "record", setup["config"], setup["facts"]
    chosen = config["cell"]
    stages = setup["records"]
    blocked = []
    for stage, case, sprint in STAGES:
        record = stages.get(stage)
        if record is None or not record["passed"]:
            blocked.append({"stage": stage, "sprint": sprint, "case": case,
                            "reason": str((record or {}).get("reason") or "the stage was not run: an earlier stage "
                                                                          "did not close")[:900]})
    decode, parity = measured.get("decode") or {}, measured.get("parity") or {}
    executed = decode.get("paths") or {}
    status = "runs" if not blocked and not partial else ("partial" if partial and not blocked else "blocked")
    made = {
        "schema": RECORD_SCHEMA, "index": INDEX, "selector": SELECTOR, "run_id": setup["out"].parent.name,
        "host": platform.node(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cell": chosen, "beside": config["beside"], "status": status,
        "profiles": {key: dict(facts["files"][key], profile=facts["profiles"][key], derived=facts["derived"][key],
                               srs=cell.srs_facts(facts["profiles"][key])) for key in cell.CELLS},
        "differs_in": cell.one_factor(facts["profiles"][config["beside"]], facts["profiles"][chosen]),
        "grants": {role: {"grant_id": item["grant"].grant_id, "path": item["path"], "sha256": item["sha256"],
                          "cell": item["cell"], "departs_from_default": item["departs"],
                          "tbs_bits": item["grant"].tbs_bits, "tb_bytes": len(item["grant"].tb),
                          "tb_sha256": hashlib.sha256(item["grant"].tb).hexdigest()}
                   for role, item in facts["grants"].items()},
        "episodes": {"pair": {"config": facts["pair"]["path"], "sha256": facts["pair"]["sha256"]},
                     "set": {"config": facts["set"]["path"], "sha256": facts["set"]["sha256"]}},
        "builds": setup.get("builds"), "stages": stages,
        "loopback": measured.get("loopback"),
        "decode": decode, "parity": parity, "storage": measured.get("storage"), "table2": measured.get("table2"),
        "executed": {"paths": executed, "fallback_reasons": decode.get("fallback_reasons", [])},
        "blocked": {"what": config["blocks"], "on": blocked} if blocked else None,
        "graded": "function at the cell: decodes, parity classes and the correctness of the Table II row. No "
                  "latency, no detection rate and no service level is graded here",
    }
    write_json(setup["out"] / "cell_profiles.json", made)
    stages_passed = sum(record["passed"] for record in stages.values())
    grader.check(name, "cell_profiles.json", not blocked and not partial,
                 f"{chosen} runs on the staged harness: both profiles with their hashes, {len(facts['grants'])} grant "
                 f"records, {stages_passed} of {len(STAGES)} accepted drivers closed at the cell, the decodes on the "
                 f"host path and on the resident CUDA path, the three parity classes and the storage of a set "
                 "(cell_profiles.json)" if not blocked and not partial else
                 (f"written for a partial run, which closes nothing: {stages_passed} of {len(STAGES)} stages closed and "
                  "none failed" if not blocked else
                  f"{chosen} is blocked: {'; '.join(item['sprint'] + ' ' + item['stage'] for item in blocked)} did not "
                  f"close; executed paths: {text_paths(executed)}; first reason: {blocked[0]['reason'][:500]}. Until it "
                  f"is repaired these wait: {'; '.join(config['blocks'])} (cell_profiles.json)"))
    return made


# ---------------------------------------------------------------- the plan
def plan(config):
    """Resolve everything the driver reads and writes for its stages. Launch nothing, write nothing."""
    try:
        facts = resolve(config)
    except (CellError, GrantError, EpisodeError, DriverError, ws.WorkshopError, OSError, ValueError) as error:
        print(f"FAIL  {type(error).__name__}: {error}")
        return 1
    chosen = config["cell"]
    for key in cell.CELLS:
        made = facts["derived"][key]
        print(f"PLAN  profile {key}: {facts['files'][key]['path']} {facts['files'][key]['sha256']}, {made['blocks']} "
              f"blocks, {made['subcarriers']} subcarriers, FFT {made['fft_size']}, {len(cell.SOURCES)} sources")
    problems = []
    for key in (chosen, config["beside"]):
        problems += number_problems(facts["derived"][key], cell.srs_facts(facts["profiles"][key]),
                                    config["expect"][key])[1]
    if problems:
        print(f"FAIL  numbers: {problems[0]}")
        return 1
    try:
        protocol = ws.Records(ROOT / config["records"]).protocol
        slots = {key: protocol["cell_profiles"][key]["sha256"] for key in cell.CELLS}
    except (ws.WorkshopError, KeyError, TypeError, OSError) as error:
        print(f"FAIL  protocol: {error}")
        return 1
    if any(slots[key] != facts["files"][key]["sha256"] for key in cell.CELLS):
        print(f"FAIL  protocol: the slots of the draft hold {slots} and the profiles have other hashes")
        return 1
    for role in ROLES:
        item = facts["grants"][role]
        print(f"PLAN  grant {role}: {item['path']} {item['sha256']}, {item['grant'].grant_id} of {item['cell']}, "
              f"{item['grant'].tbs_bits} bits")
    for key in ("pair", "set"):
        print(f"PLAN  episodes {key}: {facts[key]['path']} {facts[key]['sha256']}")
    stages = Path("<output>") / "stages"
    try:
        for name, case, sprint in STAGES:
            measured = {"grid_gain": 1.0, "loopback": None}  # stand-ins: a run records both
            made = stage_config(name, config, facts, measured)
            command = stage_command(name, config, stages, stages / f"{name}.json",
                                    ring_record_bytes(facts["derived"][chosen])[1])
            late = " (the grid gain is filled from the trace of the run)" if name in ("grid_apply", "replay_pusch") else ""
            if name == "replay_pusch":
                late = late[:-1] + ", and a shipped grant whose loopback took another LDPC iteration count than the " \
                                   "accepted one is left out of the unity case)"
            print(f"PLAN  stage {sprint} {name} of the case {case}: driver {config['stages'][name]['driver']} "
                  f"{facts['stages'][name]['driver_sha256'][:16]}, on the accepted configuration "
                  f"{config['stages'][name]['base']} {facts['stages'][name]['base_sha256'][:16]} with "
                  f"{len(ws.canonical(made))} bytes of values for {chosen}{late}")
            print("PLAN    " + shlex.join(command[1:]))
    except (DriverError, KeyError, TypeError, estimate.NativeEstimateError) as error:
        print(f"FAIL  stage configuration: {type(error).__name__}: {error}")
        return 1
    table = config["table2"]
    command = table_command(table, "<accepted build>/tests/.../pusch_e2e_pipeline_test", "5-9,15-19", "<GPU>")
    print(f"PLAN  table2: {table_profile(table)['workload']}, {facts['grants']['table2']['grant'].tbs_bits} bits, "
          f"beside {table['paper']['comparison']}")
    print("PLAN    " + shlex.join(command))
    print(f"{SELECTOR}: the plan resolves for {chosen}: 2 profiles, {len(ROLES)} grant records, 2 episode "
          f"configurations, {len(STAGES)} stages and the Table II row; nothing was launched or written")
    return 0


# ---------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the records of this run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--through", choices=THROUGH, help="stop after this stage: a partial run that closes nothing")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except DriverError as error:
        parser.exit(2, f"{SELECTOR}: {error}\n")
    if args.plan:
        return plan(config)
    if args.output_dir is None:
        parser.exit(2, f"{SELECTOR}: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"{SELECTOR}: {out} already exists. Evidence is never overwritten.\n")
    try:
        facts = resolve(config)
    except (CellError, GrantError, EpisodeError, DriverError, OSError, ValueError) as error:
        parser.exit(2, f"{SELECTOR}: {type(error).__name__}: {error}\n")
    out.mkdir(parents=True)
    out = out.resolve()
    (out / "stages").mkdir()
    grader = Grader()
    setup = {"config": config, "facts": facts, "out": out, "stages": out / "stages", "records": {}, "builds": None}
    measured = {}
    last = THROUGH.index(args.through) if args.through else len(THROUGH) - 1
    partial = last < len(THROUGH) - 1

    def guarded(case, action, default=None):
        before = len(grader.results)
        try:
            return action()
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
            return default
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")

    measured["profiles"] = guarded("profiles", lambda: run_profiles(setup, grader))
    measured["grants"] = guarded("grants", lambda: run_grants(setup, grader))
    measured["refusals"] = guarded("refusals", lambda: run_refusals(setup, grader))
    guarded("builds", lambda: run_builds(setup, grader))
    ready = not grader.failed("profiles") and not grader.failed("grants") and not grader.failed("builds")
    stopped = None if ready else "the profiles, the grant records or the builds did not pass"
    trace = {}
    for stage, case, sprint in STAGES:
        position = THROUGH.index(case)
        if position > last:
            grader.check(case, f"{sprint} {stage}", False, f"not run: this run stops after the stage {args.through}")
            continue
        if stopped:
            not_run(grader, case, sprint, stage, stopped)
            continue
        record = guarded(case, lambda: run_stage(setup, grader, stage, case, sprint, trace), {"passed": False})
        if not record or not record.get("passed"):
            stopped = f"the stage {sprint} {stage} did not close, and every later stage reads what it stores"
            continue
        if stage == "grant_fixture":
            trace["loopback"] = loopbacks(setup["stages"] / "grant_fixture", facts["order"])
            accepted = facts["stages"]["replay_pusch"]["config"]["unity"]["expect"]["ldpc_iterations"]
            shipped = [facts["grants"][role]["grant"] for role in ("table2", "offset")]
            _, left = unity_grants(accepted, shipped, trace["loopback"])
            measured["loopback"] = {"ldpc_iterations_mean": trace["loopback"], "accepted_expectation": accepted,
                                    "left_out_of_unity": left}
            for grant_id, found in left.items():
                grader.note(case, f"the host loopback of {grant_id} decoded its block with a mean of {found!r} LDPC "
                                  f"iterations on the identity channel. The driver of Sprint 2.4 holds every unity "
                                  f"decode of the host path to {accepted!r}, the count of the grants of the "
                                  f"demonstration, and takes one value: {grant_id} is left out of its unity case. Its "
                                  "host decode is this loopback, and the Table II row decodes its workload on the "
                                  "host path and on the resident path")
        elif stage == "episode_pair":
            try:
                manifest = read_json(setup["stages"] / "episode_pair" / "reference_pair" / "store" / "manifest.json")
                trace["grid_gain"] = manifest["calibration"]["grid_gain"]
                grader.note(case, f"the stored pair of {config['cell']} has the grid gain {trace['grid_gain']!r}: the "
                                  "stages of the case decode expect it, as the stages of the demonstration expected "
                                  "the gain of their pair")
            except (OSError, ValueError, KeyError) as error:
                stopped = f"the stored pair names no grid gain: {error}"
        elif stage == "replay_pusch":
            measured["decode"] = guarded("decode", lambda: run_decode_facts(setup, grader))
        elif stage == "native_estimate":
            measured["parity"] = guarded("parity", lambda: run_parity_facts(setup, grader))
    if setup["records"].get("grid_apply", {}).get("passed"):
        measured["storage"] = guarded("storage", lambda: run_storage(setup, grader))
    else:
        grader.check("storage", "bytes per opportunity", False, "not measured: the cell was not traced and applied")
    if THROUGH.index("table2") > last:
        grader.check("table2", "row", False, f"not run: this run stops after the stage {args.through}")
    else:
        measured["table2"] = guarded("table2", lambda: run_table2(setup, grader))
    guarded("record", lambda: run_record(setup, grader, measured, partial))

    failed = grader.failed()
    cases_passed = [case for case in CASES if not grader.failed(case)]
    complete = not failed and not partial
    cuda = set(((measured.get("decode") or {}).get("paths") or {}).get("cuda", {})) == {"resident"}
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "cases": len(CASES),
        "cases_passed": len(cases_passed), "cases_failed": len(CASES) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else ("partial" if partial else "fail"),
        "hardware_gate": "closed" if complete and cuda else
                         ("open: a partial run, stopped after the stage " + str(args.through) if partial else
                          "open: a stage did not close at the cell, or no decode ran the resident CUDA path"),
        "acceptance": "build accepted: function at the cell on training and validation entries, nothing graded",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(CASES)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (ROOT / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "command": shlex.join([sys.executable, *sys.argv]),
        "config": {"path": str(args.config), "sha256": digest(args.config)},
        "launched": "the accepted drivers of Sprints 2.1, 2.2, 2.3, 2.4, 3.1 and 5.2 on the staged harness, and the "
                    "pinned PUSCH test for the Table II row; no deployment, no sensor and no DU",
        "stages": {name: {key: record.get(key) for key in ("driver", "driver_sha256", "config_sha256", "command",
                                                           "seconds", "exit_status", "passed")}
                   for name, record in setup["records"].items()},
        "files": {path.name: digest(path) for path in files}})
    print(grader.lines[-1])
    print(f"{SELECTOR}: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
