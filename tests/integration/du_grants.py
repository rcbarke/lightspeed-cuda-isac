#!/usr/bin/env python3
"""Sprint 5.1 integration driver (selector du_grants): the DU of the pin schedules, decodes and exports.

The driver runs du_gnb, the gNB of the pinned source with the grant binding of
native/ocudu_adapter/du/ and the upper-PHY grid ingress of native/ocudu_adapter/ingress/, with no
UE and no core attached. The scheduler of the DU issues the grants. Each case answers one question
of the card:

  build        the DU build verifies against its receipt, is the binary, split and ingress adapter
               of the launch profile and has the build options the profile requires; the
               scheduler's side of the binding was compiled without a header of a PHY, and every
               upstream symbol it uses is listed with its file
  grant_set    every member of the declared grant set is a legal grant, and the accepted fixture
               adapter of Sprint 2.1 generates its transmit grid, which is bound by hash
  stimulus     the accepted channel application of Sprint 2.3 applies every stimulus class to
               every member: the known payloads at high SNR and the CRC failure fixture
  <arm>        one launch of the DU per arm of the configuration, alternating the legal allocations
               with the tap off and on: the binary names the split of the profile at startup, the
               three seams were entered, grants.jsonl and radio.jsonl account for every offered
               grant exactly once under a key no other grant has, and every admitted grant ends as
               its stimulus class says
  tap          the admitted grants, the DM-RS masks, the original transmit bytes and the true CRC
               are the same with the tap disabled and enabled
  parity       the receiver's own estimate of the live allocations against the matched estimator
               on the stored grid, under the three tolerance classes of Sprint 5.2
  fallbacks    retransmissions and decodes of the host path, recorded apart from everything above

    python tests/integration/du_grants.py --config configs/integration/du_grants.json \\
        --output-dir results/runs/s51-spark-001/du_grants

This is a build acceptance: it records what it sees of latency and grades none of it. The staged
harness, its tools and its results are read and never written.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import signal
import struct
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.episodes import grid_apply as replay  # noqa: E402
from ocudu_cuda_isac.episodes import native_estimate as estimates  # noqa: E402
from ocudu_cuda_isac.episodes.du_grants import DuGrantsError  # noqa: E402
from ocudu_cuda_isac.episodes.grant import GrantError  # noqa: E402
from ocudu_cuda_isac.replay import ContractError, load_json  # noqa: E402
from ocudu_cuda_isac.sensing import native_estimate as reference  # noqa: E402
from ocudu_cuda_isac.sensing import pilot_ls as pilots  # noqa: E402
import native_adapter  # noqa: E402
import native_du  # noqa: E402

CONFIG_SCHEMA = "integration-config/du_grants/v1"
GRADE_SCHEMA = "integration-grade/du_grants/v1"
PARITY_SCHEMA = "du-parity/v1"
FIXTURE_SCHEMA = "grant-fixture-native/v1"
CONFIG_FIELDS = ("schema", "selector", "profile", "du_build", "parity", "stimuli", "order", "limits", "tap", "time_scaling",
                 "launch_timeout_s", "tail_grants", "arms", "expect")
FIXED_CASES = ("build", "grant_set", "stimulus")
CLOSING_CASES = ("tap", "parity", "fallbacks")
TOOL_TIMEOUT_S = 1800
STOP_GRACE_S = 30
# A launch is given the time its declared grants need at a fifth of the rate the DU issues them
# at, after an allowance for its start, and never more than launch_timeout_s of the configuration.
# The cell issues about 500 grants a second at a time scaling of 1, and the DU starts in about
# 4 s on the Spark: a launch whose test UE is not served is stopped after half a minute and not
# after the two minutes that every launch may take.
LAUNCH_START_S = 20
LAUNCH_GRANTS_PER_S = 100
# The seam that says whether the scheduler of the binary holds the correction of the attach order.
ATTACH_SEAM = "scheduler_attach"
# Of every launch: the lines of each log and the offered grants that are kept beside the grade. Of a
# launch that did not end as declared: the lines of the DU's output that are printed as notes.
LOG_START_LINES = 40
LOG_END_LINES = 60
NOTE_END_LINES = 6
FIRST_GRANTS = 24
OUTSIDE_SHAPES = 4


class ConfigError(ValueError):
    """The configuration or the run setup is unusable. Nothing was graded."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def last_line(path):
    try:
        lines = [line for line in Path(path).read_text(errors="replace").splitlines() if line.strip()]
    except OSError:
        return "no output"
    return lines[-1][:240] if lines else "no output"


def log_lines(path):
    """The non-empty lines of a log, each in ASCII and cut to a width that a summary can hold."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return []
    return ["".join(letter if 32 <= ord(letter) < 127 else "?" for letter in line.rstrip())[:300]
            for line in text.splitlines() if line.strip()]


def log_end(path, lines):
    """The last non-empty lines of a log."""
    return log_lines(path)[-lines:]


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30,
                              check=False).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class Grade:
    """Collects the checks of the run and prints each as it is made."""

    def __init__(self):
        self.results, self.lines = [], []

    def _line(self, text):
        self.lines.append(text)
        print(text, flush=True)

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self._line(("PASS" if passed else "FAIL") + f"  S5.1 {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, text):
        self._line(f"NOTE  S5.1 {case} {text}")


def load_config(path):
    try:
        config = load_json(Path(path))
    except (ContractError, OSError) as error:
        raise ConfigError(f"cannot read the configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != set(CONFIG_FIELDS) or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != "du_grants":
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object for the selector du_grants")
    stimuli, order = config["stimuli"], config["order"]
    if not isinstance(stimuli, list) or not stimuli or len(set(stimuli)) != len(stimuli) \
            or any(name not in dg.STIMULI for name in stimuli):
        raise ConfigError(f"stimuli names stimulus classes once each, from {', '.join(dg.STIMULI)}")
    if not isinstance(order, list) or not order or any(name not in stimuli for name in order) or set(order) != set(stimuli):
        raise ConfigError("order names every stimulus class of the run at least once")
    expects = {dg.STIMULI[name]["expect"] for name in stimuli}
    if expects != {"decoded", "crc_fail"}:
        raise ConfigError("the stimulus classes hold at least one known payload at high SNR and the CRC failure fixture")
    if {dg.STIMULI[name]["parity"] for name in stimuli} - {None} != {"flat", "varying", "noisy"}:
        raise ConfigError("the stimulus classes hold the three parity classes flat, varying and noisy")
    limits = config["limits"]
    if not isinstance(limits, dict) or set(limits) != {"max_grants", "window_slots", "completion_slots", "keep_blocks"}:
        raise ConfigError("limits requires exactly max_grants, window_slots, completion_slots and keep_blocks")
    tap = config["tap"]
    if not isinstance(tap, dict) or set(tap) != {"copy_stream", "timeout_us", "keep"} or tap["copy_stream"] != "producer":
        raise ConfigError("tap requires copy_stream, timeout_us and keep, and the copy stream producer: a DU decodes PDUs "
                          "back to back")
    arms = config["arms"]
    if not isinstance(arms, list) or not arms:
        raise ConfigError("arms lists the launches of the run")
    names = []
    for arm in arms:
        if not isinstance(arm, dict) or set(arm) != {"arm", "allocation", "tap", "stop_after_grants", "sfn_wrap"} \
                or arm["tap"] not in ("none", "o3") or type(arm["stop_after_grants"]) is not int \
                or not 0 < arm["stop_after_grants"] <= limits["max_grants"] or type(arm["sfn_wrap"]) is not bool:
            raise ConfigError("an arm requires arm, allocation, tap (none or o3), stop_after_grants within max_grants and "
                              "sfn_wrap")
        if arm["arm"] in names or arm["arm"] in FIXED_CASES + CLOSING_CASES:
            raise ConfigError(f"the arm name {arm['arm']!r} is taken")
        names.append(arm["arm"])
    for allocation in sorted({arm["allocation"] for arm in arms}):
        taps = sorted(arm["tap"] for arm in arms if arm["allocation"] == allocation)
        if taps != ["none", "o3"]:
            raise ConfigError(f"the allocation {allocation} needs one arm with the tap off and one with it on")
    if len({arm["allocation"] for arm in arms}) < 2:
        raise ConfigError("the arms alternate at least two legal allocations")
    if not any(arm["sfn_wrap"] for arm in arms):
        raise ConfigError("one arm runs through the wrap of the frame number (sfn_wrap)")
    expect = config["expect"]
    if not isinstance(expect, dict) or set(expect) != {"members", "min_admitted", "min_estimates_per_class"}:
        raise ConfigError("expect requires exactly members, min_admitted and min_estimates_per_class")
    return config


# ---------------------------------------------------------------- tools
def run_tool(command, log, timeout=TOOL_TIMEOUT_S, env=None, cwd=None):
    """Run one native tool with its output in a log. Returns its exit status, or -1 when it could not run."""
    with Path(log).open("w") as stream:
        stream.write(shlex.join(str(word) for word in command) + "\n")
        stream.flush()
        try:
            return subprocess.run([str(word) for word in command], stdout=stream, stderr=subprocess.STDOUT,
                                  timeout=timeout, check=False, env=env, cwd=cwd).returncode
        except (OSError, subprocess.TimeoutExpired) as error:
            stream.write(f"{type(error).__name__}: {error}\n")
            return -1


def read_grid(path, values):
    """The raw little-endian complex64 grid the fixture adapter writes."""
    data = Path(path).read_bytes()
    if len(data) != 8 * values:
        raise GrantError(f"{Path(path).name} holds {len(data)} bytes, the grant's grid needs {8 * values}")
    parts = struct.unpack(f"<{2 * values}f", data)
    return [complex(parts[index], parts[index + 1]) for index in range(0, 2 * values, 2)]


def launch_seconds(config, spec):
    """How long one launch may run before it is stopped: see LAUNCH_START_S."""
    needed = LAUNCH_START_S + spec["stop_after_grants"] * max(float(config["time_scaling"]), 1.0) / LAUNCH_GRANTS_PER_S
    return min(float(config["launch_timeout_s"]), needed)


def launch(binary, configuration, plan_path, directory, timeout_s):
    """Run the DU on one plan until it stops itself. Returns (exit status, whether it had to be stopped)."""
    environment = dict(os.environ)
    environment[dg.PLAN_VARIABLE] = str(plan_path)
    command = [str(binary), "-c", str(configuration)]
    with (directory / "du.log").open("w") as log:
        log.write(shlex.join(command) + "\n")
        log.flush()
        try:
            # The application reads commands from its standard input and watches it. It is given a
            # pipe that stays open and silent: a closed input would be reported as readable forever.
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.PIPE,
                                       env=environment, cwd=directory)
        except OSError as error:
            log.write(f"{type(error).__name__}: {error}\n")
            return -1, False
        try:
            try:
                return process.wait(timeout=timeout_s), False
            except subprocess.TimeoutExpired:
                # The run did not close at its declared number of grants. It is asked to stop as an operator would.
                process.send_signal(signal.SIGINT)
                try:
                    return process.wait(timeout=STOP_GRACE_S), True
                except subprocess.TimeoutExpired:
                    process.kill()
                    return process.wait(), True
        finally:
            process.stdin.close()


# ---------------------------------------------------------------- build
def run_build(grader, config, profile, receipt, out):
    name = "build"
    facts = dg.check_build(profile, receipt)
    grader.check(name, "receipt", True,
                 f"{receipt['du_build']} verifies against {native_du.RECEIPT}: du_gnb {facts['sha256'][:12]}, "
                 f"{receipt['tests_run']} adapter tests, {receipt['compiler_warnings']} compiler warnings, linked against "
                 f"{receipt['ocudu_build']}")
    grader.check(name, "profile", True,
                 f"the profile {profile['profile_id']} names the binary {facts['binary']}, the split {facts['split']} and "
                 f"the ingress adapter {facts['ingress']['adapter']} at {facts['ingress']['seam']}, and the build has "
                 "every option it requires: "
                 + ", ".join(option for option, needed in sorted(profile["build_options"].items()) if needed))
    side = receipt["scheduler_side"]
    entries = receipt["gnb"]["entries"]
    write_json(out / "scheduler_symbols.json", {
        "selector": "du_grants", "what": "every upstream symbol the scheduler's side of the grant binding uses, with the "
        "file of the pinned source that declares it; the part that moves with the L2", "sources": side["sources"],
        "compiled_without_phy_headers": side["compiled_without_phy_headers"], "ocudu_source": receipt["ocudu_source"],
        "upstream_symbols": side["upstream_symbols"], "entries": entries})
    listed = side["upstream_symbols"]
    clean = side["compiled_without_phy_headers"] is True and bool(listed) \
        and not any("/phy/" in "/" + item["file"] for item in listed)
    grader.check(name, "scheduler side", clean,
                 f"{', '.join(Path(path).name for path in side['sources'])} compiled with the headers of the PHY removed "
                 f"from the include path; {len(listed)} upstream symbols in {len({item['file'] for item in listed})} files, "
                 "none of a PHY (scheduler_symbols.json)" if clean else
                 "the scheduler's side was not shown to compile without the headers of a PHY")
    grader.check(name, "entries", len(entries) == 2 and all(item.get("archive") for item in entries.values()),
                 "; ".join(f"{item['function']} in {Path(item['archive']).name}" for item in entries.values())
                 + ": the two functions of the pinned source the binding enters at, by interposition at link time")
    return {"facts": facts, "symbols": len(listed)}


# ---------------------------------------------------------------- grant set
def run_grant_set(grader, config, profile, receipt, out):
    name = "grant_set"
    base_path = ROOT / profile["grant_set"]["base_grant"]
    members = dg.expand(profile, load_json(base_path))
    grader.check(name, "declared set", len(members) == config["expect"]["members"],
                 f"{len(members)} members: the slots {profile['grant_set']['slots']} by the allocations "
                 + ", ".join(f"{item['name']} (blocks {item['prb_start']} to {item['prb_start'] + item['prb_count'] - 1})"
                             for item in profile["grant_set"]["allocations"])
                 + f", {profile['grant_set']['mcs'][0]['table']} index {profile['grant_set']['mcs'][0]['index']}, from "
                 f"{profile['grant_set']['base_grant']}; {config['expect']['members']} expected")
    adapter = Path(receipt["executables"]["grant_fixture"]["path"])
    stores, listed, failed = [], [], []
    for member in members:
        grant, directory = member.grant, out / "grant_set" / member.member_id
        directory.mkdir(parents=True)
        try:
            grants.export(grant, directory / "request")
            (directory / "native").mkdir()
            status = run_tool([adapter, "--grant", directory / "request" / "grant.json", "--tb",
                               directory / "request" / "tb.bin", "--output-dir", directory / "native", "--dmrs-reference",
                               "crb0"], directory / "native.log")
            report = load_json(directory / "native" / "native.json") if status == 0 else None
            if not report or report.get("schema") != FIXTURE_SCHEMA or report.get("grant_id") != grant.grant_id:
                raise GrantError(f"the fixture adapter exited with status {status}: {last_line(directory / 'native.log')}")
            pdu, loop = report.get("pdu", {}), report.get("loopback", {})
            if (pdu.get("slot"), pdu.get("prb_start"), pdu.get("prb_count"), pdu.get("rnti")) \
                    != (grant.slot, grant.prb_start, grant.prb_count, grant.rnti):
                raise GrantError("the fixture adapter built another PDU than the member's")
            if not (loop.get("executed") and loop.get("tb_crc_ok") and loop.get("bytes_equal")
                    and loop.get("bytes_compared") == len(grant.tb)):
                raise GrantError("the transmit grid does not decode to its transport block in the adapter's own loopback")
            x = read_grid(directory / "native" / "x_native.c64",
                          grant.antenna_ports * grants.SYMBOLS_PER_SLOT * grant.grid_subcarriers)
            manifest = grants.export(grant, directory / "store", {"x": {"values": x, "provenance": {
                "reference": "pinned OCUDU transmit chain at the Sprint 1 native boundary, read back from the resource "
                             "grid", "dmrs_reference": "crb0", "declared_set": profile["profile_id"],
                "adapter_sha256": receipt["executables"]["grant_fixture"]["sha256"],
                "ocudu_build": receipt["ocudu_build"], "built_with_cuda": report.get("built_with_cuda"),
                "storage": report.get("grid", {}).get("storage")}}})
            stores.append(grants.open_store(directory / "store"))
            listed.append({"member_id": member.member_id, "grant_id": grant.grant_id, "slot": grant.slot,
                           "prb_start": grant.prb_start, "prb_count": grant.prb_count, "tbs_bytes": len(grant.tb),
                           "record_sha256": member.record_sha256, "tb_sha256": member.tb_sha256,
                           "x_sha256": manifest["files"]["x.npy"]["sha256"],
                           "store": str((directory / "store").relative_to(out))})
        except (GrantError, ContractError, OSError) as error:
            failed.append(f"{member.member_id}: {error}")
    distinct = len({item["x_sha256"] for item in listed})
    grader.check(name, "transmit grids", not failed and len(listed) == len(members) and distinct == len(members),
                 f"the fixture adapter of Sprint 2.1 generated {len(listed)} transmit grids, each decoded in its own "
                 f"loopback and bound by hash; {distinct} different grids (grant_set.json)" if not failed else
                 f"{len(failed)} of {len(members)} members have no transmit grid, first: {failed[0]}")
    # A grant outside the set, by the Python reference of the admission: blocks 0 to 24 of the first slot.
    fields = [(member.fields(), len(member.grant.tb)) for member in members]
    outside = dict(fields[0][0], prb_start=0, prb_count=25, contiguous=True, new_data=True, uci=False,
                   transform_precoding=False, frequency_hopping=False, tbs_bytes=fields[0][1])
    index, reason = dg.admit(fields, outside)
    grader.check(name, "outside the set", index is None and reason == "prb",
                 f"a grant of blocks 0 to 24 in slot {outside['slot']} is the grant of no member: {reason}")
    write_json(out / "grant_set.json", {"profile": profile["profile_id"], "cell": profile["cell"], "members": listed})
    return (members, stores) if not failed and len(stores) == len(members) else (members, None)


# ---------------------------------------------------------------- stimulus
def run_stimulus(grader, config, profile, receipt, members, stores, out):
    name = "stimulus"
    kinds = list(config["stimuli"])
    directory = out / "stimulus"
    plan = dg.stimulus_plan(f"s51-stimulus-{out.name}", directory, stores, kinds, profile["carrier"]["scs_khz"])
    replay.write_plan(plan, directory / "plan.json")
    (directory / "native").mkdir()
    tool = Path(receipt["executables"]["grid_apply"]["path"])
    status = run_tool([tool, "--plan", directory / "plan.json", "--output-dir", directory / "native"],
                      directory / "native.log")
    try:
        report = load_json(directory / "native" / "native.json") if status == 0 else None
    except (ContractError, OSError):
        report = None
    count = len(kinds) * len(members)
    if not report or report.get("totals", {}).get("opportunities") != count:
        grader.check(name, "channel application", False,
                     f"grid_apply exited with status {status}: {last_line(directory / 'native.log')}")
        return None
    rx, symbols, subcarriers = (profile["carrier"]["rx_ports"], grants.SYMBOLS_PER_SLOT,
                                grants.SUBCARRIERS_PER_RB * profile["carrier"]["grid_size_rb"])
    grids, sizes = {}, set()
    for kind in kinds:
        grids[kind] = []
        for member in members:
            path = directory / "native" / "ingress" / f"{dg.stimulus_index(kinds, kind, member.index, len(members)):04d}.c64"
            sizes.add(path.stat().st_size)
            grids[kind].append(replay.file_ref(path))
    grader.check(name, "channel application", sizes == {8 * rx * symbols * subcarriers}
                 and report["gain"]["value"] == 1.0 and report["totals"].get("model_mismatches") == 0,
                 f"the channel application of Sprint 2.3 wrote {count} grids, {len(kinds)} classes by {len(members)} "
                 f"members, [{rx}, {symbols}, {subcarriers}] complex64 each, with a grid gain of 1: "
                 + "; ".join(f"{kind}: {dg.STIMULI[kind]['what']}" for kind in kinds))
    # The class flat is the transmit grid itself on every receive port.
    equal = 0
    for member, store in zip(members, stores):
        x = struct.pack(f"<{2 * len(store.x)}f", *[part for value in store.x for part in (value.real, value.imag)])
        equal += Path(grids["flat"][member.index]["path"]).read_bytes() == x * rx if "flat" in grids else 0
    grader.check(name, "known payload", equal == len(members),
                 f"the grid of the class flat is the stored transmit grid on each of the {rx} receive ports for {equal} of "
                 f"{len(members)} members")
    failing = [kind for kind in kinds if dg.STIMULI[kind]["expect"] == "crc_fail"]
    differs = sum(grids[failing[0]][member.index]["sha256"] != grids["flat"][member.index]["sha256"] for member in members)
    grader.check(name, "CRC failure fixture", differs == len(members),
                 f"the class {failing[0]} is identified apart: {dg.STIMULI[failing[0]]['what']}; its grid differs from the "
                 f"known payload for {differs} of {len(members)} members")
    stimuli = [{"stimulus_id": kind, "kind": kind, "expect": dg.STIMULI[kind]["expect"], "grids": grids[kind]}
               for kind in kinds]
    write_json(out / "stimulus.json", {"classes": {kind: dg.STIMULI[kind] for kind in kinds}, "order": config["order"],
                                       "plan": "stimulus/plan.json", "stimuli": stimuli})
    return stimuli


# ---------------------------------------------------------------- one arm
def first_grants(arm, config):
    """The first offered grants of a launch, one line each: what the scheduler issued and how it ended."""
    rows = []
    for line, result in list(zip(arm.run.grants, arm.run.radio))[:FIRST_GRANTS]:
        allocation = line["allocation"]
        kind = "-" if line["admitted_ordinal"] is None else \
            config["order"][line["admitted_ordinal"] % len(config["order"])]
        took = f"{(result['t_complete_ns'] - result['t_deliver_ns']) / 1e6:.2f} ms" if result["completed"] else "-"
        rows.append(f"  {line['sequence']:4d}  {line['sfn']:4d}.{line['slot']:<2d}  blocks {allocation['prb_start']:3d} to "
                    f"{allocation['prb_start'] + allocation['prb_count'] - 1:3d}  {line['tbs_bytes']:5d} B  mask "
                    f"{line['dmrs']['symbol_mask']:5d}  {line['admission']}"
                    + (f" ({line['reason']})" if line["reason"] else "") + f"  {line['member_id'] or '-'}  {kind}  "
                    f"{result['outcome']}" + (f" ({result['reason']})" if result["reason"] else "")
                    + f"  {result['stage']}  {took}")
    return rows


def launch_record(out, arm, config):
    """Keep what a launch said and issued beside the grade: launch-<arm>.txt, of every launch.

    The directory of an arm is large and is often left out when a run is handed on. The start and
    the end of the log of the application, the end of what the DU printed and the first grants the
    scheduler issued are therefore written next to the grade. The start of the log holds what the
    test mode of the pin said of its UE. Returns the kept end of the DU's output.
    """
    said, logged = log_end(arm.directory / "du.log", LOG_END_LINES), log_lines(arm.directory / "gnb.log")
    text = [f"arm {arm.name}: exit status {arm.status}" + (", after the driver had to stop it" if arm.stopped else ""), ""]
    if len(logged) <= LOG_START_LINES + LOG_END_LINES:
        text += [f"The {len(logged)} line(s) of arms/{arm.name}/gnb.log, the log of the application:", *logged]
    else:
        text += [f"The first {LOG_START_LINES} of {len(logged)} lines of arms/{arm.name}/gnb.log, the log of the "
                 "application:", *logged[:LOG_START_LINES], "",
                 f"The last {LOG_END_LINES} lines of arms/{arm.name}/gnb.log:", *logged[-LOG_END_LINES:]]
    text += ["", f"The last {len(said)} line(s) of arms/{arm.name}/du.log, the output of du_gnb:", *said]
    if arm.run is not None:
        rows = first_grants(arm, config)
        text += ["", f"The first {len(rows)} of {len(arm.run.grants)} offered grants of arms/{arm.name}/du/grants.jsonl and "
                 "radio.jsonl: sequence, frame.slot, blocks, bytes, DM-RS mask, admission, member, class, terminal "
                 "state, stage reached, time from the grid to the result:", *rows]
    (out / f"launch-{arm.name}.txt").write_text("\n".join(text) + "\n", encoding="ascii")
    return said


def launch_notes(grader, arm, said):
    """Of a launch that did not end as declared: the last lines of the DU as notes of its case."""
    for line in said[-NOTE_END_LINES:]:
        grader.note(arm.name, f"du.log: {line}")
    grader.note(arm.name, f"the logs and the first grants of this launch are kept in launch-{arm.name}.txt")


def outside(run):
    """The grants of a run outside the declared set, by slot, blocks and reason: the most frequent first."""
    found = {}
    for line in run.grants:
        if line["admission"] == "no_stimulus":
            shape = (line["slot"], line["allocation"]["prb_start"], line["allocation"]["prb_count"], line["reason"])
            found[shape] = found.get(shape, 0) + 1
    return [f"{count} x slot {slot} blocks {start} to {start + blocks - 1} ({reason})"
            for (slot, start, blocks, reason), count in sorted(found.items(), key=lambda item: (-item[1], item[0]))]


class Arm:
    """One launch of the DU: its specification, its plan, its records and what was counted of them."""

    def __init__(self, spec, directory):
        self.spec, self.name, self.directory = spec, spec["arm"], directory
        self.plan = self.run = self.account = self.said = None
        self.status, self.stopped = None, False


def text_counts(counts):
    return ", ".join(f"{count} {name}" for name, count in counts.items() if count) or "none"


def run_arm(grader, config, profile, facts, members, stores, stimuli, out, spec):
    name = spec["arm"]
    arm = Arm(spec, out / "arms" / name)
    (arm.directory / "du").mkdir(parents=True)
    limits = dict(config["limits"], stop_after_grants=spec["stop_after_grants"])
    tap = dict(config["tap"], mode=spec["tap"])
    arm.plan = dg.du_plan(f"{out.name}-{name}", name, arm.directory / "du", profile, members,
                          [Path(store.directory).resolve() / "tb.bin" for store in stores], stimuli, config["order"],
                          limits, tap)
    write_json(arm.directory / "plan.json", arm.plan)
    (arm.directory / "gnb.yml").write_text(dg.arm_configuration(profile, spec["allocation"], arm.directory / "gnb.log",
                                                                config["time_scaling"]), encoding="ascii")
    arm.status, arm.stopped = launch(facts["path"], arm.directory / "gnb.yml", arm.directory / "plan.json", arm.directory,
                                     launch_seconds(config, spec))
    log_text = (arm.directory / "du.log").read_text(errors="replace")
    try:
        arm.said = dg.check_startup(profile, log_text)
        arm.run = dg.Run(arm.directory / "du")
    except DuGrantsError as error:
        grader.check(name, "launch", False, f"exit status {arm.status}: {error}; the log ends with: "
                                            f"{last_line(arm.directory / 'du.log')} (arms/{name}/du.log)")
        launch_notes(grader, arm, launch_record(out, arm, config))
        return arm
    report = arm.run.report
    said = launch_record(out, arm, config)
    grader.check(name, "launch", arm.status == 0 and not arm.stopped and report["closed"] is True
                 and arm.said["tap"] == spec["tap"] and report["run_id"] == arm.plan["run_id"],
                 f"du_gnb started as the split {arm.said['split']} with the ingress {arm.said['adapter']} at "
                 f"{arm.said['seam']}, tap {arm.said['tap']}, closed at its {spec['stop_after_grants']} declared grants and "
                 f"ended with status {arm.status}" if arm.status == 0 and not arm.stopped else
                 f"du_gnb ended with status {arm.status}" + (", after it had to be stopped" if arm.stopped else "")
                 + f"; the log ends with: {last_line(arm.directory / 'du.log')}")
    if arm.status != 0 or arm.stopped or report["closed"] is not True:
        launch_notes(grader, arm, said)

    # ---- The DU path: the three seams were entered, and the grants came from the scheduler's result.
    seams = {item["name"]: item for item in report["seams"]}
    wanted = ["scheduler", "receiver", "ingress"] + (["estimate_tap"] if spec["tap"] == "o3" else [])
    entered = all(seams.get(seam, {}).get("installed") and seams[seam]["calls"] > 0 for seam in wanted[:3]) \
        and all(seam in seams for seam in wanted)
    scheduler = report["scheduler"]
    # A grid of another size than the plan names is not written, and the adapter counts it.
    refused = seams.get("ingress_grid_refused", {}).get("calls", 0)
    # The scheduler of the pinned source never serves a UE whose configuration is confirmed before
    # its contention resolution is acknowledged, and the test mode confirms it in that order in
    # some launches and not in others. The DU is built with the correction, and says so.
    attach = seams.get(ATTACH_SEAM, {})
    corrected = attach.get("installed") is True
    grader.check(name, "scheduler path", entered and corrected and scheduler["results"] > 0 and scheduler["offered"] > 0
                 and report["ingress"]["adapter"] == profile["ingress"]["adapter"] and refused == 0,
                 "; ".join(f"{seam} at {seams[seam]['symbol']}: {seams[seam]['calls']} calls" for seam in wanted
                           if seam in seams)
                 + f"; the scheduler of the DU notified {scheduler['results']} uplink results, {scheduler['empty_results']} "
                 f"without a PUSCH, and {scheduler['offered']} grants came from them: this is the DU path"
                 + (f"; its scheduler holds the correction of the attach order, which acted {attach.get('calls', 0)} time(s)"
                    if corrected else
                    "; the scheduler of this binary does not hold the correction of the attach order "
                    "(native/ocudu_adapter/du/pin/): its test UE is served or never served, by the slot in which it is "
                    "created. Rebuild the DU: python scripts/native_du.py build")
                 + (f"; {refused} slots had a grid of another size than the plan names, and nothing was written into them"
                    if refused else ""))
    if corrected and attach.get("calls", 0):
        grader.note(name, f"the test mode confirmed the configuration of the test UE before its contention resolution was "
                          f"acknowledged, the order in which the scheduler of the pinned source serves a UE no more: the "
                          f"correction added the UE to its slices at that acknowledgement, {attach['calls']} time(s)")

    # ---- The account: every offered grant once, under one key.
    arm.account = dg.recount(arm.run, arm.plan, [len(member.grant.tb) for member in members])
    account = arm.account
    write_json(arm.directory / "account.json", account)
    grader.check(name, "accounting", not account["violations"] and account["offered"] == account["keys"]
                 and account["offered"] >= spec["stop_after_grants"],
                 f"grants.jsonl and radio.jsonl hold {account['offered']} offered grants, each exactly once under "
                 f"{account['keys']} different keys: {text_counts(account['admissions'])}; ended as "
                 f"{text_counts(account['outcomes'])}; counted again in Python with the counters of the report "
                 f"(arms/{name}/account.json)" if not account["violations"] else
                 f"{len(account['violations'])} violation(s), first: {account['violations'][0]}")
    if spec["sfn_wrap"]:
        grader.check(name, "frame wrap", account["sfn_wraps"] >= 1 and not account["violations"],
                     f"the run passed frame 1023 {account['sfn_wraps']} time(s) in {account['epochs']} epoch(s): the "
                     f"absolute slot went on counting, and {account['keys']} keys of {account['offered']} grants hold no "
                     "join collision")
    ledger = report["ledger"]
    grader.check(name, "no stale read", ledger["stale_reads"] == 0 and ledger["stale_completions"] == 0
                 and ledger["duplicate_completions"] == 0 and scheduler["overflow"] == 0,
                 f"{ledger['stale_reads']} stale reads, {ledger['stale_completions']} stale and "
                 f"{ledger['duplicate_completions']} duplicate results, {ledger['unknown_completions']} results of PDUs the "
                 f"ledger holds no grant of, {scheduler['overflow']} grants beyond the account, "
                 f"{scheduler['after_close']} issued behind the close")

    # ---- The admitted grants are the members of this arm's allocation, and each ends as its class says.
    of_arm = {member.member_id for member in members if member.allocation == spec["allocation"]}
    classes = account["classes"]
    others = sorted({item["member_id"] for item in classes} - of_arm)
    admitted = account["admissions"]["admitted"]
    grader.check(name, "admitted grants", admitted >= config["expect"]["min_admitted"] and not others,
                 f"{admitted} grants of the scheduler are members of the declared set, all of the allocation "
                 f"{spec['allocation']}: {len({item['member_id'] for item in classes})} of {len(of_arm)} members; "
                 f"{account['admissions']['no_stimulus']} grants outside the set ended as no_stimulus ("
                 f"{text_counts(account['reasons'])}"
                 + "".join(f"; {shape}" for shape in outside(arm.run)[:OUTSIDE_SHAPES])
                 + f") and {account['admissions']['late']} were offered too late (launch-{name}.txt)"
                 if admitted >= config["expect"]["min_admitted"] and not others else
                 f"{admitted} grants were admitted, {config['expect']['min_admitted']} are needed; the scheduler issued: "
                 + "; ".join(f"{item['grants']} x slot {item['slot']} blocks {item['prb_start']} to "
                             f"{item['prb_start'] + item['prb_count'] - 1}, {item['mcs_table']} index {item['mcs_index']}, "
                             f"{item['tbs_bytes']} bytes, symbols {item['symbol_start']}+{item['symbol_count']}, DM-RS mask "
                             f"{item['dmrs_symbol_mask']}" for item in account["shapes"][:6])
                 + f"; reasons: {text_counts(account['reasons'])} (arms/{name}/account.json lists every shape)")
    unseen = sorted(of_arm - {item["member_id"] for item in classes})
    if unseen:
        # A member is a grant the scheduler may issue. One it never issues is said, and judged nowhere.
        grader.note(name, f"the members {', '.join(unseen)} are declared and were not issued by the scheduler in this "
                          "launch")
    tail = account["offered"] - config["tail_grants"]
    wrong, open_tail = [], 0
    for line, result in zip(arm.run.grants, arm.run.radio):
        if line["admission"] != "admitted":
            continue
        kind = config["order"][line["admitted_ordinal"] % len(config["order"])]
        expected, outcome = dg.STIMULI[kind]["expect"], result["outcome"]
        if outcome in ("canceled", "missing") and result["reason"] in ("run_ended", "no_result") \
                and line["sequence"] >= tail:
            open_tail += 1  # the run closed before the slot of this grant came
        elif outcome != expected:
            wrong.append(f"grant {line['sequence']} of {line['member_id']} with the class {kind} ended as {outcome}"
                         + (f" ({result['reason']})" if result["reason"] else ""))
    decoded, failed = account["outcomes"]["decoded"], account["outcomes"]["crc_fail"]
    grader.check(name, "outcomes", not wrong and decoded > 0 and failed > 0,
                 f"{decoded} known payloads were decoded to the bytes of their transport blocks and {failed} grants of the "
                 f"CRC failure fixture failed their CRC; {open_tail} grants at the close of the run have no result"
                 if not wrong else f"{len(wrong)} admitted grants did not end as their class says, first: {wrong[0]}")
    return arm


# ---------------------------------------------------------------- tap off against tap on
def class_table(arm, config):
    """Per member and class of an arm: the outcomes, the CRC values and the DM-RS masks seen, and kept decodes."""
    table, kept = {}, {}
    for line, result in zip(arm.run.grants, arm.run.radio):
        if line["admission"] != "admitted" or not result["completed"]:
            continue
        kind = config["order"][line["admitted_ordinal"] % len(config["order"])]
        cell = table.setdefault((line["member_id"], kind), {"outcomes": set(), "crc": set(), "masks": set(), "equal": set()})
        cell["outcomes"].add(result["outcome"])
        cell["crc"].add(result["crc_ok"])
        cell["masks"].add(line["dmrs"]["symbol_mask"])
        cell["equal"].add(result["bytes_equal"])
        if result["kept"] is not None and line["member_id"] not in kept:
            kept[line["member_id"]] = hashlib.sha256(arm.run.decoded(result["kept"])).hexdigest()
    return table, kept


def run_tap(grader, config, members, arms):
    name = "tap"
    measured = {}
    by_id = {member.member_id: member for member in members}
    for allocation in sorted({arm.spec["allocation"] for arm in arms}):
        pair = {arm.spec["tap"]: arm for arm in arms if arm.spec["allocation"] == allocation}
        off, on = pair.get("none"), pair.get("o3")
        if off is None or on is None or off.run is None or on.run is None:
            grader.check(name, f"{allocation} arms", False, "one of the two arms of this allocation left no records")
            continue
        (table_off, kept_off), (table_on, kept_on) = class_table(off, config), class_table(on, config)
        common = sorted(set(table_off) & set(table_on))
        differing = [f"{member} {kind}" for member, kind in common
                     if table_off[(member, kind)] != table_on[(member, kind)]
                     or len(table_off[(member, kind)]["outcomes"]) != 1]
        masks = all(table[(member, kind)]["masks"] == {by_id[member].fields()["dmrs_symbol_mask"]}
                    for table in (table_off, table_on) for member, kind in table)
        grader.check(name, f"{allocation} grants", bool(common) and not differing and masks
                     and {member for member, _ in table_off} == {member for member, _ in table_on},
                     f"{len(common)} classes of member and stimulus were admitted and decoded in both arms "
                     f"({off.name}, {on.name}), each with one outcome, one true CRC and the DM-RS mask of its member in "
                     "both" if not differing and masks else
                     f"the two arms differ in {', '.join(differing[:4]) or 'a DM-RS mask'}")
        both = sorted(set(kept_off) & set(kept_on))
        equal = [member for member in both if kept_off[member] == kept_on[member] == by_id[member].tb_sha256]
        grader.check(name, f"{allocation} bytes", bool(both) and len(equal) == len(both)
                     and all(cell["equal"] == {True} for table in (table_off, table_on)
                             for (_, kind), cell in table.items() if dg.STIMULI[kind]["expect"] == "decoded"),
                     f"the decoded bytes of {len(equal)} of {len(both)} members that both arms kept are the same file in "
                     "both and have the SHA-256 of the original transport block; every other decode of a known payload "
                     "was compared with its block in the DU and is equal")
        crc = all(cell["crc"] == {dg.STIMULI[kind]["expect"] == "decoded"} for table in (table_off, table_on)
                  for (_, kind), cell in table.items())
        grader.check(name, f"{allocation} true CRC", crc,
                     "the CRC the receiver reported below the MAC is true for every known payload and false for every "
                     "grant of the CRC failure fixture, with the tap off and on")
        tapped, quiet = on.run.report["tap"], off.run.report["tap"]
        grader.check(name, f"{allocation} tap", quiet["mode"] == "none" and not off.run.estimates and tapped["mode"] == "o3"
                     and tapped["captured"] > 0 and tapped["kept"] == len(on.run.estimates) and tapped["failed"] == 0,
                     f"with the tap off no capture was opened and no estimate was written; with it on {tapped['expected']} "
                     f"decodes were expected, {tapped['captured']} estimates captured on the copy stream "
                     f"{tapped['copy_stream']}, {tapped['absent']} absent, {tapped['refused']} refused, {tapped['skipped']} "
                     f"skipped, {tapped['unexpected']} of PDUs nobody expected and never copied, {tapped['kept']} kept")
        measured[allocation] = {"off": off.name, "on": on.name, "classes": len(common), "kept_members": both,
                                "tap": tapped}
    return measured


# ---------------------------------------------------------------- parity
def run_parity(grader, config, profile, members, stimuli, arms, out):
    name = "parity"
    tolerances = load_json(ROOT / config["parity"])["tolerance"]
    rx, symbols, subcarriers = (profile["carrier"]["rx_ports"], grants.SYMBOLS_PER_SLOT,
                                grants.SUBCARRIERS_PER_RB * profile["carrier"]["grid_size_rb"])
    grids = {item["stimulus_id"]: item["grids"] for item in stimuli}
    cache, rows = {}, []
    for arm in arms:
        if arm.spec["tap"] != "o3" or arm.run is None:
            continue
        compared = {}
        for record in arm.run.estimates:
            line = arm.run.grants[record["sequence"]]
            kind = config["order"][line["admitted_ordinal"] % len(config["order"])]
            parity = dg.STIMULI[kind]["parity"]
            if parity is None:
                continue
            member = members[line["member"]]
            payload = (arm.run.directory / record["file"]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != record["sha256"] or record["key"] != line["key"]:
                raise DuGrantsError(f"the estimate {record['file']} of the arm {arm.name} is not the one its record names")
            if (kind, member.index) not in cache:
                source = pilots.Source(member.grant.source, list(member.grant.rx_ports))
                made = pilots.estimate(source, pilots.stored_grid(Path(grids[kind][member.index]["path"]).read_bytes(), rx,
                                                                  symbols, subcarriers))
                cache[(kind, member.index)] = (list(made.values), [source.rx_planes, len(source.symbols),
                                                                   len(source.subcarriers)], made.holes)
            o2_values, o2_shape, holes = cache[(kind, member.index)]
            estimates.check_tolerance(tolerances[parity], f"the tolerance {parity}")
            result = estimates.compare(reference.payload_values(payload), record["shape"], o2_values, o2_shape,
                                       tolerances[parity], smoothed=record["frequency_smoothing"])
            pilot = result["pilot_support"]
            rows.append({"arm": arm.name, "key": record["key"], "member_id": member.member_id, "stimulus": kind,
                         "class": parity, "passed": result["passed"] and holes == 0 and record["holes"] == 0,
                         "nmse": pilot["nmse"], "nmse_bound": result["nmse_bound"], "samples": pilot["samples"],
                         "numerator": pilot["numerator"], "denominator": pilot["denominator"],
                         "max_fp16_ulps": pilot["max_fp16_ulps"], "shape": record["shape"], "o3_sha256": record["sha256"],
                         "frequency_smoothing": record["frequency_smoothing"], "launch": record["launch"]})
            compared[parity] = compared.get(parity, 0) + 1
        for parity in ("flat", "varying", "noisy"):
            of_class = [row for row in rows if row["arm"] == arm.name and row["class"] == parity]
            worst = max((row["nmse"] for row in of_class), default=None)
            grader.check(name, f"{arm.name} {parity}", len(of_class) >= config["expect"]["min_estimates_per_class"]
                         and all(row["passed"] for row in of_class),
                         f"{len(of_class)} estimates of the receiver on live allocations of the arm {arm.name} against the "
                         f"matched estimator on the stored grid, class {parity}: "
                         f"{sum(row['passed'] for row in of_class)} within the declared tolerance, largest NMSE "
                         + (f"{worst:.3e}" if worst is not None else "none") + f", bound {tolerances[parity]['nmse']:g}"
                         + (f" or {tolerances[parity]['smoothing_fraction']:g} of the effect of smoothing"
                            if tolerances[parity]["smoothing_fraction"] is not None else ""))
    total = {key: sum(row[key] for row in rows) for key in ("numerator", "denominator", "samples")}
    write_json(out / "du_parity.json", {
        "schema": PARITY_SCHEMA, "run_id": out.name, "stage": reference.STAGE,
        "reference": "the matched estimator of ocudu_cuda_isac.sensing.native_estimate on the stage O2 that "
                     "ocudu_cuda_isac.sensing.pilot_ls computes from the stored grid of the same grant",
        "tolerance": {parity: tolerances[parity] for parity in ("flat", "varying", "noisy")},
        "tolerance_source": config["parity"], "passed": bool(rows) and all(row["passed"] for row in rows),
        "totals": dict(total, nmse=total["numerator"] / total["denominator"] if total["denominator"] else None),
        "rows": rows})
    return {"estimates": len(rows), "passed": sum(row["passed"] for row in rows)}


# ---------------------------------------------------------------- fallbacks
def run_fallbacks(grader, config, arms, out):
    name = "fallbacks"
    record = {}
    for arm in arms:
        if arm.run is None or arm.account is None:
            continue
        tap = arm.run.report["tap"]
        record[arm.name] = {"retransmissions": arm.account["fallbacks"]["retransmissions"],
                            "decodes_with_acceleration_timing": arm.account["fallbacks"]["resident_decodes"],
                            "decodes_without_acceleration_timing": arm.account["fallbacks"]["host_decodes"],
                            "estimates_absent": tap["absent"] if tap["mode"] == "o3" else None,
                            "no_stimulus_reasons": arm.account["reasons"]}
    write_json(out / "fallbacks.json", {
        "what": "HARQ retransmissions and decodes for which the resident path of the receiver reported no estimate, "
                "recorded apart: none of them is in a comparison of this run. A retransmission is a grant outside the "
                "declared set. A decode without an estimate, with the tap on, ran the host path.", "arms": record})
    retransmissions = sum(item["retransmissions"] for item in record.values())
    absent = sum(item["estimates_absent"] or 0 for item in record.values())
    grader.check(name, "recorded", len(record) == len(arms),
                 f"{retransmissions} retransmissions over {len(record)} arms, each listed as a grant outside the set; "
                 f"{absent} decodes with the tap on left no estimate of the resident path (fallbacks.json)")
    if retransmissions or absent:
        grader.note(name, "a fallback was seen. It is recorded and graded nowhere: see fallbacks.json")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for the run")
    parser.add_argument("--du-build", type=Path, help="DU build (default: the one the configuration names)")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.exit(2, f"du_grants: {args.output_dir} already exists. Evidence is never overwritten.\n")
    try:
        config = load_config(args.config)
        profile = dg.load_profile(ROOT / config["profile"])
        receipt = native_du.verified_receipt(args.du_build or ROOT / config["du_build"])
        dg.check_build(profile, receipt)
        for needed in native_du.EXECUTABLES:
            if needed not in receipt["executables"]:
                raise ConfigError(f"the DU build holds no {needed}. Rebuild it: python scripts/native_du.py build")
        unknown = sorted({arm["allocation"] for arm in config["arms"]}
                         - {item["name"] for item in profile["grant_set"]["allocations"]})
        if unknown:
            raise ConfigError(f"the arms name the allocation {unknown[0]}, which the profile does not declare")
    except (ConfigError, DuGrantsError, native_adapter.AdapterError) as error:
        parser.exit(2, f"du_grants: {error}\n")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    write_json(out / "du-receipt.json", receipt)
    write_json(out / "profile.json", profile)
    cases = FIXED_CASES + tuple(arm["arm"] for arm in config["arms"]) + CLOSING_CASES
    grader, measured, arms = Grade(), {}, []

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

    built = guarded("build", lambda: run_build(grader, config, profile, receipt, out))
    members, stores = guarded("grant_set", lambda: run_grant_set(grader, config, profile, receipt, out), (None, None))
    stimuli = guarded("stimulus", lambda: run_stimulus(grader, config, profile, receipt, members, stores, out)) \
        if stores else None
    if built and stores and stimuli:
        for spec in config["arms"]:
            arm = guarded(spec["arm"], lambda spec=spec: run_arm(grader, config, profile, built["facts"], members, stores,
                                                                 stimuli, out, spec))
            if arm is not None:
                arms.append(arm)
        measured["tap"] = guarded("tap", lambda: run_tap(grader, config, members, arms))
        measured["parity"] = guarded("parity", lambda: run_parity(grader, config, profile, members, stimuli, arms, out))
        measured["fallbacks"] = guarded("fallbacks", lambda: run_fallbacks(grader, config, arms, out))
    for case in cases:
        if not any(item["case"] == case for item in grader.results):
            grader.check(case, "prerequisite", False, "an earlier case left nothing to run this one on")

    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in cases if any(item["case"] == case for item in grader.results)
                    and all(item["passed"] for item in grader.results if item["case"] == case)]
    complete = not failed and len(passed_cases) == len(cases)
    grade = {
        "schema": GRADE_SCHEMA, "selector": "du_grants", "run_id": out.name, "cases": len(cases),
        "cases_passed": len(passed_cases), "cases_failed": len(cases) - len(passed_cases),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail", "hardware_gate": "closed" if complete else "open",
        "acceptance": "build accepted: latency is recorded and not graded",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    write_json(out / "grade.json", grade)
    write_json(out / "comparison.json", measured)
    write_json(out / "du_account.json", {
        "schema": dg.ACCOUNT_SCHEMA, "run_id": out.name,
        "arms": [dict(arm.account, tap=arm.spec["tap"], allocation=arm.spec["allocation"]) for arm in arms if arm.account]})
    lock = {item["name"]: item["commit"] for item in json.loads((ROOT / "ext/lock.json").read_text())["dependencies"]}
    write_json(out / "manifest.json", {
        "run_id": out.name, "selector": "du_grants",
        "purpose": "Sprint 5.1 integration: the DU of the pinned source scheduled PUSCH with no UE through its test mode, "
                   "the grant binding keyed every result to its grant, and the upper-PHY grid ingress gave every admitted "
                   "grant its stored grid, with the tap off and on",
        "command": shlex.join([sys.executable, *sys.argv]), "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "parent_commit": git_commit(), "locked_sources": lock,
        "inputs": {str(args.config): digest(args.config), config["profile"]: digest(ROOT / config["profile"]),
                   profile["grant_set"]["base_grant"]: digest(ROOT / profile["grant_set"]["base_grant"]),
                   config["parity"]: digest(ROOT / config["parity"])},
        "driver_sha256": digest(__file__), "reader_sha256": digest(ROOT / "src/ocudu_cuda_isac/episodes/du_grants.py"),
        "profile": {"profile_id": profile["profile_id"], "cell": profile["cell"], "split": profile["split"],
                    "binary": profile["binary"]["name"], "binary_sha256": receipt["executables"]["du_gnb"]["sha256"],
                    "ingress": profile["ingress"], "build_options": receipt["build_options"],
                    "timing_label": profile["timing_label"]},
        "axes": {"split": profile["split"], "receiver_stage": "o3_native_estimate", "ue_realization": "test mode of the "
                 "pin: one test UE, no UE and no core attached; the adapter supplies the channel",
                 "host_stack": "DeepSig-OCUDU with the patch series", "sensing_source": "pusch_dmrs",
                 "placement": "one host, one process", "transport": "none: the estimate is audited in the DU",
                 "export_path": "host copy from the device on the completion event of the copy"},
        "arms": [{"arm": arm.name, "allocation": arm.spec["allocation"], "tap": arm.spec["tap"], "status": arm.status,
                  "stopped_by_the_driver": arm.stopped, "directory": str(arm.directory.relative_to(out)),
                  "plan_sha256": digest(arm.directory / "plan.json"),
                  "configuration_sha256": digest(arm.directory / "gnb.yml")} for arm in arms],
        "environment": {key: os.environ[key] for key in ("VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES") if key in os.environ},
        "judgment": grade["judgment"], "reason": grade["reason"]})
    summary = (f"du_grants: {grade['cases_passed']} of {grade['cases']} cases passed, "
               f"{grade['checks_passed']} of {grade['checks']} checks")
    (out / "grade.txt").write_text("\n".join(grader.lines + [summary]) + "\n", encoding="ascii")
    print(summary)
    print(f"Run artifacts: {out}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
