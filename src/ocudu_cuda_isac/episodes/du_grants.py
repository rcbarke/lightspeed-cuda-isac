"""Live allocations of the DU, bound to received grids (Sprint 5.1, selector du_grants).

The DU of the pinned source schedules PUSCH with no UE and no core through its test mode. The
transmit grid of a grant must exist before its slot, so the grants that the scheduler may issue
are declared in a launch profile, a split-profile/v1 file of experiments/splits/. This module

  * reads and checks a launch profile: its binary, its split, its ingress adapter and the build
    options it requires, and compares it with the receipt of a DU build and with the line the
    binary prints at startup;
  * expands the declared grant set into pusch-grant/v1 records, one member per uplink slot,
    allocation, modulation and coding scheme and redundancy version;
  * describes the stimulus classes of a run, each a channel and a noise that the accepted channel
    application of Sprint 2.3 applies offline to the transmit grid of every member, and writes
    the plan of that application;
  * writes the du-plan/v1 file that du_gnb reads, and the gNB configuration of one arm;
  * holds a second implementation of what the native core decides (the absolute slot, the member
    a grant is the grant of or the reason it is none, the terminal state of a grant), reads
    grants.jsonl, radio.jsonl, du_run.json and estimates.jsonl back, and counts them again.

A grant outside the declared set ends as no_stimulus: it is listed, it is compared with no
transport block, and it is in no sensing denominator. Standard library only.
"""

import hashlib
import json
import math
from pathlib import Path
import re
import struct

from . import grant as grants
from . import grid_apply as replay
from . import schedule as schedules
from .grant import GrantError
from .grid_apply import GridApplyError
from ..replay import ContractError, load_json

PROFILE_SCHEMA = "split-profile/v1"
PLAN_SCHEMA = "du-plan/v1"
GRANT_SCHEMA = "du-grant/v1"
RADIO_SCHEMA = "du-radio/v1"
RUN_SCHEMA = "du-run/v1"
ESTIMATE_SCHEMA = "du-estimate/v1"
ACCOUNT_SCHEMA = "du-account/v1"
PLAN_VARIABLE = "ISAC_DU_PLAN"
# What each split needs: its ingress adapter, the seam it stands in, and the options of the
# build without which the binary cannot run it. This ticket builds the first row.
SPLITS = {
    "monolithic": {"adapter": "upper_phy_grid", "seam": "ru_uplink_symbols", "options": ()},
    "split_8": {"adapter": "split8_baseband", "seam": "zmq_radio", "options": ("ENABLE_ZEROMQ",)},
    "split_7_2": {"adapter": "ofh_uplane_iq", "seam": "ofh_receiver", "options": ()},
}
BUILT_SPLITS = ("monolithic",)
STARTUP = re.compile(r"^du_gnb: split (\S+), ingress (\S+) at (\S+), plan (\S+), arm (\S+), tap (\S+)$", re.M)
PROFILE_FIELDS = ("schema", "profile_id", "cell", "split", "binary", "ingress", "build_options", "timing_label", "carrier",
                  "grant_set", "configuration", "note")
OUTCOMES = ("decoded", "payload_mismatch", "crc_fail", "discarded", "no_stimulus", "late", "canceled", "missing")
ADMISSIONS = ("admitted", "no_stimulus", "late")
# The tests of a grant against a member, in the order of the native core.
REASONS = ("uci", "transform_precoding", "frequency_hopping", "not_contiguous", "layers", "retransmission", "rv", "cell",
           "rnti", "slot", "bwp", "symbols", "dmrs", "n_id", "mcs", "prb", "tbs")
SFN_PERIOD = 1024
# MAX_NOF_PRBS of the pin: the default of pusch.max_rb_size and of pusch.end_rb of its gNB.
PIN_MAX_BLOCKS = 275
# The logical channel identities of an uplink MAC PDU as the pin reads them (lib/mac/mac_ul/lcid_ul_sch.h):
# those of an SDU, the reserved ones, the control elements with a length field, and the bytes of
# every other control element. Identity 63 is padding and takes the rest of the PDU.
MAC_SDU_LCIDS = range(1, 33)
MAC_RESERVED_LCIDS = range(33, 52)
MAC_LENGTH_CES = (60, 62)
MAC_CE_BYTES = {0: 8, 52: 6, 57: 2, 58: 2, 59: 1, 61: 1}
MAC_PADDING = 63
MAC_MAX_SUBPDUS = 4096
MAC_SEED_TRIES = 256
MEMBER_FIELDS = ("member_id", "grant_id", "record_sha256", "cell", "rnti", "slot", "bwp_start", "bwp_size", "prb_start",
                 "prb_count", "symbol_start", "symbol_count", "mcs_table", "mcs_index", "rv", "layers", "dmrs_type",
                 "dmrs_symbol_mask", "dmrs_cdm_groups", "dmrs_scrambling_id", "n_scid", "n_id", "tb")
# The stimulus classes. Each is one channel and one noise, applied with a grid gain of one. A class
# with a parity names the tolerance of configs/integration/native_estimate.json its estimates are
# compared under. "expect" is the terminal state of a grant that is given the class.
STIMULI = {
    "flat": {"expect": "decoded", "parity": "flat", "taps": ((1.0, 0.0),), "noise_power": 0.0,
             "what": "H = 1 on every receive port and no noise: the known payload at high SNR"},
    "varying": {"expect": "decoded", "parity": "varying", "taps": ((1.0, 0.0), (0.5, 100e-9)), "noise_power": 0.0,
                "what": "two paths, the second at half the amplitude and 100 ns, a phase per receive port, no noise"},
    "noisy": {"expect": "decoded", "parity": "noisy", "taps": ((1.0, 0.0), (0.5, 100e-9)), "noise_power": 0.003,
              "what": "the two paths with noise 25 dB under a unit transmit power"},
    "crc_failure": {"expect": "crc_fail", "parity": None, "taps": ((1.0, 0.0),), "noise_power": 100.0,
                    "what": "H = 1 under noise 20 dB above a unit transmit power: the CRC failure fixture"},
}


class DuGrantsError(ValueError):
    """A profile, a plan or a record of a run is refused. The message says why."""


# ---------------------------------------------------------------- profile
def _keys(value, fields, name):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise DuGrantsError(f"{name} requires exactly {', '.join(fields)}")
    return value


def check_profile(profile):
    """Validate one split-profile/v1 object and return it.

    A profile names its binary, its split, its ingress adapter and the build options it requires.
    The adapter and the options must be those of the split, the grant set must be legal, and the
    PUSCH limits of its gNB configuration must be ones under which the scheduler of the pin issues
    every allocation of the set (check_issued).
    """
    _keys(profile, PROFILE_FIELDS, "a launch profile")
    if profile["schema"] != PROFILE_SCHEMA:
        raise DuGrantsError(f"unsupported profile schema {profile['schema']!r}")
    for key in ("profile_id", "cell", "timing_label"):
        if not isinstance(profile[key], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", profile[key]):
            raise DuGrantsError(f"{key} must be a name of letters, digits, dot, underscore and hyphen")
    split = profile["split"]
    if split not in SPLITS:
        raise DuGrantsError(f"split must be one of {', '.join(SPLITS)}, not {split!r}")
    binary = _keys(profile["binary"], ("name", "application", "build"), "binary")
    for key, value in binary.items():
        if not isinstance(value, str) or not value:
            raise DuGrantsError(f"binary.{key} must be a nonempty string")
    ingress = _keys(profile["ingress"], ("adapter", "seam", "store"), "ingress")
    wanted = SPLITS[split]
    if ingress["adapter"] != wanted["adapter"] or ingress["seam"] != wanted["seam"]:
        raise DuGrantsError(f"the split {split} is fed by the ingress adapter {wanted['adapter']} at {wanted['seam']}, and "
                            f"the profile names {ingress['adapter']} at {ingress['seam']}")
    if ingress["store"] != replay.INGRESS_SCHEMA:
        raise DuGrantsError(f"ingress.store must be {replay.INGRESS_SCHEMA}: every adapter reads the same store")
    options = profile["build_options"]
    if not isinstance(options, dict) or not options or any(type(value) is not bool for value in options.values()):
        raise DuGrantsError("build_options maps each required option of the build to true or false")
    for option in wanted["options"]:
        if options.get(option) is not True:
            raise DuGrantsError(f"a profile of the split {split} requires the build option {option}")
    carrier = _keys(profile["carrier"], ("scs_khz", "grid_size_rb", "bandwidth_mhz", "rx_ports", "uplink_slots",
                                         "slots_per_frame"), "carrier")
    if carrier["slots_per_frame"] != 10 * carrier["scs_khz"] // 15:
        raise DuGrantsError("carrier.slots_per_frame is ten times the subcarrier spacing over 15 kHz")
    uplink = carrier["uplink_slots"]
    if not isinstance(uplink, list) or not uplink or sorted(set(uplink)) != uplink \
            or any(type(slot) is not int or not 0 <= slot < carrier["slots_per_frame"] for slot in uplink):
        raise DuGrantsError("carrier.uplink_slots lists the uplink slots of a frame in ascending order")
    grant_set = _keys(profile["grant_set"], ("base_grant", "slots", "allocations", "mcs", "rv"), "grant_set")
    slots = grant_set["slots"]
    if not isinstance(slots, list) or not slots or sorted(set(slots)) != slots:
        raise DuGrantsError("grant_set.slots lists slot indexes of the frame once each, in ascending order")
    for slot in grant_set["slots"]:
        if slot not in uplink:
            raise DuGrantsError(f"grant_set.slots names slot {slot}, which is no uplink slot of the carrier")
    names = []
    if not isinstance(grant_set["allocations"], list) or not grant_set["allocations"]:
        raise DuGrantsError("grant_set.allocations lists at least one allocation")
    for allocation in grant_set["allocations"]:
        _keys(allocation, ("name", "prb_start", "prb_count"), "an allocation")
        if not isinstance(allocation["name"], str) or not re.fullmatch(r"[a-z][a-z0-9]{0,15}", allocation["name"]):
            raise DuGrantsError("an allocation is named by 1 to 16 lowercase letters and digits")
        names.append(allocation["name"])
    if len(set(names)) != len(names):
        raise DuGrantsError("an allocation name is used twice")
    if not isinstance(grant_set["mcs"], list) or len(grant_set["mcs"]) != 1:
        raise DuGrantsError("grant_set.mcs lists exactly one modulation and coding scheme: the DU is configured with one")
    _keys(grant_set["mcs"][0], ("table", "index"), "grant_set.mcs[0]")
    if grant_set["rv"] != [0]:
        raise DuGrantsError("grant_set.rv is [0]: a retransmission is a grant outside the set")
    if not isinstance(profile["configuration"], dict) or not isinstance(profile["configuration"].get("cell_cfg"), dict):
        raise DuGrantsError("configuration holds the gNB configuration of the profile, with its cell_cfg")
    for allocation in grant_set["allocations"]:
        # An allocation that is no legal grant of the carrier is refused by expand(), with the name of its member.
        start, count = allocation["prb_start"], allocation["prb_count"]
        if type(start) is int and type(count) is int and 0 <= start and 0 < count \
                and type(carrier["grid_size_rb"]) is int and start + count <= carrier["grid_size_rb"]:
            check_issued(profile, allocation, profile["configuration"]["cell_cfg"].get("pusch", {}))
    return profile


def check_issued(profile, allocation, pusch):
    """Refuse a PUSCH configuration with which the scheduler of the pin would not issue an allocation.

    pusch is the block cell_cfg.pusch of a gNB configuration. The region of the launch of the
    allocation is put over it, as arm_configuration does, and scheduled_blocks says what the
    scheduler of the pin makes of the result for a UE with a full buffer.
    """
    start, count = allocation["prb_start"], allocation["prb_count"]
    if type(start) is not int or type(count) is not int or start < 0 or count < 1:
        raise DuGrantsError(f"the allocation {allocation['name']} names its first block and its number of blocks")
    if not isinstance(pusch, dict):
        raise DuGrantsError("cell_cfg.pusch of the configuration is a block of keys")
    issued = scheduled_blocks(dict(pusch, start_rb=start, end_rb=start + count), profile["carrier"]["grid_size_rb"])
    if issued != (start, count):
        raise DuGrantsError(
            f"with the PUSCH limits of the profile the scheduler of the pin would not issue the allocation "
            f"{allocation['name']}, blocks {start} to {start + count - 1}: it would issue "
            + ("no grant at all. min_rb_size and max_rb_size are a half-open interval there, [min, max), which is cut "
               "with [0, blocks of the region) and must not be empty: leave both out, or keep min below max and below "
               "the blocks of the allocation" if issued is None else f"{issued[1]} blocks from block {issued[0]}"))


def load_profile(path):
    try:
        return check_profile(load_json(Path(path)))
    except (ContractError, OSError) as error:
        raise DuGrantsError(f"cannot read the launch profile {path}: {error}") from None


def check_build(profile, receipt):
    """Compare a profile with the receipt of a DU build. Returns the facts both agree on.

    A build that lacks an option the profile requires is rejected with the option's name, and so is
    a build of another binary, another split or another ingress adapter.
    """
    check_profile(profile)
    built = receipt.get("build_options") if isinstance(receipt, dict) else None
    if not isinstance(built, dict):
        raise DuGrantsError("the receipt of the DU build names no build options")
    for option, required in sorted(profile["build_options"].items()):
        if required and built.get(option) is not True:
            raise DuGrantsError(f"the profile {profile['profile_id']} requires the build option {option}, and the build "
                                f"{receipt.get('du_build')} was made without it")
    if receipt.get("binary") != profile["binary"]["name"] or profile["binary"]["name"] not in receipt.get("executables", {}):
        raise DuGrantsError(f"the profile names the binary {profile['binary']['name']}, and the build holds "
                            f"{receipt.get('binary')}")
    if receipt.get("split") != profile["split"]:
        raise DuGrantsError(f"the profile names the split {profile['split']}, and the build is of the split "
                            f"{receipt.get('split')}")
    ingress = receipt.get("ingress") or {}
    if (ingress.get("adapter"), ingress.get("seam")) != (profile["ingress"]["adapter"], profile["ingress"]["seam"]):
        raise DuGrantsError(f"the profile names the ingress adapter {profile['ingress']['adapter']}, and the build holds "
                            f"{ingress.get('adapter')}")
    entry = receipt["executables"][profile["binary"]["name"]]
    return {"binary": profile["binary"]["name"], "path": entry["path"], "sha256": entry["sha256"],
            "split": profile["split"], "ingress": dict(ingress), "build_options": dict(built)}


def startup(log_text):
    """What the binary said of itself when it started with a plan, or None."""
    match = STARTUP.search(log_text or "")
    if not match:
        return None
    return dict(zip(("split", "adapter", "seam", "run_id", "arm", "tap"), match.groups()))


def check_startup(profile, log_text):
    """A profile whose split differs from the split named in the binary's startup log fails."""
    said = startup(log_text)
    if said is None:
        raise DuGrantsError("the binary printed no startup line of a run with a plan: it is not known which split ran")
    if said["split"] != profile["split"]:
        raise DuGrantsError(f"the profile names the split {profile['split']}, and the binary started as the split "
                            f"{said['split']}")
    if said["adapter"] != profile["ingress"]["adapter"] or said["seam"] != profile["ingress"]["seam"]:
        raise DuGrantsError(f"the profile names the ingress adapter {profile['ingress']['adapter']} at "
                            f"{profile['ingress']['seam']}, and the binary started with {said['adapter']} at {said['seam']}")
    return said


# ---------------------------------------------------------------- declared grant set
class Member:
    """One member of the declared set: its place in the set, its grant record and the validated grant."""

    def __init__(self, index, member_id, allocation, record, grant):
        self.index, self.member_id, self.allocation, self.record, self.grant = index, member_id, allocation, record, grant
        self.record_sha256 = schedules.record_sha256(grant.record())
        self.tb_sha256 = hashlib.sha256(grant.tb).hexdigest()

    def fields(self, tb_path=None):
        """The member as a du-plan/v1 file names it. tb_path is the file of its transport block."""
        grant = self.grant
        return {"member_id": self.member_id, "grant_id": grant.grant_id, "record_sha256": self.record_sha256, "cell": 0,
                "rnti": grant.rnti, "slot": grant.slot, "bwp_start": grant.bwp_start_rb, "bwp_size": grant.bwp_size_rb,
                "prb_start": grant.prb_start, "prb_count": grant.prb_count, "symbol_start": grant.symbol_start,
                "symbol_count": grant.symbol_count, "mcs_table": grant.mcs_table, "mcs_index": grant.mcs_index, "rv": 0,
                "layers": grant.layers, "dmrs_type": grant.dmrs["config_type"],
                "dmrs_symbol_mask": sum(1 << symbol for symbol in grant.dmrs["symbols"]),
                "dmrs_cdm_groups": grant.dmrs["cdm_groups_without_data"],
                "dmrs_scrambling_id": grant.dmrs["scrambling_id"], "n_scid": grant.dmrs["n_scid"], "n_id": grant.n_id,
                "tb": {"path": str(tb_path) if tb_path is not None else "", "sha256": self.tb_sha256}}


def mac_reading(tb):
    """What the MAC of the pin makes of a transport block that its PHY decoded for an existing UE.

    A known payload that decodes is handed to the MAC of the DU like any uplink PDU: the test mode
    of the pin forces the CRC towards the MAC and lets the decoded bytes through. This is
    mac_ul_sch_pdu::unpack of the pin (lib/mac/mac_ul/mac_ul_sch_pdu.cpp), byte for byte: a PDU
    with one malformed subPDU is discarded whole, and one of more subPDUs than the MAC holds is
    read up to that number. Returns the string "discarded", or the list of (logical channel
    identity, payload bytes) of its subPDUs.
    """
    found, at = [], 0
    while at < len(tb) and len(found) < MAC_MAX_SUBPDUS:
        long_length, lcid, left = bool(tb[at] & 0x40), tb[at] & 0x3F, len(tb) - at
        if lcid in MAC_RESERVED_LCIDS:
            return "discarded"
        if lcid in MAC_SDU_LCIDS or lcid in MAC_LENGTH_CES:
            head = 3 if long_length else 2
            if left < head:
                return "discarded"
            length = (tb[at + 1] << 8 | tb[at + 2]) if long_length else tb[at + 1]
            if left < head + length:
                return "discarded"
        elif lcid == MAC_PADDING:
            head, length = 1, left - 1
        else:
            head, length = 1, MAC_CE_BYTES.get(lcid, 0)
            if left < head + length:
                return "discarded"
        found.append((lcid, length))
        at += head + length
    return found


def mac_takes_nothing(tb):
    """Whether the MAC of the pin takes nothing from a decoded transport block: discarded, or padding alone.

    Any other reading reaches the L2 of the DU: an SDU goes to the RLC of a signalling bearer, a
    buffer status report and a power headroom report go to the scheduler, which sizes the grants
    that follow from them. A known payload must be none of those.
    """
    reading = mac_reading(tb)
    return reading == "discarded" or all(lcid == MAC_PADDING for lcid, _ in reading)


def scheduled_blocks(pusch, bwp_blocks):
    """The blocks of a new uplink grant of a UE with a full buffer, as the scheduler of the pin derives them.

    pusch holds the keys start_rb, end_rb, min_rb_size and max_rb_size of the gNB configuration of
    the pin, each optional. Returns (first block, number of blocks), or None where the scheduler
    issues no grant at all.

    This is get_ul_sched_context of lib/scheduler/ue_scheduling/grant_params_selector.cpp. Both
    pairs are half-open intervals there. [start_rb, end_rb) is the region. [min_rb_size,
    max_rb_size) is cut with [0, blocks of the region), and where that is empty the function
    returns without a grant and without a line of log: equal values of min_rb_size and
    max_rb_size are such a case, although the validation of the application accepts them. The
    largest number of blocks a grant may take is the upper end of the cut, inclusive, and a UE
    with a full buffer takes it, from the first free block of the region.
    """
    try:
        low, high = int(pusch.get("min_rb_size", 1)), int(pusch.get("max_rb_size", PIN_MAX_BLOCKS))
        start, end = int(pusch.get("start_rb", 0)), min(int(pusch.get("end_rb", PIN_MAX_BLOCKS)), int(bwp_blocks))
    except (TypeError, ValueError, AttributeError):
        raise DuGrantsError("the limits of a PUSCH configuration are whole numbers") from None
    if not 0 <= start < end or not 0 <= low <= high:
        return None
    region = end - start
    # interval<unsigned>{low, high} & {0, PIN_MAX_BLOCKS}, then & {0, region}: operator& of the pin
    # gives an empty interval where the two do not overlap, and the two ends are cut otherwise.
    if not (low < PIN_MAX_BLOCKS and 0 < high):
        return None
    high = min(high, PIN_MAX_BLOCKS)
    if not (low < region and 0 < high):
        return None
    high = min(high, region)
    if low == high:
        return None
    return start, high


def expand(profile, base_record):
    """The members of the declared set, in the order slot, allocation: one grant record each.

    Every member is the base grant with its own slot, allocation and modulation and coding scheme,
    and a transport block of the size that allocation carries, generated from the member's name.
    The block is one the MAC of the DU takes nothing from (mac_takes_nothing): where the block of
    the member's name is not, the name is tried with a counter until one is.
    """
    check_profile(profile)
    grant_set, members = profile["grant_set"], []
    mcs = grant_set["mcs"][0]
    if base_record.get("carrier", {}).get("scs_khz") != profile["carrier"]["scs_khz"] \
            or base_record["carrier"].get("grid_size_rb") != profile["carrier"]["grid_size_rb"] \
            or len(base_record.get("rx_ports", [])) != profile["carrier"]["rx_ports"]:
        raise DuGrantsError("the base grant is of another carrier than the profile states")
    for slot in grant_set["slots"]:
        for allocation in grant_set["allocations"]:
            member_id = f"{allocation['name']}-s{slot:02d}"
            record = json.loads(json.dumps(base_record))
            record["grant_id"] = f"du-{profile['cell'].replace('_', '-')}-{member_id}"
            record["slot"] = {"sfn": 0, "slot": slot}
            record["allocation"] = dict(record["allocation"], prb_start=allocation["prb_start"],
                                        prb_count=allocation["prb_count"])
            record["mcs"] = {"table": mcs["table"], "index": mcs["index"]}
            record["codeword"] = {"rv": 0, "new_data": True}
            try:
                bits, rate = grants.MCS[mcs["table"]][mcs["index"]]
                dmrs = record["dmrs"]
                size = grants.transport_block_size(allocation["prb_count"], record["allocation"]["symbol_count"],
                                                   6 * dmrs["cdm_groups_without_data"] * len(dmrs["symbols"]), bits, rate,
                                                   record["layers"])
                if size % 8:
                    raise DuGrantsError(f"the member {member_id} carries {size} bits, no whole number of bytes")
                for attempt in range(MAC_SEED_TRIES):
                    seed = record["grant_id"] if attempt == 0 else f"{record['grant_id']}#{attempt}"
                    record["tb"] = {"generator": grants.TB_GENERATOR, "seed": seed, "bytes": size // 8}
                    grant = grants.build(record)
                    if mac_takes_nothing(grant.tb):
                        break
                else:
                    raise DuGrantsError(f"no transport block of the member {member_id} is one the MAC of the DU takes "
                                        "nothing from")
                members.append(Member(len(members), member_id, allocation["name"], record, grant))
            except (GrantError, KeyError, IndexError, TypeError) as error:
                raise DuGrantsError(f"the member {member_id} of the declared set is no legal grant: {error}") from None
    return members


def descriptor_of(line):
    """The scheduling descriptor of one du-grant/v1 line, with the names of a member's fields."""
    return {"cell": line["cell"], "rnti": line["rnti"], "slot": line["slot"], "bwp_start": line["bwp"]["start_rb"],
            "bwp_size": line["bwp"]["size_rb"], "prb_start": line["allocation"]["prb_start"],
            "prb_count": line["allocation"]["prb_count"], "contiguous": line["allocation"]["contiguous"],
            "symbol_start": line["allocation"]["symbol_start"], "symbol_count": line["allocation"]["symbol_count"],
            "mcs_table": line["mcs"]["table"], "mcs_index": line["mcs"]["index"], "rv": line["rv"],
            "new_data": line["new_data"], "layers": line["layers"], "dmrs_type": line["dmrs"]["config_type"],
            "dmrs_symbol_mask": line["dmrs"]["symbol_mask"], "dmrs_cdm_groups": line["dmrs"]["cdm_groups_without_data"],
            "dmrs_scrambling_id": line["dmrs"]["scrambling_id"], "n_scid": line["dmrs"]["n_scid"], "n_id": line["n_id"],
            "tbs_bytes": line["tbs_bytes"], "uci": line["uci"], "transform_precoding": line["transform_precoding"],
            "frequency_hopping": line["frequency_hopping"]}


def _tests(member, found, tb_bytes):
    """Whether each test of REASONS passes, in order."""
    return (not found["uci"], not found["transform_precoding"], not found["frequency_hopping"], found["contiguous"],
            found["layers"] == member["layers"], found["new_data"], found["rv"] == member["rv"],
            found["cell"] == member["cell"], found["rnti"] == member["rnti"], found["slot"] == member["slot"],
            (found["bwp_start"], found["bwp_size"]) == (member["bwp_start"], member["bwp_size"]),
            (found["symbol_start"], found["symbol_count"]) == (member["symbol_start"], member["symbol_count"]),
            (found["dmrs_type"], found["dmrs_symbol_mask"], found["dmrs_cdm_groups"], found["dmrs_scrambling_id"],
             found["n_scid"]) == (member["dmrs_type"], member["dmrs_symbol_mask"], member["dmrs_cdm_groups"],
                                  member["dmrs_scrambling_id"], member["n_scid"]),
            found["n_id"] == member["n_id"],
            (found["mcs_table"], found["mcs_index"]) == (member["mcs_table"], member["mcs_index"]),
            (found["prb_start"], found["prb_count"]) == (member["prb_start"], member["prb_count"]),
            found["tbs_bytes"] == tb_bytes)


def admit(members, found):
    """The member a descriptor is the grant of, as (index, None), or (None, reason).

    members is a list of (fields, transport block size in bytes). The reason is the first difference
    from the member that agrees with the descriptor longest, as in the native core.
    """
    if not members:
        return None, "empty_set"
    best = (-1, None)
    for index, (fields, tb_bytes) in enumerate(members):
        tests = _tests(fields, found, tb_bytes)
        if all(tests):
            return index, None
        first = tests.index(False)
        if first > best[0]:
            best = (first, REASONS[first])
    return None, best[1]


def slots_per_frame(numerology):
    return 10 << numerology


class SlotClock:
    """Slots counted from the first one of an epoch: SFN and slot without the wrap at frame 1023."""

    def __init__(self, numerology):
        self.per_frame = slots_per_frame(numerology)
        self.period = self.per_frame * SFN_PERIOD
        self.newest = None
        self.wraps = 0

    def locate(self, sfn, slot):
        """The absolute slot of (sfn, slot): the one nearest to the newest slot seen."""
        count = sfn * self.per_frame + slot
        if self.newest is None:
            return count
        base = self.newest - self.newest % self.period
        return min((base + offset + count for offset in (-self.period, 0, self.period) if base + offset + count >= 0),
                   key=lambda value: abs(value - self.newest))

    def advance(self, sfn, slot):
        found = self.locate(sfn, slot)
        if self.newest is None or found > self.newest:
            if self.newest is not None and found // self.period > self.newest // self.period:
                self.wraps += 1
            self.newest = found
        return found


def classify(discarded, crc_ok, bytes_equal):
    """The terminal state of an admitted grant that was dispatched and has its result."""
    if discarded:
        return "discarded"
    if not crc_ok:
        return "crc_fail"
    return "decoded" if bytes_equal else "payload_mismatch"


# ---------------------------------------------------------------- stimulus
def _stream(seed, count):
    """count uniform values in [-1, 1), from SHA-256 of 'seed:counter' blocks."""
    values, block = [], 0
    while len(values) < count:
        digest = hashlib.sha256(f"{seed}:{block}".encode("ascii")).digest()
        values.extend(word / 32768.0 - 1.0 for word in struct.unpack("<16H", digest))
        block += 1
    return values[:count]


def channel(kind, rx_ports, symbols, subcarriers, scs_khz):
    """H of one stimulus class as a flat list [1, rx_port, 1, symbol, subcarrier]: constant in time."""
    taps = STIMULI[kind]["taps"]
    spacing, centre, values = scs_khz * 1000.0, subcarriers // 2, []
    for port in range(rx_ports):
        row = []
        for k in range(subcarriers):
            value = 0j
            for number, (amplitude, delay) in enumerate(taps):
                # A phase per path and receive port, so that no two ports see one channel.
                phase = 0.0 if len(taps) == 1 else 2 * math.pi * ((port * (2 * number + 1)) % 8) / 8
                value += amplitude * complex(math.cos(phase - 2 * math.pi * (k - centre) * spacing * delay),
                                             math.sin(phase - 2 * math.pi * (k - centre) * spacing * delay))
            row.append(value)
        for _ in range(symbols):
            values.extend(row)
    return values


def noise(kind, seed, rx_ports, symbols, subcarriers):
    """W of one stimulus class as a flat list [1, rx_port, symbol, subcarrier]: uniform parts of the stated power."""
    power, count = STIMULI[kind]["noise_power"], rx_ports * symbols * subcarriers
    if power == 0:
        return [0j] * count
    amplitude = math.sqrt(1.5 * power)  # each part is uniform in [-a, a): the power of both is 2 a^2 / 3
    parts = _stream(f"{seed}:{kind}", 2 * count)
    return [complex(amplitude * parts[2 * n], amplitude * parts[2 * n + 1]) for n in range(count)]


def stimulus_plan(run_id, directory, stores, kinds, scs_khz):
    """Write the channel and noise arrays of the stimulus classes and return the plan of their application.

    stores holds the verified store entry of every member, in the order of the set. The plan is a
    grid-apply-plan/v1 fixture plan: every class is one realization, applied to every member with a
    grid gain of one. The opportunity of class c and member m has the sequence c * members + m, so
    the grid of (class, member) is ingress/<sequence>.c64 of the output.
    """
    if not stores or not kinds or len(set(kinds)) != len(kinds) or any(kind not in STIMULI for kind in kinds):
        raise DuGrantsError(f"the stimulus classes are named once each, from {', '.join(STIMULI)}")
    first = stores[0].grant
    rx, symbols, subcarriers = len(first.rx_ports), grants.SYMBOLS_PER_SLOT, first.grid_subcarriers
    directory = Path(directory)
    (directory / "arrays").mkdir(parents=True)
    try:
        grant_list = [replay.grant_from_store(store) for store in stores]
        sources, opportunities = [], []
        for kind in kinds:
            sources.append({"realization_id": kind,
                            "h": replay.write_complex(directory / "arrays" / f"h_{kind}.npy", (1, rx, 1, symbols, subcarriers),
                                                      channel(kind, rx, symbols, subcarriers, scs_khz)),
                            "w": replay.write_complex(directory / "arrays" / f"w_{kind}.npy", (1, rx, symbols, subcarriers),
                                                      noise(kind, run_id, rx, symbols, subcarriers))})
            for item in grant_list:
                opportunities.append({"opportunity_id": f"{kind}.{len(opportunities):04d}", "realization_id": kind,
                                      "index": 0, "grant_id": item["grant_id"], "sfn": 0, "slot": item["slot"]})
        return replay.fixture_plan(run_id, (rx, 1, symbols, subcarriers), 1.0,
                                   "stimulus of the declared grant set of a DU: fixtures without an episode entry",
                                   grant_list, sources, opportunities)
    except (GridApplyError, GrantError) as error:
        raise DuGrantsError(f"the stimulus of the declared set cannot be planned: {error}") from None


def stimulus_index(kinds, kind, member_index, members):
    """The sequence of the grid of (class, member) in the output of the channel application."""
    return kinds.index(kind) * members + member_index


# ---------------------------------------------------------------- plan of a run and configuration of an arm
def du_plan(run_id, arm, output_dir, profile, members, tb_paths, stimuli, order, limits, tap):
    """The du-plan/v1 object of one run of the DU.

    stimuli is a list of {"stimulus_id", "kind", "expect", "grids": [file reference per member]}.
    """
    if any(name not in [item["stimulus_id"] for item in stimuli] for name in order) or not order:
        raise DuGrantsError("the order names stimulus entries of the plan, at least one")
    for item in stimuli:
        if len(item["grids"]) != len(members):
            raise DuGrantsError(f"the stimulus entry {item['stimulus_id']} holds {len(item['grids'])} grids for "
                                f"{len(members)} members: every member has one grid of every entry")
    _keys(limits, ("max_grants", "stop_after_grants", "window_slots", "completion_slots", "keep_blocks"), "limits")
    _keys(tap, ("mode", "copy_stream", "timeout_us", "keep"), "tap")
    if tap["mode"] not in ("none", "o3"):
        raise DuGrantsError("tap.mode is none or o3")
    carrier = profile["carrier"]
    return {"schema": PLAN_SCHEMA, "run_id": run_id, "arm": arm, "output_dir": str(output_dir),
            "cell": {"cells": 1, "numerology": {15: 0, 30: 1, 60: 2, 120: 3}[carrier["scs_khz"]],
                     "rx_ports": carrier["rx_ports"], "symbols": grants.SYMBOLS_PER_SLOT,
                     "subcarriers": grants.SUBCARRIERS_PER_RB * carrier["grid_size_rb"]},
            "limits": dict(limits),
            "members": [member.fields(path) for member, path in zip(members, tb_paths)],
            "stimuli": [dict(item) for item in stimuli], "order": list(order), "tap": dict(tap)}


def _scalar(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if not isinstance(value, str) or not value.isascii() or "\n" in value or '"' in value or "\\" in value:
        raise DuGrantsError(f"{value!r} cannot be written into the gNB configuration")
    return f'"{value}"'


def yaml_text(tree, indent=0):
    """A nested object of scalars and lists of scalars as the YAML the gNB reads."""
    lines = []
    for key, value in tree.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise DuGrantsError(f"{key!r} is no key of a gNB configuration")
        if isinstance(value, dict):
            if not value:
                raise DuGrantsError(f"the section {key} of the gNB configuration is empty")
            lines.append(" " * indent + f"{key}:")
            lines.append(yaml_text(value, indent + 2))
        elif isinstance(value, list):
            lines.append(" " * indent + f"{key}: [" + ", ".join(_scalar(item) for item in value) + "]")
        else:
            lines.append(" " * indent + f"{key}: {_scalar(value)}")
    return "\n".join(lines)


def merged(tree, override):
    """tree with the values of override, section by section. Neither argument is changed."""
    result = json.loads(json.dumps(tree))
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merged(result[key], value)
        else:
            result[key] = json.loads(json.dumps(value))
    return result


def arm_configuration(profile, allocation_name, log_path, time_scaling=1.0):
    """The gNB configuration of one arm: the profile's, with the allocation the scheduler is held to.

    The scheduler is left to schedule. It is given one modulation and coding scheme and a region of
    exactly the blocks of the allocation, so that the grants it issues are members of the set.
    The number of blocks is left to the region: min_rb_size and max_rb_size are not written. They
    are a half-open interval in the scheduler of the pin, so two equal values, which read as "this
    many blocks", leave it no grant it may issue (scheduled_blocks). The configuration is refused
    here where the scheduler of the pin would not give a UE with a full buffer the allocation.
    """
    check_profile(profile)
    allocation = next((item for item in profile["grant_set"]["allocations"] if item["name"] == allocation_name), None)
    if allocation is None:
        raise DuGrantsError(f"the profile declares no allocation {allocation_name!r}")
    mcs = profile["grant_set"]["mcs"][0]
    if type(time_scaling) not in (int, float) or not time_scaling > 0:
        raise DuGrantsError("time_scaling is a positive number")
    override = {"cell_cfg": {"pusch": {"mcs_table": mcs["table"], "min_ue_mcs": mcs["index"], "max_ue_mcs": mcs["index"],
                                       "start_rb": allocation["prb_start"],
                                       "end_rb": allocation["prb_start"] + allocation["prb_count"]}},
                "ru_dummy": {"dl_processing_delay": 1, "time_scaling": float(time_scaling)},
                "log": {"filename": str(log_path)}}
    configuration = merged(profile["configuration"], override)
    check_issued(profile, allocation, configuration["cell_cfg"]["pusch"])
    return ("# Written by ocudu_cuda_isac.episodes.du_grants for the arm of one run. Do not edit.\n"
            + yaml_text(configuration) + "\n")


# ---------------------------------------------------------------- records of a run
def read_lines(path, schema):
    """The records of a JSON-lines file of one schema, in order."""
    records = []
    try:
        text = Path(path).read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        raise DuGrantsError(f"cannot read {path}: {error}") from None
    for number, line in enumerate(text.splitlines()):
        try:
            record = json.loads(line)
        except ValueError:
            raise DuGrantsError(f"{path}: line {number + 1} is no JSON object") from None
        if not isinstance(record, dict) or record.get("schema") != schema:
            raise DuGrantsError(f"{path}: line {number + 1} is no {schema} record")
        records.append(record)
    return records


class Run:
    """The records one run of the DU left: its report, its grants, their radio results and its estimates."""

    def __init__(self, directory):
        self.directory = Path(directory)
        try:
            self.report = load_json(self.directory / "du_run.json")  # a Path
        except (ContractError, OSError) as error:
            raise DuGrantsError(f"{self.directory} holds no report of a run: {error}") from None
        if not isinstance(self.report, dict) or self.report.get("schema") != RUN_SCHEMA:
            raise DuGrantsError(f"{self.directory / 'du_run.json'} is no {RUN_SCHEMA} report")
        self.grants = read_lines(self.directory / "grants.jsonl", GRANT_SCHEMA)
        self.radio = read_lines(self.directory / "radio.jsonl", RADIO_SCHEMA)
        estimates = self.directory / "estimates.jsonl"
        self.estimates = read_lines(estimates, ESTIMATE_SCHEMA) if estimates.is_file() else []

    def decoded(self, kept):
        """The bytes of one kept decode, by the number its radio record names."""
        return (self.directory / "decoded" / f"{kept:04d}.bin").read_bytes()


def account(lines, radio, plan, tb_bytes):
    """Count the lines of grants.jsonl and radio.jsonl again, without the native core: a du-account/v1 object.

    plan names the members, the stimulus entries and their order as a du-plan/v1 object does, and
    tb_bytes is the size of the transport block of every member, in order. The account names every
    violation it finds in "violations". An empty list means: every offered grant has exactly one
    line in each file under one key that no other grant has, its absolute slot is the one its frame
    and slot give in its epoch, its admission is the one the declared set gives, its stimulus is the
    one the order gives, and its terminal state follows from its result.
    """
    violations = []

    def violation(text):
        if len(violations) < 50:
            violations.append(text)

    if len(tb_bytes) != len(plan["members"]):
        raise DuGrantsError("one transport block size is needed for every member of the plan")
    members = list(zip(plan["members"], tb_bytes))
    order, stimuli = plan["order"], {item["stimulus_id"]: item for item in plan["stimuli"]}
    if len(lines) != len(radio):
        violation(f"grants.jsonl holds {len(lines)} lines and radio.jsonl {len(radio)}")
    keys, clocks, admitted, wraps = {}, {}, 0, 0
    outcomes = {name: 0 for name in OUTCOMES}
    admissions = {name: 0 for name in ADMISSIONS}
    by_class, reasons, shapes, fallbacks = {}, {}, {}, {"retransmissions": 0, "host_decodes": 0, "resident_decodes": 0}
    for sequence, (line, result) in enumerate(zip(lines, radio)):
        key = line["key"]
        if line["sequence"] != sequence or result["sequence"] != sequence or result["key"] != key:
            violation(f"line {sequence}: the two files do not hold one grant under one key at this place")
        if key in keys:
            violation(f"line {sequence}: the key {key} is the key of line {keys[key]} too: a join collision")
        keys[key] = sequence
        epoch = line["epoch"]
        clock = clocks.setdefault(epoch, SlotClock(line["numerology"]))
        before = clock.wraps
        absolute = clock.advance(line["sfn"], line["slot"])
        wraps += clock.wraps - before
        if absolute != line["absolute_slot"]:
            violation(f"line {sequence}: frame {line['sfn']} slot {line['slot']} is the absolute slot {absolute} of its "
                      f"epoch, and the line names {line['absolute_slot']}")
        if key != f"du.{epoch}.{line['absolute_slot']}.{line['cell']}.{line['rnti']}":
            violation(f"line {sequence}: the key {key} is not made of its epoch, absolute slot, cell and UE")
        index, reason = admit(members, descriptor_of(line))
        shape = (line["slot"], line["allocation"]["prb_start"], line["allocation"]["prb_count"], line["mcs"]["table"],
                 line["mcs"]["index"], line["tbs_bytes"], line["allocation"]["symbol_start"],
                 line["allocation"]["symbol_count"], line["dmrs"]["symbol_mask"], line["rv"], line["new_data"], line["uci"])
        shapes[shape] = shapes.get(shape, 0) + 1
        if not line["new_data"] or line["nof_retxs"]:
            fallbacks["retransmissions"] += 1
        admission = line["admission"]
        admissions[admission] = admissions.get(admission, 0) + 1
        outcome = result["outcome"]
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if admission == "late":
            # The grid of its slot was handed over before the grant was offered. Whether that was so
            # is a fact of the run that the lines alone do not show, so it is counted and not judged.
            if outcome != "late" or line["admitted_ordinal"] is not None or result["kept"] is not None:
                violation(f"line {sequence}: a grant that was offered too late ends as {outcome}")
            continue
        if index is None:
            reasons[reason] = reasons.get(reason, 0) + 1
            if admission != "no_stimulus" or line["reason"] != reason or line["member"] is not None \
                    or outcome != "no_stimulus":
                violation(f"line {sequence}: a grant outside the declared set ({reason}) is listed as {admission} "
                          f"({line['reason']}) and ends as {outcome}")
            if result["bytes_equal"] or result["kept"] is not None:
                violation(f"line {sequence}: a grant without a stimulus was compared with a transport block")
            continue
        if admission != "admitted" or line["member"] != index or line["member_id"] != members[index][0]["member_id"]:
            violation(f"line {sequence}: the grant of the member {members[index][0]['member_id']} is listed as {admission} "
                      f"of the member {line['member_id']}")
            continue
        if line["admitted_ordinal"] != admitted:
            violation(f"line {sequence}: it is admitted grant {admitted} and names {line['admitted_ordinal']}")
        wanted = order[admitted % len(order)]
        admitted += 1
        if line["stimulus"] != list(stimuli).index(wanted):
            violation(f"line {sequence}: the order gives it the stimulus {wanted}, and it names entry {line['stimulus']}")
        if result["completed"]:
            fallbacks["resident_decodes" if result["resident"] else "host_decodes"] += 1
        if outcome in ("decoded", "payload_mismatch", "crc_fail", "discarded"):
            if not (result["completed"] and result["stage"] == "dispatched"):
                violation(f"line {sequence}: it ends as {outcome} without a dispatch and a result")
            elif classify(outcome == "discarded", result["crc_ok"], result["bytes_equal"]) != outcome:
                violation(f"line {sequence}: CRC {result['crc_ok']} and equal bytes {result['bytes_equal']} do not end as "
                          f"{outcome}")
            if outcome == "decoded" and result["bytes"] != members[index][1]:
                violation(f"line {sequence}: it decoded {result['bytes']} bytes of a block of {members[index][1]}")
        elif outcome not in ("canceled", "missing"):
            violation(f"line {sequence}: an admitted grant ends as {outcome}")
        cell = by_class.setdefault((members[index][0]["member_id"], wanted), {name: 0 for name in OUTCOMES})
        cell[outcome] += 1
    if sum(outcomes.values()) != len(lines):
        violation("a grant has a state that is no terminal state")
    return {"schema": ACCOUNT_SCHEMA, "offered": len(lines),
            "keys": len(keys), "epochs": len(clocks), "sfn_wraps": wraps, "admissions": admissions, "outcomes": outcomes,
            "reasons": dict(sorted(reasons.items())), "fallbacks": fallbacks,
            "classes": [{"member_id": member, "stimulus": kind, "outcomes": {name: count for name, count in cell.items()
                                                                           if count}}
                        for (member, kind), cell in sorted(by_class.items())],
            "shapes": [dict(zip(("slot", "prb_start", "prb_count", "mcs_table", "mcs_index", "tbs_bytes", "symbol_start",
                                 "symbol_count", "dmrs_symbol_mask", "rv", "new_data", "uci"), shape), grants=count)
                       for shape, count in sorted(shapes.items(), key=lambda item: (-item[1], str(item[0])))],
            "violations": violations}


def recount(run, plan, tb_bytes):
    """The account of a run, compared with the counters of its report. See account()."""
    found = account(run.grants, run.radio, plan, tb_bytes)
    report, violations = run.report, found["violations"]
    counted, ledger, scheduler = report.get("outcomes", {}), report.get("ledger", {}), report.get("scheduler", {})
    for name in OUTCOMES:
        if counted.get(name, 0) != found["outcomes"][name]:
            violations.append(f"the report counts {counted.get(name, 0)} grants as {name}, and radio.jsonl holds "
                              f"{found['outcomes'][name]}")
    if ledger.get("lines") != found["offered"] or scheduler.get("offered") != found["offered"]:
        violations.append(f"the report counts {scheduler.get('offered')} offered grants on {ledger.get('lines')} lines, and "
                          f"grants.jsonl holds {found['offered']}")
    if ledger.get("admitted") != found["admissions"]["admitted"]:
        violations.append(f"the report counts {ledger.get('admitted')} admitted grants, and grants.jsonl holds "
                          f"{found['admissions']['admitted']}")
    if found["epochs"] == 1 and scheduler.get("sfn_wraps") != found["sfn_wraps"]:
        violations.append(f"the report counts {scheduler.get('sfn_wraps')} wraps of the frame number, and the lines pass "
                          f"{found['sfn_wraps']}")
    return dict(found, run_id=report.get("run_id"), arm=report.get("arm"))
