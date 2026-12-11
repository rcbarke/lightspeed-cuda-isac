"""Sensing source srs: the sounding reference signal of one occasion (TS 38.211 6.4.1.4).

Workshop step I-07, a lean pass of Sprint 6.9 (selector channel_sources). Standard library only.

An SRS occasion is one resource of an SRS configuration in one slot: a low-PAPR sequence of TS
38.211 5.2.2 on a comb of one or more symbols. This module states what the pinned receiver
derives of a configuration, in lib/ran/srs/srs_information.cpp of the pin, and writes it again
in Python, so that the grid a fixture writes with the generator of the pin is compared with a
second implementation, pilot for pilot:

  information   the length, the group and the number of the sequence, the cyclic shift of a port
                and the first subcarrier of the comb
  sequence      r(n) of TS 38.211 5.2.2.1 for a length of 36 or more: a Zadoff-Chu sequence of
                the largest prime below the length, extended cyclically, times the cyclic shift
  build         the sensing-source/v1 record of an occasion, as the observer reads every source
  facts         the band, the nominal resolution and the ambiguities of an entry
  baseline_refusal   why an entry is no input of the unmodified baseline, or None

An entry has the shape of the default entry of a cell profile (ocudu_cuda_isac.episodes.cell).
Every entry that the tables hold is accepted as an entry. Two things are refused further on and
never here: an entry that the estimator of the pin does not execute (it asserts that neither the
band nor the sequence hops) builds no record, and an entry that departs from the default is no
input of the baseline.

The module registers itself on import. The registry of the package is a file of the
demonstration and is not edited: a consumer of the source imports this module.

    from ocudu_cuda_isac.sensing.sources import srs
"""

import hashlib
from math import cos, pi, sin
import struct

from . import SCHEMA, SourceError, names, register, validate
from .pusch_dmrs import SYMBOLS_PER_SLOT, TC_PER_SECOND, symbol_times

NAME = "srs"
SUBCARRIERS_PER_RB = 12
SPEED_OF_LIGHT_M_S = 299_792_458.0
GROUPS = 30            # sequence groups u of TS 38.211 5.2.2
MIN_ZC_LENGTH = 36     # below it a sequence is read from a table of phases, which no SRS of a comb of 2 or 4 needs
HOPPING = ("neither", "group_hopping", "sequence_hopping")
CONFIGURATION = ("nof_antenna_ports", "nof_symbols", "start_symbol", "configuration_index", "sequence_id",
                 "bandwidth_index", "comb_size", "comb_offset", "cyclic_shift", "freq_position", "freq_shift",
                 "freq_hopping", "hopping", "periodicity")
# TS 38.211 Table 6.4.1.4.3-1 as the pin holds it in lib/ran/srs/srs_bandwidth_configuration.cpp:
# for each B_SRS the pair (m_SRS, N) of every C_SRS.
BANDWIDTH = (
    # B_SRS 0: (m_SRS, N)
    ((4, 1), (8, 1), (12, 1), (16, 1), (16, 1), (20, 1), (24, 1), (24, 1), (28, 1), (32, 1), (36, 1), (40, 1),
     (48, 1), (48, 1), (52, 1), (56, 1), (60, 1), (64, 1), (72, 1), (72, 1), (76, 1), (80, 1), (88, 1),
     (96, 1), (96, 1), (104, 1), (112, 1), (120, 1), (120, 1), (120, 1), (128, 1), (128, 1), (128, 1),
     (132, 1), (136, 1), (144, 1), (144, 1), (144, 1), (144, 1), (152, 1), (160, 1), (160, 1), (160, 1),
     (168, 1), (176, 1), (184, 1), (192, 1), (192, 1), (192, 1), (192, 1), (208, 1), (216, 1), (224, 1),
     (240, 1), (240, 1), (240, 1), (240, 1), (256, 1), (256, 1), (256, 1), (264, 1), (272, 1), (272, 1),
     (272, 1)),
    # B_SRS 1: (m_SRS, N)
    ((4, 1), (4, 2), (4, 3), (4, 4), (8, 2), (4, 5), (4, 6), (12, 2), (4, 7), (16, 2), (12, 3), (20, 2),
     (16, 3), (24, 2), (4, 13), (28, 2), (20, 3), (32, 2), (24, 3), (36, 2), (4, 19), (40, 2), (44, 2),
     (32, 3), (48, 2), (52, 2), (56, 2), (60, 2), (40, 3), (24, 5), (64, 2), (64, 2), (16, 8), (44, 3),
     (68, 2), (72, 2), (48, 3), (48, 3), (16, 9), (76, 2), (80, 2), (80, 2), (32, 5), (84, 2), (88, 2),
     (92, 2), (96, 2), (96, 2), (64, 3), (24, 8), (104, 2), (108, 2), (112, 2), (120, 2), (80, 3), (48, 5),
     (24, 10), (128, 2), (128, 2), (16, 16), (132, 2), (136, 2), (68, 4), (16, 17)),
    # B_SRS 2: (m_SRS, N)
    ((4, 1), (4, 1), (4, 1), (4, 1), (4, 2), (4, 1), (4, 1), (4, 3), (4, 1), (8, 2), (4, 3), (4, 5), (8, 2),
     (12, 2), (4, 1), (4, 7), (4, 5), (16, 2), (12, 2), (12, 3), (4, 1), (20, 2), (4, 11), (16, 2), (24, 2),
     (4, 13), (28, 2), (20, 3), (8, 5), (12, 2), (32, 2), (16, 4), (8, 2), (4, 11), (4, 17), (36, 2), (24, 2),
     (16, 3), (8, 2), (4, 19), (40, 2), (20, 4), (16, 2), (28, 3), (44, 2), (4, 23), (48, 2), (24, 4), (16, 4),
     (8, 3), (52, 2), (36, 3), (56, 2), (60, 2), (20, 4), (16, 3), (12, 2), (64, 2), (32, 4), (8, 2), (44, 3),
     (68, 2), (4, 17), (8, 2)),
    # B_SRS 3: (m_SRS, N)
    ((4, 1), (4, 1), (4, 1), (4, 1), (4, 1), (4, 1), (4, 1), (4, 1), (4, 1), (4, 2), (4, 1), (4, 1), (4, 2),
     (4, 3), (4, 1), (4, 1), (4, 1), (4, 4), (4, 3), (4, 3), (4, 1), (4, 5), (4, 1), (4, 4), (4, 6), (4, 1),
     (4, 7), (4, 5), (4, 2), (4, 3), (4, 8), (4, 4), (4, 2), (4, 1), (4, 1), (4, 9), (12, 2), (4, 4), (4, 2),
     (4, 1), (4, 10), (4, 5), (4, 4), (4, 7), (4, 11), (4, 1), (4, 12), (4, 6), (4, 4), (4, 2), (4, 13),
     (4, 9), (4, 14), (4, 15), (4, 5), (8, 2), (4, 3), (4, 16), (4, 8), (4, 2), (4, 11), (4, 17), (4, 1),
     (4, 2)),
)


class EntryError(SourceError):
    """An SRS entry violates TS 38.211 6.4.1.4 or the tables of the pin."""


class NotExecuted(SourceError):
    """The entry is accepted, and the estimator of the pin does not execute it. The message says why."""


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise EntryError(f"{name} must be an integer from {low} to {high}")
    return value


def is_prime(number):
    if number < 2:
        return False
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            return False
        divisor += 1
    return True


def zadoff_chu_length(length):
    """N_ZC of a sequence of this length: the largest prime below it (TS 38.211 5.2.2.1)."""
    _integer(length, "the length of a sequence", MIN_ZC_LENGTH, 1 << 16)
    return next(number for number in range(length - 1, 1, -1) if is_prime(number))


def _single(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def zadoff_chu_root(group, number, zc_length):
    """q of TS 38.211 5.2.2.1, in the single-precision arithmetic of the pin's generator."""
    q_hat = _single(_single(_single(float(zc_length)) * (group + 1)) / 31)
    if int(_single(2 * q_hat)) % 2 == 0:
        return int(_single(q_hat + 0.5 + number))
    return int(_single(q_hat + 0.5 - number))


def sequence(group, number, cyclic_shift, cyclic_shift_max, length):
    """r(n) for n = 0 ... length - 1 as complex values of unit magnitude.

    r(n) = exp(j alpha n) exp(-j pi q m (m + 1) / N_ZC) with m = n mod N_ZC and
    alpha = 2 pi cyclic_shift / cyclic_shift_max. The pin reads both factors from tables of single
    precision, so its values equal these within the rounding of a float and not bit for bit.
    """
    _integer(group, "the sequence group", 0, GROUPS - 1)
    _integer(number, "the sequence number", 0, 1)
    _integer(cyclic_shift_max, "the number of cyclic shifts", 1, 12)
    _integer(cyclic_shift, "the cyclic shift", 0, cyclic_shift_max - 1)
    zc_length = zadoff_chu_length(length)
    root = zadoff_chu_root(group, number, zc_length)
    made = []
    for n in range(length):
        m = n % zc_length
        # Both arguments are reduced as integers first, so that no large angle is rounded.
        base = -pi * ((root * m * (m + 1)) % (2 * zc_length)) / zc_length
        shift = 2.0 * pi * ((cyclic_shift * n) % cyclic_shift_max) / cyclic_shift_max
        made.append(complex(cos(base + shift), sin(base + shift)))
    return made


def check_configuration(configuration):
    """The fields of an SRS resource as the pin's srs_resource_configuration holds them. Returns it."""
    if not isinstance(configuration, dict) or set(configuration) != set(CONFIGURATION):
        raise EntryError(f"an SRS configuration requires exactly {', '.join(CONFIGURATION)}")
    made = configuration
    if made["nof_antenna_ports"] not in (1, 2, 4):
        raise EntryError("an SRS resource has one, two or four antenna ports")
    if made["nof_symbols"] not in (1, 2, 4):
        raise EntryError("an SRS resource has one, two or four symbols")
    start = _integer(made["start_symbol"], "the start symbol", 0, SYMBOLS_PER_SLOT - 1)
    if start + made["nof_symbols"] > SYMBOLS_PER_SLOT:
        raise EntryError("the symbols of an SRS resource leave the slot")
    _integer(made["configuration_index"], "C_SRS", 0, 63)
    _integer(made["sequence_id"], "the sequence identity", 0, 1023)
    _integer(made["bandwidth_index"], "B_SRS", 0, 3)
    comb = made["comb_size"]
    if comb not in (2, 4):
        raise EntryError("the comb of an SRS resource is 2 or 4")
    _integer(made["comb_offset"], "the comb offset", 0, comb - 1)
    _integer(made["cyclic_shift"], "the cyclic shift", 0, 7 if comb == 2 else 11)
    _integer(made["freq_position"], "n_RRC", 0, 67)
    _integer(made["freq_shift"], "n_shift", 0, 268)
    _integer(made["freq_hopping"], "b_hop", 0, 3)
    if made["hopping"] not in HOPPING:
        raise EntryError(f"the hopping of the sequence is one of {', '.join(HOPPING)}")
    periodicity = made["periodicity"]
    if not isinstance(periodicity, dict) or set(periodicity) != {"slots", "offset"}:
        raise EntryError("the periodicity of an SRS resource holds slots and offset")
    slots = _integer(periodicity["slots"], "the periodicity", 1, 2560)
    _integer(periodicity["offset"], "the offset of the periodicity", 0, slots - 1)
    return made


def hops(configuration):
    """Which hopping an entry uses, as a list of words. Empty for the entries that the pin executes."""
    made = check_configuration(configuration)
    found = []
    if made["freq_hopping"] < made["bandwidth_index"]:
        found.append("frequency hopping (b_hop below B_SRS)")
    if made["hopping"] != "neither":
        found.append(made["hopping"].replace("_", " "))
    return found


def information(configuration, port=0):
    """What the pin derives of a resource for one antenna port: get_srs_information of the pin, value for value.

    An entry that hops is refused with NotExecuted: the function of the pin asserts both.
    """
    made = check_configuration(configuration)
    ports = made["nof_antenna_ports"]
    _integer(port, "the antenna port", 0, ports - 1)
    found = hops(made)
    if found:
        raise NotExecuted("the estimator of the pin executes no entry with " + " and ".join(found)
                          + ": get_srs_information asserts that neither the band nor the sequence hops")
    comb = made["comb_size"]
    blocks = BANDWIDTH[made["bandwidth_index"]][made["configuration_index"]][0]
    length = blocks * SUBCARRIERS_PER_RB // comb
    shifts = 12 if comb == 4 else 8
    shift = (made["cyclic_shift"] + (shifts * port) // ports) % shifts
    offset = made["comb_offset"]
    if shifts // 2 <= made["cyclic_shift"] < shifts and ports == 4 and port in (1, 3):
        offset = (offset + comb // 2) % comb
    first = made["freq_shift"] * SUBCARRIERS_PER_RB + offset
    for index in range(made["bandwidth_index"] + 1):
        m_srs, count = BANDWIDTH[index][made["configuration_index"]]
        first += comb * (m_srs * SUBCARRIERS_PER_RB // comb) * (((4 * made["freq_position"]) // m_srs) % count)
    return {"sequence_length": length, "sequence_group": made["sequence_id"] % GROUPS, "sequence_number": 0,
            "n_cs": shift, "n_cs_max": shifts, "mapping_initial_subcarrier": first, "comb_size": comb,
            "sounding_blocks": blocks, "zadoff_chu_length": zadoff_chu_length(length)}


def baseline_refusal(entry):
    """Why an entry cannot be the input of the unmodified baseline, or None where it can.

    The rule of ocudu_cuda_isac.episodes.cell.srs_baseline_refusal, word for word: the baseline
    reads one port and one symbol per occasion, the full sounding band from the first block, no
    hopping and one occasion per TDD period.
    """
    made = check_configuration(entry["configuration"])
    if made["bandwidth_index"] != 0:
        return f"B_SRS is {made['bandwidth_index']}: the baseline reads the full sounding band, B_SRS 0"
    if made["freq_hopping"] < made["bandwidth_index"]:
        return "the entry hops in frequency"
    if made["hopping"] != "neither":
        return f"the entry uses {made['hopping']} hopping of its sequence"
    if made["nof_antenna_ports"] != 1 or made["nof_symbols"] != 1:
        return "the baseline reads one port and one symbol per occasion"
    if made["freq_position"] != 0 or made["freq_shift"] != 0 or entry["band"]["start_rb"] != 0:
        return "the band does not start at the first block of the grid"
    if made["periodicity"]["slots"] != entry["period_slots"] or len(entry["segments"]) != 1 \
            or len(entry["segments"][0]["symbols"]) != 1:
        return "the entry has another number of occasions in a TDD period than one"
    return None


def baseline_input(entry):
    """The entry itself where the unmodified baseline can read it. Refused with the reason where it cannot."""
    reason = baseline_refusal(entry)
    if reason is not None:
        raise SourceError(f"the entry is accepted as an entry and refused as the input of the baseline: {reason}")
    return entry


def check_entry(entry, grid_size_rb, tdd_period_slots):
    """Accept one SRS entry of a cell: its configuration, its band inside the grid and its cadence.

    Returns the list of the occasions of one period of the entry, as (slot, [symbols]). An entry
    that hops, that sounds a part of the band or that has two occasions in a period is accepted.
    """
    if not isinstance(entry, dict) or not {"slot", "period_slots", "band", "segments", "configuration"} <= set(entry):
        raise EntryError("an SRS entry holds slot, period_slots, band, segments and configuration")
    made = check_configuration(entry["configuration"])
    _integer(grid_size_rb, "the grid in blocks", 1, 275)
    period = _integer(entry["period_slots"], "the period of the entry", 1, 10240)
    if period % _integer(tdd_period_slots, "the TDD period", 1, 160):
        raise EntryError("the period of an SRS entry is a multiple of the TDD period")
    band = entry["band"]
    if not isinstance(band, dict) or set(band) != {"start_rb", "blocks"}:
        raise EntryError("the band of an SRS entry holds start_rb and blocks")
    start = _integer(band["start_rb"], "the first block of the band", 0, 274)
    blocks = _integer(band["blocks"], "the blocks of the band", 4, 272)
    sounded = BANDWIDTH[made["bandwidth_index"]][made["configuration_index"]][0]
    whole = BANDWIDTH[0][made["configuration_index"]][0]
    if blocks not in (sounded, whole) or start < made["freq_shift"] or start + blocks > grid_size_rb \
            or made["freq_shift"] + whole > grid_size_rb:
        raise EntryError(f"C_SRS {made['configuration_index']} with B_SRS {made['bandwidth_index']} sounds {sounded} of "
                         f"{whole} blocks from block {made['freq_shift']}, and the entry names {blocks} blocks from "
                         f"block {start} of a grid of {grid_size_rb}")
    segments = entry["segments"]
    if not isinstance(segments, list) or not segments:
        raise EntryError("an SRS entry lists the segments of its comb")
    occasions = []
    for segment in segments:
        if not isinstance(segment, dict) or not {"symbols", "first_subcarrier", "count", "step"} <= set(segment):
            raise EntryError("a segment holds symbols, first_subcarrier, count and step")
        if segment["step"] != made["comb_size"]:
            raise EntryError("the step of a segment is the comb of the configuration")
        occasions.append((entry["slot"], list(segment["symbols"])))
    per_period = len(segments) * (period // made["periodicity"]["slots"] if period % made["periodicity"]["slots"] == 0
                                  else 1)
    return {"occasions": occasions, "occasions_per_period": per_period, "hops": hops(made),
            "baseline_refusal": baseline_refusal(entry)}


def mask(configuration, port=0):
    """The elements of one occasion as [symbol, subcarrier] in carrier coordinates, by symbol and then subcarrier."""
    made = check_configuration(configuration)
    info = information(made, port)
    return [[symbol, info["mapping_initial_subcarrier"] + info["comb_size"] * index]
            for symbol in range(made["start_symbol"], made["start_symbol"] + made["nof_symbols"])
            for index in range(info["sequence_length"])]


def mask_sha256(elements):
    """The digest of a mask: its elements as "symbol:subcarrier" lines, as a cell profile digests its segments."""
    lines = "".join(f"{symbol}:{subcarrier}\n" for symbol, subcarrier in elements)
    return hashlib.sha256(lines.encode("ascii")).hexdigest()


def build(parameters):
    """Return the sensing-source record of one SRS occasion.

    parameters: scs_khz, sfn, slot, grid_size_rb and configuration, the fields of the pin's
    resource configuration. Coordinates are carrier coordinates: the pin maps the comb from
    subcarrier 0 of the grid, with no offset of a bandwidth part. The reference has unit
    amplitude: the estimator of the pin multiplies the received comb by the conjugate sequence.
    One record holds one transmit port, as one occasion of the default entry has one.
    """
    needed = ("scs_khz", "sfn", "slot", "grid_size_rb", "configuration")
    if not isinstance(parameters, dict) or set(parameters) != set(needed):
        raise SourceError(f"{NAME} requires exactly {', '.join(needed)}")
    p = parameters
    made = check_configuration(p["configuration"])
    if made["nof_antenna_ports"] != 1:
        raise NotExecuted("the staged source holds one transmit port: the cells of the study have one, and the ports of "
                          "an SRS resource share their elements")
    info = information(made, 0)
    grid = _integer(p["grid_size_rb"], "the grid in blocks", 1, 275)
    index = mask(made, 0)
    if index[-1][1] >= SUBCARRIERS_PER_RB * grid:
        raise SourceError("the comb of the occasion leaves the carrier grid")
    values = sequence(info["sequence_group"], info["sequence_number"], info["n_cs"], info["n_cs_max"],
                      info["sequence_length"])
    symbols = sorted({symbol for symbol, _ in index})
    times = symbol_times(p["scs_khz"], p["slot"])
    return validate({
        "schema": SCHEMA, "source": NAME, "channel": "SRS", "link_direction": "uplink",
        "reference_signal": f"SRS, comb {info['comb_size']}, C_SRS {made['configuration_index']}, B_SRS "
                            f"{made['bandwidth_index']}, low-PAPR sequence of group {info['sequence_group']} "
                            "(TS 38.211 6.4.1.4)",
        "ports": [0],
        # The SRS estimator of the receiver executes this signal. A run records which backend did.
        "processor": {"name": "srs_estimator", "backend": None},
        "slot": {"scs_khz": p["scs_khz"], "sfn": p["sfn"], "slot": p["slot"], "symbols": symbols,
                 "tc_per_second": TC_PER_SECOND,
                 "symbol_useful_start_tc": [times[symbol]["useful_start_tc"] for symbol in symbols]},
        "grid": {"coordinates": "carrier", "symbols": SYMBOLS_PER_SLOT, "subcarriers": SUBCARRIERS_PER_RB * grid},
        "mask": {"axes": ["pilot", ["symbol", "subcarrier"]], "index": index},
        "reference": {"axes": ["port", "pilot", ["real", "imaginary"]], "amplitude": 1.0,
                      "values": [[[value.real, value.imag] for value in values] * made["nof_symbols"]]},
    })


def facts(configuration, scs_khz, carrier_hz, period_slots):
    """What an entry gives a sensing chain: its band, its nominal resolution and its ambiguities.

    The delay bin is the inverse of the sounded band. The comb gives the unambiguous delay, and
    the cadence of one occasion per period the unambiguous Doppler, hence the rate of change of
    a path length that is unambiguous either way.
    """
    info = information(configuration, 0)
    scs_hz = 1000.0 * scs_khz
    occupied = info["sounding_blocks"] * SUBCARRIERS_PER_RB * scs_hz
    period_s = period_slots * 1e-3 * 15.0 / scs_khz
    wavelength = SPEED_OF_LIGHT_M_S / carrier_hz
    return {"sounding_blocks": info["sounding_blocks"], "pilots": info["sequence_length"],
            "zadoff_chu_length": info["zadoff_chu_length"], "occupied_hz": occupied, "delay_bin_ns": 1e9 / occupied,
            "unambiguous_delay_us": 1e6 / (info["comb_size"] * scs_hz), "occasion_period_s": period_s,
            "occasions_per_second": 1.0 / period_s, "unambiguous_doppler_hz": 0.5 / period_s,
            "unambiguous_path_rate_m_s": 0.5 * wavelength / period_s}


def interval(occasions, period_s):
    """An interval of consecutive occasions: its span and the Doppler bin of a transform over it."""
    _integer(occasions, "the occasions of an interval", 1, 1 << 20)
    return {"occasions": occasions, "span_s": occasions * period_s, "doppler_bin_hz": 1.0 / (occasions * period_s)}


def doppler_hz(path_rate_m_s, carrier_hz):
    """The Doppler of a path whose length changes at this rate: positive where the path shortens (Sprint 6.1)."""
    return -path_rate_m_s * carrier_hz / SPEED_OF_LIGHT_M_S


if NAME not in names():
    register(NAME, build)
