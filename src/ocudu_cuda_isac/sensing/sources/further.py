"""The six further sensing sources: ssb, pdsch_dmrs, pdcch_dmrs, pucch_dmrs, csi_rs and prs.

Workshop step I-09, a lean pass of Sprint 6.9 (selector channel_sources). Standard library only.

Each source is a reference signal of TS 38.211 that the pinned source generates, or for PUCCH
receives. This module states what the generator of the pin writes for an entry of a cell
profile, and writes it a second time in Python, so that the grid a fixture writes with the
generator of the pin is compared with a second implementation, element for element:

  ssb          PSS and SSS (7.4.2.2, 7.4.2.3) and the DM-RS of the PBCH (7.4.1.4), one block
  pdsch_dmrs   DM-RS of PDSCH, configuration type 1, port 1000 (7.4.1.1)
  pdcch_dmrs   DM-RS of PDCCH on subcarriers 1, 5 and 9 of every block of its CORESET (7.4.1.3)
  pucch_dmrs   DM-RS of PUCCH format 2 on subcarriers 1, 4, 7 and 10 (6.4.1.3.2). Format 1 is
               accepted as an entry, with its mask, and is not staged. Format 0 carries no DM-RS
               and is refused
  csi_rs       NZP CSI-RS, row 1 of Table 7.4.1.5.3-1: one port, density 3 (7.4.1.5)
  prs          downlink PRS on a comb of 2, 4, 6 or 12 (7.4.1.7)

  occasion     the elements of one occasion with their values, [symbol, subcarrier, value], by
               symbol and then subcarrier, in carrier coordinates
  stored       a value as the resource grid of the pin stores it, complex bf16
  build        the sensing-source/v1 record of an occasion, as the observer reads every source
  facts        the band, the nominal resolution and the ambiguities of an entry
  claims       refuses two sources that claim one element of a slot

Five of the six read the number of the slot in its frame into the initial state of their
sequence, so an entry with a period of one TDD period has two occasions that differ in their
values and not in their mask: slot_dependent says which. The grid of the pin stores complex
bf16, so the transmitted value of an element is stored(value), and the reference of a record is
that stored value: what was sent is what the least squares divides by.

The module registers the six sources on import. The registry of the package is a file of the
demonstration and is not edited: a consumer of a source imports this module.

    from ocudu_cuda_isac.sensing.sources import further
"""

import hashlib
from math import sqrt
import struct

from . import SCHEMA, SourceError, names, register, validate
from .pusch_dmrs import SYMBOLS_PER_SLOT, TC_PER_SECOND, symbol_times

# The order of the card of the step: a day that is lost costs the last source and no source whole.
NAMES = ("ssb", "pdsch_dmrs", "pdcch_dmrs", "pucch_dmrs", "csi_rs", "prs")
UPLINK = ("pucch_dmrs",)
CHANNELS = {"ssb": "SS/PBCH", "pdsch_dmrs": "PDSCH", "pdcch_dmrs": "PDCCH", "pucch_dmrs": "PUCCH", "csi_rs": "CSI-RS",
            "prs": "PRS"}
PROCESSORS = {"ssb": "ssb_processor", "pdsch_dmrs": "dmrs_pdsch_processor", "pdcch_dmrs": "dmrs_pdcch_processor",
              "pucch_dmrs": "dmrs_pucch_estimator", "csi_rs": "nzp_csi_rs_generator", "prs": "prs_generator"}
SUBCARRIERS_PER_RB = 12
SPEED_OF_LIGHT_M_S = 299_792_458.0
GOLD_ADVANCE = 1600          # N_C of TS 38.211 5.2.1
SSB_SUBCARRIERS = 240
SSB_SEQUENCE = 127           # the length of the PSS and of the SSS
SSB_SEQUENCE_OFFSET = 56     # their first subcarrier inside the block
PBCH_DMRS = (60, 12, 12, 60)  # the DM-RS of the PBCH: symbol 1, both edges of symbol 2, symbol 3
PDCCH_SUBCARRIERS = (1, 5, 9)
PUCCH_F2_SUBCARRIERS = (1, 4, 7, 10)
# The offset of a PRS symbol inside its comb, TS 38.211 Table 7.4.1.7.3-1, as the pin holds it in
# lib/phy/upper/signal_processors/prs/prs_generator_impl.cpp.
PRS_OFFSETS = {2: (0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1), 4: (0, 2, 1, 3, 0, 2, 1, 3, 0, 2, 1, 3),
               6: (0, 3, 1, 4, 2, 5, 0, 3, 1, 4, 2, 5), 12: (0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11)}
CONFIGURATION = {
    "ssb": ("phys_cell_id", "beta_pss", "ssb_idx", "L_max", "common_scs_khz", "subcarrier_offset", "offset_to_pointA",
            "pattern_case", "ssb_first_subcarrier", "ssb_first_symbol", "periodicity_ms"),
    "pdsch_dmrs": ("reference_point_k_rb", "type", "scrambling_id", "n_scid", "amplitude", "symbols_mask", "rb_mask"),
    "pdcch_dmrs": ("reference_point_k_rb", "rb_mask", "start_symbol_index", "duration", "n_id", "amplitude"),
    "pucch_dmrs": ("format", "group_hopping", "start_symbol_index", "nof_symbols", "starting_prb", "second_hop_prb",
                   "nof_prb", "n_id_0"),
    "csi_rs": ("start_rb", "nof_rb", "csi_rs_mapping_table_row", "freq_allocation_ref_idx", "symbol_l0", "symbol_l1",
               "cdm", "freq_density", "scrambling_id", "amplitude"),
    "prs": ("n_id_prs", "comb_size", "comb_offset", "duration", "start_symbol", "prb_start", "freq_alloc",
            "power_offset_dB"),
}


class EntryError(SourceError):
    """An entry of a further source violates TS 38.211 or what the generator of the pin takes."""


class NotStaged(SourceError):
    """The entry is accepted as an entry, and this step builds no reference of it. The message says why."""


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise EntryError(f"{name} must be an integer from {low} to {high}")
    return value


def _number(value, name):
    if type(value) not in (int, float) or value != value or value in (float("inf"), float("-inf")):
        raise EntryError(f"{name} must be a finite number")
    return float(value)


def _blocks(value, name, grid_size_rb):
    if not isinstance(value, list) or len(value) != 2 or any(type(part) is not int for part in value) \
            or not 0 <= value[0] < value[1] <= grid_size_rb:
        raise EntryError(f"{name} is [first block, end block) inside the grid of {grid_size_rb} blocks")
    return value[0], value[1]


def _fields(source, configuration):
    if source not in NAMES:
        raise SourceError(f"unknown further source {source!r} (built here: {', '.join(NAMES)})")
    if not isinstance(configuration, dict) or set(configuration) != set(CONFIGURATION[source]):
        raise EntryError(f"a configuration of {source} requires exactly {', '.join(CONFIGURATION[source])}")
    return configuration


# ---------------------------------------------------------------- arithmetic of the pin
def single(value):
    """A value as single precision holds it: the generators of the pin compute in float."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16(value):
    """A single-precision value as the resource grid of the pin stores it: the scalar form of grant.bf16."""
    raw = struct.unpack("<I", struct.pack("<f", value))[0]
    raw = (raw + 0x7FFF + ((raw >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def stored(value):
    """A complex value as the resource grid of the pin stores it, complex bf16, widened without change."""
    return complex(bf16(value.real), bf16(value.imag))


def gold(c_init, count, skip=0):
    """c(skip) ... c(skip + count - 1) of the pseudo-random sequence of TS 38.211 5.2.1, as a list of bits."""
    _integer(c_init, "the initial state of a sequence", 0, (1 << 31) - 1)
    x1, x2 = 1, c_init
    made = []
    for index in range(GOLD_ADVANCE + skip + count):
        if index >= GOLD_ADVANCE + skip:
            made.append((x1 ^ x2) & 1)
        x1 = (x1 >> 1) | (((x1 >> 3) ^ x1) & 1) << 30
        x2 = (x2 >> 1) | (((x2 >> 3) ^ (x2 >> 2) ^ (x2 >> 1) ^ x2) & 1) << 30
    return made


def qpsk(c_init, count, skip, amplitude):
    """count QPSK symbols r(skip) ... of a sequence: ((1 - 2 c(2m)) + j (1 - 2 c(2m + 1))) amplitude.

    amplitude is the value of one part as the generator of the pin holds it in single precision:
    1 / sqrt(2) times the amplitude of the signal.
    """
    bits = gold(c_init, 2 * count, 2 * skip)
    return [complex(amplitude * (1 - 2 * bits[2 * index]), amplitude * (1 - 2 * bits[2 * index + 1]))
            for index in range(count)]


def part_amplitude(amplitude=1.0):
    """1 / sqrt(2) times an amplitude, in the arithmetic of the pin: a product in double, stored as float."""
    return single(sqrt(0.5) * single(amplitude))


def m_sequence(taps, count=SSB_SEQUENCE):
    """x(0) ... of x(i + 7) = sum of x(i + tap) mod 2, from the initial state that the caller appends to."""
    def run(state):
        made = list(state)
        while len(made) < count:
            made.append(sum(made[len(made) - 7 + tap] for tap in taps) % 2)
        return made
    return run


def pss(n_id_2):
    """d_PSS(n) of TS 38.211 7.4.2.2.1 as 127 values of +1 and -1."""
    x = m_sequence((4, 0))([0, 1, 1, 0, 1, 1, 1])
    return [1 - 2 * x[(n + 43 * n_id_2) % SSB_SEQUENCE] for n in range(SSB_SEQUENCE)]


def sss(n_id_1, n_id_2):
    """d_SSS(n) of TS 38.211 7.4.2.3.1 as 127 values of +1 and -1."""
    x0 = m_sequence((4, 0))([1, 0, 0, 0, 0, 0, 0])
    x1 = m_sequence((1, 0))([1, 0, 0, 0, 0, 0, 0])
    m0, m1 = 15 * (n_id_1 // 112) + 5 * n_id_2, n_id_1 % 112
    return [(1 - 2 * x0[(n + m0) % SSB_SEQUENCE]) * (1 - 2 * x1[(n + m1) % SSB_SEQUENCE]) for n in range(SSB_SEQUENCE)]


def _c_init_dmrs(slot, symbol, identity, last):
    """The initial state that the DM-RS of PDSCH, PDCCH and PUCCH format 2 share, with their last term."""
    return ((SYMBOLS_PER_SLOT * slot + symbol + 1) * (2 * identity + 1) * (1 << 17) + last) % (1 << 31)


# ---------------------------------------------------------------- the six occasions
def _ssb(made, slot, grid_size_rb, slots_per_frame):
    pci = _integer(made["phys_cell_id"], "the physical cell identity", 0, 1007)
    first = _integer(made["ssb_first_subcarrier"], "the first subcarrier of the block", 0,
                     SUBCARRIERS_PER_RB * grid_size_rb - SSB_SUBCARRIERS)
    start = _integer(made["ssb_first_symbol"], "the first symbol of the block", 0, SYMBOLS_PER_SLOT - 4)
    index = _integer(made["ssb_idx"], "the index of the block", 0, 63)
    if made["L_max"] not in (4, 8, 64) or made["beta_pss"] != "dB_0":
        raise EntryError("an SSB entry has L_max 4, 8 or 64, and this step stages the PSS at the power of the SSS")
    half = 1 if slot >= slots_per_frame // 2 else 0
    i_ssb = index & 7 if made["L_max"] in (8, 64) else (index & 3) + 4 * half
    v = pci % 4
    found = [(start, first + SSB_SEQUENCE_OFFSET + n, complex(value, 0.0)) for n, value in enumerate(pss(pci % 3))]
    found += [(start + 2, first + SSB_SEQUENCE_OFFSET + n, complex(value, 0.0))
              for n, value in enumerate(sss(pci // 3, pci % 3))]
    state = ((i_ssb + 1) * (pci // 4 + 1) << 11) + ((i_ssb + 1) << 6) + pci % 4
    values = qpsk(state, sum(PBCH_DMRS), 0, part_amplitude())
    places = [(start + 1, first + v + 4 * i) for i in range(60)] \
        + [(start + 2, first + v + 4 * i) for i in range(12)] \
        + [(start + 2, first + v + 192 + 4 * i) for i in range(12)] \
        + [(start + 3, first + v + 4 * i) for i in range(60)]
    found += [(symbol, subcarrier, value) for (symbol, subcarrier), value in zip(places, values)]
    return found


def _pdsch(made, slot, grid_size_rb, _unused):
    if made["type"] != "type1":
        raise EntryError("this step stages the DM-RS of PDSCH in configuration type 1")
    reference = _integer(made["reference_point_k_rb"], "the reference point", 0, 274)
    identity = _integer(made["scrambling_id"], "the scrambling identity", 0, 65535)
    n_scid = _integer(made["n_scid"], "n_SCID", 0, 1)
    first, end = _blocks(made["rb_mask"], "rb_mask", grid_size_rb)
    symbols = made["symbols_mask"]
    if not isinstance(symbols, list) or not symbols or symbols != sorted(set(symbols)) \
            or any(type(symbol) is not int or not 0 <= symbol < SYMBOLS_PER_SLOT for symbol in symbols):
        raise EntryError("symbols_mask lists the DM-RS symbols of the slot once each, in order")
    if first < reference:
        raise EntryError("the first block lies below the reference point of the sequence")
    part = part_amplitude(_number(made["amplitude"], "the amplitude"))
    found = []
    for symbol in symbols:
        values = qpsk(_c_init_dmrs(slot, symbol, identity, 2 * identity + n_scid), 6 * (end - first),
                      6 * (first - reference), part)
        found += [(symbol, SUBCARRIERS_PER_RB * first + 2 * index, value) for index, value in enumerate(values)]
    return found


def _pdcch(made, slot, grid_size_rb, _unused):
    reference = _integer(made["reference_point_k_rb"], "the reference point", 0, 274)
    identity = _integer(made["n_id"], "the scrambling identity", 0, 65535)
    start = _integer(made["start_symbol_index"], "the first symbol", 0, SYMBOLS_PER_SLOT - 1)
    duration = _integer(made["duration"], "the duration", 1, 3)
    first, end = _blocks(made["rb_mask"], "rb_mask", grid_size_rb)
    if start + duration > SYMBOLS_PER_SLOT or first < reference:
        raise EntryError("the symbols of the CORESET leave the slot, or its first block lies below the reference point")
    part = part_amplitude(_number(made["amplitude"], "the amplitude"))
    found = []
    for symbol in range(start, start + duration):
        values = qpsk(_c_init_dmrs(slot, symbol, identity, 2 * identity), 3 * (end - first), 3 * (first - reference), part)
        found += [(symbol, SUBCARRIERS_PER_RB * (first + index // 3) + PDCCH_SUBCARRIERS[index % 3], value)
                  for index, value in enumerate(values)]
    return found


def pucch_format(made):
    """The format of a PUCCH entry. Format 0 carries no DM-RS and is refused as a pilot source."""
    if made.get("format") == 0:
        raise EntryError("PUCCH format 0 carries no DM-RS: it is refused as a pilot source")
    if made.get("format") not in (1, 2):
        raise EntryError("a PUCCH entry of this step has format 1 or 2")
    return made["format"]


def _pucch_extent(made, grid_size_rb):
    chosen = pucch_format(made)
    start = _integer(made["start_symbol_index"], "the first symbol", 0, SYMBOLS_PER_SLOT - 1)
    symbols = _integer(made["nof_symbols"], "the symbols", 1, 2 if chosen == 2 else SYMBOLS_PER_SLOT)
    first = _integer(made["starting_prb"], "the first block", 0, grid_size_rb - 1)
    blocks = _integer(made["nof_prb"], "the blocks", 1, 16 if chosen == 2 else 1)
    if start + symbols > SYMBOLS_PER_SLOT or first + blocks > grid_size_rb:
        raise EntryError("the symbols of the PUCCH leave the slot, or its blocks leave the grid")
    return chosen, start, symbols, first, blocks


def pucch_mask(made, grid_size_rb):
    """The DM-RS elements of a PUCCH entry of format 1 or 2, as [symbol, subcarrier].

    Format 2 holds subcarriers 1, 4, 7 and 10 of each of its blocks on every symbol. Format 1
    holds all twelve subcarriers of its block on alternate symbols, from the first.
    """
    _fields("pucch_dmrs", made)
    chosen, start, symbols, first, blocks = _pucch_extent(made, grid_size_rb)
    if chosen == 2:
        return [[symbol, SUBCARRIERS_PER_RB * (first + block) + subcarrier]
                for symbol in range(start, start + symbols) for block in range(blocks)
                for subcarrier in PUCCH_F2_SUBCARRIERS]
    return [[symbol, SUBCARRIERS_PER_RB * first + subcarrier]
            for symbol in range(start, start + symbols, 2) for subcarrier in range(SUBCARRIERS_PER_RB)]


def _pucch(made, slot, grid_size_rb, _unused):
    chosen, start, symbols, first, blocks = _pucch_extent(made, grid_size_rb)
    if chosen != 2:
        raise NotStaged("PUCCH format 1 is accepted as an entry, with its mask, and is not staged: its DM-RS is a "
                        "low-PAPR sequence under an orthogonal cover, which the estimator of the pin holds in its "
                        "detector and this step does not write")
    if made["group_hopping"] != "neither" or made["second_hop_prb"] is not None:
        raise NotStaged("the staged PUCCH entry hops neither in its group nor in frequency")
    identity = _integer(made["n_id_0"], "the scrambling identity", 0, 65535)
    found = []
    for symbol in range(start, start + symbols):
        values = qpsk(_c_init_dmrs(slot, symbol, identity, 2 * identity), 4 * blocks, 4 * first, part_amplitude())
        found += [(symbol, SUBCARRIERS_PER_RB * (first + index // 4) + PUCCH_F2_SUBCARRIERS[index % 4], value)
                  for index, value in enumerate(values)]
    return found


def _csi_rs(made, slot, grid_size_rb, _unused):
    if made["csi_rs_mapping_table_row"] != 1 or made["cdm"] != "no_cdm" or made["freq_density"] != "three":
        raise EntryError("this step stages row 1 of the CSI-RS mapping table: one port without CDM at density 3")
    first = _integer(made["start_rb"], "the first block", 0, grid_size_rb - 1)
    blocks = _integer(made["nof_rb"], "the blocks", 1, grid_size_rb - first)
    reference = made["freq_allocation_ref_idx"]
    if not isinstance(reference, list) or len(reference) != 1 or type(reference[0]) is not int or not 0 <= reference[0] <= 3:
        raise EntryError("freq_allocation_ref_idx holds one index k_0 from 0 to 3 on row 1")
    symbol = _integer(made["symbol_l0"], "the symbol l_0", 0, SYMBOLS_PER_SLOT - 1)
    identity = _integer(made["scrambling_id"], "the scrambling identity", 0, 1023)
    state = ((1 << 10) * (SYMBOLS_PER_SLOT * slot + symbol + 1) * (2 * identity + 1) + identity) % (1 << 31)
    values = qpsk(state, 3 * blocks, 3 * first, part_amplitude(_number(made["amplitude"], "the amplitude")))
    return [(symbol, SUBCARRIERS_PER_RB * (first + index // 3) + reference[0] + 4 * (index % 3), value)
            for index, value in enumerate(values)]


def _prs(made, slot, grid_size_rb, _unused):
    comb, duration = made["comb_size"], made["duration"]
    if comb not in PRS_OFFSETS or duration not in PRS_OFFSETS or duration < comb or duration % comb:
        raise EntryError("the comb and the duration of a PRS are 2, 4, 6 or 12, and the duration is a multiple of the comb")
    offset = _integer(made["comb_offset"], "the comb offset", 0, comb - 1)
    start = _integer(made["start_symbol"], "the first symbol", 0, SYMBOLS_PER_SLOT - duration)
    skipped = _integer(made["prb_start"], "the first block of the positioning layer", 0, 2176)
    identity = _integer(made["n_id_prs"], "the PRS identity", 0, 4095)
    first, end = _blocks(made["freq_alloc"], "freq_alloc", grid_size_rb)
    # convert_dB_to_amplitude of the pin, then the product with 1 / sqrt(2) in double, stored as float.
    part = single(single(10.0 ** (_number(made["power_offset_dB"], "the power offset") / 20.0)) * sqrt(0.5))
    per_block = SUBCARRIERS_PER_RB // comb
    found = []
    for symbol in range(start, start + duration):
        state = ((1 << 22) * (identity // 1024)
                 + (1 << 10) * (SYMBOLS_PER_SLOT * slot + symbol + 1) * (2 * (identity % 1024) + 1)
                 + identity % 1024) % (1 << 31)
        values = qpsk(state, per_block * (end - first), per_block * skipped, part)
        lowest = SUBCARRIERS_PER_RB * first + (offset + PRS_OFFSETS[comb][symbol - start]) % comb
        found += [(symbol, lowest + comb * index, value) for index, value in enumerate(values)]
    return found


_OCCASIONS = {"ssb": _ssb, "pdsch_dmrs": _pdsch, "pdcch_dmrs": _pdcch, "pucch_dmrs": _pucch, "csi_rs": _csi_rs,
              "prs": _prs}


def slots_per_frame(scs_khz):
    if scs_khz not in (15, 30, 60, 120):
        raise EntryError("the subcarrier spacing is 15, 30, 60 or 120 kHz")
    return 10 * scs_khz // 15


def occasion(source, configuration, slot, grid_size_rb, scs_khz=30):
    """The elements of one occasion with the values that the generator of the pin computes.

    Returns [(symbol, subcarrier, value)], by symbol and then by subcarrier, in carrier
    coordinates. slot is the number of the slot in its frame. The value is that of the sequence
    in single precision; the grid of the pin stores stored(value).
    """
    made = _fields(source, configuration)
    _integer(grid_size_rb, "the grid in blocks", 1, 275)
    frame = slots_per_frame(scs_khz)
    _integer(slot, "the slot of a frame", 0, frame - 1)
    found = sorted(_OCCASIONS[source](made, slot, grid_size_rb, frame), key=lambda item: (item[0], item[1]))
    if len({(symbol, subcarrier) for symbol, subcarrier, _ in found}) != len(found):
        raise EntryError(f"the entry of {source} names one element twice")
    if found[-1][0] >= SYMBOLS_PER_SLOT or max(item[1] for item in found) >= SUBCARRIERS_PER_RB * grid_size_rb:
        raise EntryError(f"the elements of {source} leave the carrier grid")
    if any(value == 0 for _, _, value in found):
        raise SourceError(f"a configured element of {source} has zero reference power")
    return found


def slot_dependent(source):
    """Does the sequence of a source read the number of its slot? Every one but the SSB at L_max 8 or 64."""
    if source not in NAMES:
        raise SourceError(f"unknown further source {source!r}")
    return source != "ssb"


def mask(source, configuration, grid_size_rb):
    """The elements of one occasion as [symbol, subcarrier], by symbol and then subcarrier."""
    if source == "pucch_dmrs":
        return sorted(pucch_mask(configuration, grid_size_rb))
    return [[symbol, subcarrier] for symbol, subcarrier, _ in occasion(source, configuration, 0, grid_size_rb)]


def mask_sha256(elements):
    """The digest of a mask: its elements as "symbol:subcarrier" lines, as a cell profile digests its segments."""
    lines = "".join(f"{symbol}:{subcarrier}\n" for symbol, subcarrier in elements)
    return hashlib.sha256(lines.encode("ascii")).hexdigest()


def claims(entries):
    """Refuse two sources that claim one element of a slot. entries is {source: (slot of the period, elements)}."""
    owner = {}
    for source in sorted(entries):
        slot, elements = entries[source]
        for symbol, subcarrier in elements:
            other = owner.setdefault((slot, symbol, subcarrier), source)
            if other != source:
                raise SourceError(f"the sources {other} and {source} claim one element: slot {slot}, symbol {symbol}, "
                                  f"subcarrier {subcarrier}")
    return len(owner)


# ---------------------------------------------------------------- the record
def _describe(source, made):
    if source == "ssb":
        return (f"PSS, SSS and DM-RS of the PBCH of the block {made['ssb_idx']} of the cell {made['phys_cell_id']} "
                "(TS 38.211 7.4.2 and 7.4.1.4)")
    if source == "pdsch_dmrs":
        return f"DM-RS of PDSCH, configuration type 1, port 1000, identity {made['scrambling_id']} (TS 38.211 7.4.1.1)"
    if source == "pdcch_dmrs":
        return f"DM-RS of PDCCH on a CORESET of {made['duration']} symbols, identity {made['n_id']} (TS 38.211 7.4.1.3)"
    if source == "pucch_dmrs":
        return f"DM-RS of PUCCH format {made['format']}, identity {made['n_id_0']} (TS 38.211 6.4.1.3)"
    if source == "csi_rs":
        return f"NZP CSI-RS, row 1, one port at density 3, identity {made['scrambling_id']} (TS 38.211 7.4.1.5)"
    return f"PRS on a comb of {made['comb_size']} over {made['duration']} symbols, identity {made['n_id_prs']} (TS 38.211 7.4.1.7)"


def builder(source):
    """The builder of one source: parameters -> the sensing-source/v1 record of one occasion.

    parameters: scs_khz, sfn, slot, grid_size_rb and configuration. The reference of the record
    is the transmitted value of every element as the grid of the pin stores it, complex bf16,
    and its amplitude the largest magnitude among them.
    """
    def build(parameters):
        needed = ("scs_khz", "sfn", "slot", "grid_size_rb", "configuration")
        if not isinstance(parameters, dict) or set(parameters) != set(needed):
            raise SourceError(f"{source} requires exactly {', '.join(needed)}")
        p = parameters
        found = occasion(source, p["configuration"], p["slot"], p["grid_size_rb"], p["scs_khz"])
        values = [stored(value) for _, _, value in found]
        symbols = sorted({symbol for symbol, _, _ in found})
        times = symbol_times(p["scs_khz"], p["slot"])
        return validate({
            "schema": SCHEMA, "source": source, "channel": CHANNELS[source],
            "link_direction": "uplink" if source in UPLINK else "downlink",
            "reference_signal": _describe(source, p["configuration"]), "ports": [0],
            # A generator of the pin wrote this signal; for PUCCH its estimator proved it. A run records the backend.
            "processor": {"name": PROCESSORS[source], "backend": None},
            "slot": {"scs_khz": p["scs_khz"], "sfn": p["sfn"], "slot": p["slot"], "symbols": symbols,
                     "tc_per_second": TC_PER_SECOND,
                     "symbol_useful_start_tc": [times[symbol]["useful_start_tc"] for symbol in symbols]},
            "grid": {"coordinates": "carrier", "symbols": SYMBOLS_PER_SLOT,
                     "subcarriers": SUBCARRIERS_PER_RB * p["grid_size_rb"]},
            "mask": {"axes": ["pilot", ["symbol", "subcarrier"]],
                     "index": [[symbol, subcarrier] for symbol, subcarrier, _ in found]},
            "reference": {"axes": ["port", "pilot", ["real", "imaginary"]],
                          "amplitude": max(abs(value) for value in values),
                          "values": [[[value.real, value.imag] for value in values]]},
        })
    return build


def facts(elements, blocks, scs_khz, carrier_hz, period_slots):
    """What an entry gives a sensing chain: its band, its nominal resolution and its ambiguities.

    blocks is the band of the entry. The delay bin is the inverse of that band, as the card
    states it: one block spans 360 kHz at 30 kHz and has 2.78 us. The unambiguous delay follows
    from the smallest step between two elements of one symbol, and the unambiguous Doppler from
    the cadence of one occasion per period.
    """
    scs_hz = 1000.0 * scs_khz
    occupied = SUBCARRIERS_PER_RB * blocks * scs_hz
    by_symbol = {}
    for symbol, subcarrier in elements:
        by_symbol.setdefault(symbol, []).append(subcarrier)
    steps = [b - a for row in by_symbol.values() for a, b in zip(sorted(row), sorted(row)[1:])]
    step = min(steps) if steps else SUBCARRIERS_PER_RB
    period_s = period_slots * 1e-3 * 15.0 / scs_khz
    wavelength = SPEED_OF_LIGHT_M_S / carrier_hz
    return {"blocks": blocks, "pilots_per_occasion": len(elements), "symbols": sorted(by_symbol),
            "occupied_hz": occupied, "delay_bin_ns": 1e9 / occupied, "subcarrier_step": step,
            "unambiguous_delay_us": 1e6 / (step * scs_hz), "occasion_period_s": period_s,
            "occasions_per_second": 1.0 / period_s, "unambiguous_doppler_hz": 0.5 / period_s,
            "unambiguous_path_rate_m_s": 0.5 * wavelength / period_s}


for _name in NAMES:
    if _name not in names():
        register(_name, builder(_name))
