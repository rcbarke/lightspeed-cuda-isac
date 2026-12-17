"""The cell as a registered axis: the record cell-profile/v1 (Sprint 6.14, selector cell_profiles).

A cell profile states what a carrier is for every record that is made for it: the numerology, the
block count with its FFT size, the TDD pattern, the array, the PUSCH layout of the default grant
and the default entry of every sensing source. Two profiles are registered, one file each under
configs/cells:

  demo_20mhz   the cell of the demonstration, 51 blocks at 30 kHz. Its grant record and its episode
               set are frozen and are not edited: this profile is a new record beside them.
  ota_100mhz   the cell of the radio and of the published system, 273 blocks at 30 kHz with a
               4,096-point FFT, on the DM-RS layout of the demonstration, so that the two cells
               differ in bandwidth and in nothing else.

A third profile is registered beside the two and is no entry of the axis cell: sdk_100mhz, the cell
of the review addendum of the workshop paper (docs/dev/DEVELOPMENT_PEER_REVIEW.md, I-19), at the
numerology that the checkpoint of a released suppressor was trained on. Its name stands in the
constant ADDENDUM_CELLS, so that a profile and a set load under it, and registry() and every loop
over CELLS leave it out.

A profile does not change once an episode set is traced against it, so it lists no grant and no
set. The direction is the other one: a grant record names its cell by its carrier, an episode set
by its grant, an artifact, a plan and an engine by the pilot support they were made for, and a
record of the study by its key "cell". require() refuses each of them on another cell and names
both cells.

A source entry holds where the reference signal lies and how the generator of the pin is called:
its slot in the TDD period, its band in blocks, its reference elements as segments of
[symbols, first subcarrier, count, step] in carrier coordinates, its cadence and the fields of
the pin's configuration structure. The mask a generator writes must equal these segments, element
for element.

Standard library only. Nothing here imports a host, a simulator or a model.

    python -m ocudu_cuda_isac.episodes.cell show ota_100mhz
    python -m ocudu_cuda_isac.episodes.cell check
"""

import argparse
import hashlib
import json
from math import gcd
from pathlib import Path
import sys

SCHEMA = "cell-profile/v1"
DIRECTORY = "configs/cells"
ROOT = Path(__file__).resolve().parents[3]
# The entries of the axis cell, in the order of the registry page: the first is the one of the demonstration.
CELLS = ("demo_20mhz", "ota_100mhz")
# A cell of the review addendum of the workshop paper, registered beside the axis and not in it (I-19): a profile
# and a set load under its name, and no loop over CELLS meets it. The axis cell keeps its two entries.
ADDENDUM_CELLS = ("sdk_100mhz",)
# The entries of the axis source. A profile holds the default entry of each.
SOURCES = ("pusch_dmrs", "pucch_dmrs", "pdsch_dmrs", "pdcch_dmrs", "srs", "csi_rs", "prs", "ssb")
UPLINK = ("pusch_dmrs", "pucch_dmrs", "srs")
STATES = ("frozen_demonstration", "study")
FIELDS = ("schema", "cell", "title", "status", "carrier", "tdd", "antennas", "pusch", "sources", "note")
CARRIER_FIELDS = ("scs_khz", "cyclic_prefix", "grid_size_rb", "carrier_hz", "n_cell_id", "fft_size",
                  "channel_bandwidth_mhz")
TDD_FIELDS = ("pattern", "ul_slots")
ANTENNA_FIELDS = ("rx_ports", "rx_spacing_wavelengths", "tx_ports", "layers")
PUSCH_FIELDS = ("mcs", "mapping_type", "symbol_start", "symbol_count", "dmrs")
DMRS_FIELDS = ("config_type", "length", "type_a_position", "additional_position", "symbols", "ports",
               "scrambling_id", "n_scid", "cdm_groups_without_data")
SOURCE_FIELDS = ("link_direction", "observed_at", "slot", "period_slots", "band", "segments", "ports",
                 "processor", "configuration", "note")
SEGMENT_FIELDS = ("signal", "symbols", "first_subcarrier", "count", "step")
SYMBOLS_PER_SLOT = 14
SUBCARRIERS_PER_RB = 12
FFT_SIZES = (128, 256, 512, 1024, 1536, 2048, 3072, 4096)
# The storage of one value, in bytes: the grid of the pin holds complex bf16, an exported estimate
# of the receiver complex FP16, the comb of the stage O2 and every stored channel complex64.
BYTES = {"complex_bf16": 4, "complex_fp16": 4, "complex64": 8}
WINDOW_SLOTS = 3
SPEED_OF_LIGHT_M_S = 299_792_458.0
# m_SRS,0 by C_SRS: the first column pair of TS 38.211 Table 6.4.1.4.3-1, as the pin holds it in
# lib/ran/srs/srs_bandwidth_configuration.cpp.
SRS_BLOCKS = (4, 8, 12, 16, 16, 20, 24, 24, 28, 32, 36, 40, 48, 48, 52, 56, 60, 64, 72, 72, 76, 80, 88, 96, 96, 104,
              112, 120, 120, 120, 128, 128, 128, 132, 136, 144, 144, 144, 144, 152, 160, 160, 160, 168, 176, 184, 192,
              192, 192, 192, 208, 216, 224, 240, 240, 240, 240, 256, 256, 256, 264, 272, 272, 272)
SRS_CONFIGURATION = ("nof_antenna_ports", "nof_symbols", "start_symbol", "configuration_index", "sequence_id",
                     "bandwidth_index", "comb_size", "comb_offset", "cyclic_shift", "freq_position", "freq_shift",
                     "freq_hopping", "hopping", "periodicity")


class CellError(ValueError):
    """A cell profile, or a record that is offered to a cell, violates the documented interface."""


# ---------------------------------------------------------------- small checks
def _fields(value, fields, name, optional=()):
    if not isinstance(value, dict) or not set(fields) - set(optional) <= set(value) <= set(fields):
        raise CellError(f"{name} requires exactly {', '.join(fields)}")
    return value


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise CellError(f"{name} must be an integer from {low} to {high}")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or not value.isascii():
        raise CellError(f"{name} must be nonempty ASCII text")
    return value


def canonical(value):
    """The bytes that the hash of a record is taken over: sorted keys, no spaces, ASCII."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_prime(number):
    if number < 2:
        return False
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            return False
        divisor += 1
    return True


# ---------------------------------------------------------------- reference elements
def segment_elements(segment):
    """Every (symbol, subcarrier) of one segment, in carrier coordinates."""
    return [(symbol, segment["first_subcarrier"] + index * segment["step"])
            for symbol in segment["symbols"] for index in range(segment["count"])]


def source_elements(entry):
    """Every reference element of a source entry, ordered by symbol and then by subcarrier."""
    return sorted(element for segment in entry["segments"] for element in segment_elements(segment))


def mask_sha256(entry):
    """The digest of the mask of a source entry: its elements as "symbol:subcarrier" lines."""
    lines = "".join(f"{symbol}:{subcarrier}\n" for symbol, subcarrier in source_elements(entry))
    return hashlib.sha256(lines.encode("ascii")).hexdigest()


def _check_segments(name, entry, grid_subcarriers):
    where = f"the source {name}"
    segments = entry["segments"]
    if not isinstance(segments, list) or not segments:
        raise CellError(f"{where} holds its reference elements as a nonempty list of segments")
    band = _fields(entry["band"], ("start_rb", "blocks"), f"the band of {where}")
    start = _integer(band["start_rb"], f"the first block of {where}", 0, 274)
    blocks = _integer(band["blocks"], f"the block count of {where}", 1, 275)
    if SUBCARRIERS_PER_RB * (start + blocks) > grid_subcarriers:
        raise CellError(f"the band of {where}, blocks {start} to {start + blocks - 1}, leaves the grid of "
                        f"{grid_subcarriers // SUBCARRIERS_PER_RB} blocks")
    low, high = SUBCARRIERS_PER_RB * start, SUBCARRIERS_PER_RB * (start + blocks)
    seen = set()
    for segment in segments:
        _fields(segment, SEGMENT_FIELDS, f"a segment of {where}")
        _text(segment["signal"], f"the signal of a segment of {where}")
        symbols = segment["symbols"]
        if not isinstance(symbols, list) or not symbols or symbols != sorted(set(symbols)):
            raise CellError(f"a segment of {where} lists its symbols once each, in order")
        for symbol in symbols:
            _integer(symbol, f"a symbol of {where}", 0, SYMBOLS_PER_SLOT - 1)
        first = _integer(segment["first_subcarrier"], f"the first subcarrier of a segment of {where}", 0, 3299)
        count = _integer(segment["count"], f"the count of a segment of {where}", 1, 3300)
        step = _integer(segment["step"], f"the step of a segment of {where}", 1, SUBCARRIERS_PER_RB)
        last = first + (count - 1) * step
        if first < low or last >= high:
            raise CellError(f"a segment of {where}, subcarriers {first} to {last}, leaves its band, subcarriers "
                            f"{low} to {high - 1}")
        for element in segment_elements(segment):
            if element in seen:
                raise CellError(f"duplicate pilot: {where} names symbol {element[0]}, subcarrier {element[1]} twice")
            seen.add(element)
    return seen


def srs_blocks(configuration_index):
    """m_SRS,0 of a C_SRS: the sounding band of B_SRS 0, in blocks."""
    _integer(configuration_index, "C_SRS", 0, len(SRS_BLOCKS) - 1)
    return SRS_BLOCKS[configuration_index]


def srs_baseline_refusal(entry):
    """Why an SRS entry cannot be the input of the unmodified baseline, or None where it can.

    The default entry is one that every consumer reads: one port and one symbol per occasion, the
    full sounding band from the first block, no hopping and one occasion per TDD period. Another
    entry is accepted as an entry and refused as the input of the baseline, with this reason.
    """
    made = entry["configuration"]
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


def _check_srs(entry, period):
    made = _fields(entry["configuration"], SRS_CONFIGURATION, "the configuration of the source srs")
    blocks = srs_blocks(made["configuration_index"])
    comb = made["comb_size"]
    if comb not in (2, 4) or not 0 <= made["comb_offset"] < comb or (comb == 2 and made["cyclic_shift"] > 7):
        raise CellError("the source srs has a comb of 2 or 4, an offset below it and, at comb 2, a cyclic shift to 7")
    periodicity = _fields(made["periodicity"], ("slots", "offset"), "the periodicity of the source srs")
    if periodicity["slots"] % period or periodicity["offset"] % period != entry["slot"]:
        raise CellError("the periodicity of the source srs is a multiple of the TDD period, and its offset is its slot")
    if made["bandwidth_index"] == 0 and entry["band"]["blocks"] != blocks:
        raise CellError(f"C_SRS {made['configuration_index']} sounds {blocks} blocks, and the band of the source srs "
                        f"holds {entry['band']['blocks']}")
    segment = entry["segments"][0]
    if made["bandwidth_index"] == 0 and (segment["step"] != comb or segment["count"] != blocks * SUBCARRIERS_PER_RB // comb
                                         or segment["symbols"] != [made["start_symbol"]]):
        raise CellError("the segment of the source srs is not the comb of its configuration on its symbol")


def _check_sources(profile):
    sources = profile["sources"]
    if not isinstance(sources, dict) or set(sources) != set(SOURCES):
        raise CellError("a profile holds the default entry of every source: " + ", ".join(SOURCES))
    grid = SUBCARRIERS_PER_RB * profile["carrier"]["grid_size_rb"]
    pattern = profile["tdd"]["pattern"]
    claimed = {}
    for name in SOURCES:
        entry = _fields(sources[name], SOURCE_FIELDS, f"the source {name}", optional=("note",))
        uplink = name in UPLINK
        if entry["link_direction"] != ("uplink" if uplink else "downlink") \
                or entry["observed_at"] != ("gnb" if uplink else "ue"):
            raise CellError(f"the source {name} is {'an uplink' if uplink else 'a downlink'} source, observed at the "
                            f"{'gNB' if uplink else 'position of the UE'}")
        slot = _integer(entry["slot"], f"the slot of the source {name}", 0, len(pattern) - 1)
        if (pattern[slot] == "U") != uplink:
            raise CellError(f"the source {name} lies in slot {slot}, which is {pattern[slot]} in the pattern {pattern}")
        period = _integer(entry["period_slots"], f"the period of the source {name}", 1, 10240)
        if period % len(pattern):
            raise CellError(f"the period of the source {name} is no multiple of the TDD period of {len(pattern)} slots")
        _integer(entry["ports"], f"the ports of the source {name}", 1, 4)
        _text(entry["processor"], f"the processor of the source {name}")
        if not isinstance(entry["configuration"], dict) or not entry["configuration"]:
            raise CellError(f"the source {name} holds the configuration its generator is called with")
        elements = _check_segments(name, entry, grid)
        for symbol, subcarrier in sorted(elements):
            other = claimed.setdefault((slot, symbol, subcarrier), name)
            if other != name:
                raise CellError(f"the sources {other} and {name} claim one element: slot {slot}, symbol {symbol}, "
                                f"subcarrier {subcarrier}")
        if name == "srs":
            _check_srs(entry, len(pattern))
    # The source of the demonstration follows from the PUSCH layout of the profile and from nothing else.
    dmrs, pusch = profile["pusch"]["dmrs"], sources["pusch_dmrs"]
    wanted = [{"signal": "dmrs", "symbols": list(dmrs["symbols"]), "first_subcarrier": 0, "count": grid // 2, "step": 2}]
    if pusch["segments"] != wanted or pusch["band"] != {"start_rb": 0, "blocks": profile["carrier"]["grid_size_rb"]} \
            or pusch["slot"] != profile["tdd"]["ul_slots"][0]:
        raise CellError("the source pusch_dmrs is the DM-RS of the PUSCH layout of the profile over its whole grid, "
                        "first on the first uplink slot")


# ---------------------------------------------------------------- the record
def check_profile(profile):
    """Validate one cell-profile/v1 record and return it. Every rule is checked before anything is derived."""
    _fields(profile, FIELDS, "a cell profile", optional=("note",))
    if profile["schema"] != SCHEMA:
        raise CellError(f"unsupported cell profile schema {profile['schema']!r}")
    if profile["cell"] not in CELLS + ADDENDUM_CELLS:
        raise CellError(f"the cell {profile['cell']!r} is no entry of the axis cell: " + ", ".join(CELLS)
                        + ", and no cell of the addendum: " + ", ".join(ADDENDUM_CELLS))
    _text(profile["title"], "title")
    if profile["status"] not in STATES:
        raise CellError("status is " + " or ".join(STATES))
    carrier = _fields(profile["carrier"], CARRIER_FIELDS, "carrier")
    if carrier["scs_khz"] not in (15, 30, 60, 120) or type(carrier["scs_khz"]) is not int:
        raise CellError("carrier.scs_khz must be 15, 30, 60 or 120")
    if carrier["cyclic_prefix"] != "normal":
        raise CellError("only the normal cyclic prefix is supported")
    blocks = _integer(carrier["grid_size_rb"], "carrier.grid_size_rb", 1, 275)
    _integer(carrier["carrier_hz"], "carrier.carrier_hz", 1, 2**63 - 1)
    _integer(carrier["n_cell_id"], "carrier.n_cell_id", 0, 1007)
    _integer(carrier["channel_bandwidth_mhz"], "carrier.channel_bandwidth_mhz", 5, 400)
    fft = carrier["fft_size"]
    if fft not in FFT_SIZES:
        raise CellError("carrier.fft_size must be one of " + ", ".join(str(size) for size in FFT_SIZES))
    # The occupied subcarriers must fit the FFT, and the FFT must be the smallest that holds them:
    # the sample rate of a cell follows from it.
    smallest = next((size for size in FFT_SIZES if size > SUBCARRIERS_PER_RB * blocks), None)
    if smallest != fft:
        raise CellError(f"{blocks} blocks are {SUBCARRIERS_PER_RB * blocks} subcarriers and do not fit an FFT of {fft} "
                        f"points: the profile needs " + (f"{smallest} points" if smallest else "a smaller grid"))
    if SUBCARRIERS_PER_RB * blocks * carrier["scs_khz"] > 1000 * carrier["channel_bandwidth_mhz"]:
        raise CellError(f"{blocks} blocks at {carrier['scs_khz']} kHz occupy more than the channel of "
                        f"{carrier['channel_bandwidth_mhz']} MHz")
    tdd = _fields(profile["tdd"], TDD_FIELDS, "tdd")
    pattern = tdd["pattern"]
    per_frame = 10 * carrier["scs_khz"] // 15
    if not isinstance(pattern, str) or not pattern or set(pattern) - set("DSU") or per_frame % len(pattern):
        raise CellError("tdd.pattern is a string of D, S and U that repeats in a frame")
    if tdd["ul_slots"] != [slot for slot, letter in enumerate(pattern) if letter == "U"] or not tdd["ul_slots"]:
        raise CellError("tdd.ul_slots lists every uplink slot of the pattern, in order")
    antennas = _fields(profile["antennas"], ANTENNA_FIELDS, "antennas")
    _integer(antennas["rx_ports"], "antennas.rx_ports", 1, 16)
    if antennas["tx_ports"] != 1 or antennas["layers"] != 1:
        raise CellError("only one transmit port with one uplink layer is supported")
    spacing = antennas["rx_spacing_wavelengths"]
    if type(spacing) not in (int, float) or not 0 < spacing <= 4:
        raise CellError("antennas.rx_spacing_wavelengths is a positive number of wavelengths")
    pusch = _fields(profile["pusch"], PUSCH_FIELDS, "pusch")
    mcs = _fields(pusch["mcs"], ("table", "index"), "pusch.mcs")
    _text(mcs["table"], "pusch.mcs.table")
    _integer(mcs["index"], "pusch.mcs.index", 0, 31)
    if pusch["mapping_type"] not in ("A", "B"):
        raise CellError("pusch.mapping_type is A or B")
    start = _integer(pusch["symbol_start"], "pusch.symbol_start", 0, SYMBOLS_PER_SLOT - 1)
    count = _integer(pusch["symbol_count"], "pusch.symbol_count", 1, SYMBOLS_PER_SLOT)
    if start + count > SYMBOLS_PER_SLOT:
        raise CellError("the symbol allocation of the PUSCH layout leaves the slot")
    dmrs = _fields(pusch["dmrs"], DMRS_FIELDS, "pusch.dmrs")
    if dmrs["config_type"] != 1 or dmrs["length"] != 1:
        raise CellError("only single-symbol DM-RS of configuration type 1 is supported")
    symbols = dmrs["symbols"]
    if not isinstance(symbols, list) or not symbols or symbols != sorted(set(symbols)) \
            or any(type(symbol) is not int or not start <= symbol < start + count for symbol in symbols):
        raise CellError("pusch.dmrs.symbols lists the DM-RS symbols of the allocation once each, in order")
    if dmrs["ports"] != [0] or dmrs["cdm_groups_without_data"] not in (1, 2):
        raise CellError("the PUSCH layout maps its one layer to DM-RS port 0, with one or two CDM groups without data")
    _check_sources(profile)
    return profile


def profile_sha256(profile):
    """The hash of a profile as a value: what a record of the study binds, whatever the layout of its file."""
    return hashlib.sha256(canonical(profile)).hexdigest()


def path_of(name, root=None):
    return Path(root or ROOT) / DIRECTORY / f"{name}.json"


def load(name, root=None):
    """Read and validate the profile of one registered cell, or of a cell of the addendum."""
    if name not in CELLS + ADDENDUM_CELLS:
        raise CellError(f"the cell {name!r} is no entry of the axis cell: " + ", ".join(CELLS)
                        + ", and no cell of the addendum: " + ", ".join(ADDENDUM_CELLS))
    path = path_of(name, root)
    try:
        profile = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise CellError(f"cannot read the profile of the cell {name}: {error}") from None
    check_profile(profile)
    if profile["cell"] != name:
        raise CellError(f"{path.name} holds the profile of the cell {profile['cell']}")
    return profile


def registry(root=None):
    """The profile of every registered cell, by name, in the order of the axis."""
    return {name: load(name, root) for name in CELLS}


# ---------------------------------------------------------------- what follows from a profile
def source_facts(profile, name):
    """What the default entry of one source gives: its pilots, its band and its nominal resolution."""
    entry, scs_hz = profile["sources"][name], 1000 * profile["carrier"]["scs_khz"]
    elements = source_elements(entry)
    span_hz = SUBCARRIERS_PER_RB * entry["band"]["blocks"] * scs_hz
    step = 0
    for segment in entry["segments"]:
        step = gcd(step, segment["step"]) if segment["count"] > 1 else step
    step = step or SUBCARRIERS_PER_RB
    slot_s = 1e-3 * 15 / profile["carrier"]["scs_khz"]
    period_s = entry["period_slots"] * slot_s
    wavelength = SPEED_OF_LIGHT_M_S / profile["carrier"]["carrier_hz"]
    return {"source": name, "link_direction": entry["link_direction"], "slot": entry["slot"],
            "symbols": sorted({symbol for symbol, _ in elements}), "pilots_per_occasion": len(elements),
            "blocks": entry["band"]["blocks"], "occupied_hz": span_hz, "delay_bin_ns": 1e9 / span_hz,
            "subcarrier_step": step, "unambiguous_delay_us": 1e6 / (step * scs_hz),
            "occasions_per_second": 1.0 / period_s, "unambiguous_doppler_hz": 0.5 / period_s,
            "unambiguous_path_rate_m_s": 0.5 * wavelength / period_s, "mask_sha256": mask_sha256(entry)}


def srs_facts(profile):
    """The default SRS entry of a profile: its sounding band, its pilots and the length of its sequence."""
    entry = profile["sources"]["srs"]
    made = entry["configuration"]
    blocks = srs_blocks(made["configuration_index"])
    pilots = blocks * SUBCARRIERS_PER_RB // made["comb_size"]
    length = next(number for number in range(pilots, 1, -1) if is_prime(number))
    facts = source_facts(profile, "srs")
    return dict(facts, c_srs=made["configuration_index"], b_srs=made["bandwidth_index"], sounding_blocks=blocks,
                pilots=pilots, zadoff_chu_length=length, baseline_refusal=srs_baseline_refusal(entry))


def derived(profile):
    """The numbers that follow from a profile. A grant, a set and a plan of the cell must reproduce them."""
    carrier, antennas, dmrs = profile["carrier"], profile["antennas"], profile["pusch"]["dmrs"]
    blocks, rx, scs_hz = carrier["grid_size_rb"], antennas["rx_ports"], 1000 * carrier["scs_khz"]
    subcarriers = SUBCARRIERS_PER_RB * blocks
    symbols = len(dmrs["symbols"])
    pilots = subcarriers // 2  # configuration type 1: every second subcarrier of a port
    estimate = symbols * blocks * rx * SUBCARRIERS_PER_RB
    grid = rx * SYMBOLS_PER_SLOT * subcarriers
    channel = rx * antennas["tx_ports"] * SYMBOLS_PER_SLOT * subcarriers
    pattern = profile["tdd"]["pattern"]
    return {
        "cell": profile["cell"], "blocks": blocks, "subcarriers": subcarriers, "occupied_hz": subcarriers * scs_hz,
        "delay_bin_ns": 1e9 / (subcarriers * scs_hz), "fft_size": carrier["fft_size"],
        "sample_rate_hz": carrier["fft_size"] * scs_hz, "slot_us": 1000.0 * 15 / carrier["scs_khz"],
        "tdd_period_slots": len(pattern), "tdd_period_ms": len(pattern) * 15 / carrier["scs_khz"],
        "uplink_slots_per_period": len(profile["tdd"]["ul_slots"]),
        "dmrs_symbols": symbols, "pilots_per_dmrs_symbol": pilots, "unambiguous_delay_us": 1e6 / (2 * scs_hz),
        "o2": {"shape": [rx, symbols, pilots], "values": rx * symbols * pilots,
               "bytes": rx * symbols * pilots * BYTES["complex64"]},
        "o3": {"shape": [symbols, blocks, rx, SUBCARRIERS_PER_RB], "values": estimate,
               "bytes_fp16": estimate * BYTES["complex_fp16"], "bytes_complex64": estimate * BYTES["complex64"]},
        "grid": {"shape": [rx, SYMBOLS_PER_SLOT, subcarriers], "values": grid,
                 "bytes_stored": grid * BYTES["complex_bf16"], "bytes_complex64": grid * BYTES["complex64"]},
        "window": {"slots": WINDOW_SLOTS, "estimates": WINDOW_SLOTS * estimate},
        # One opportunity of a stored pair: the channel of both members and the noise they share, as complex64.
        "episode": {"h_bytes_per_opportunity": channel * BYTES["complex64"],
                    "w_bytes_per_opportunity": grid * BYTES["complex64"],
                    "bytes_per_opportunity": (2 * channel + grid) * BYTES["complex64"]},
        "sources": {name: source_facts(profile, name) for name in SOURCES},
    }


# ---------------------------------------------------------------- which cell a record names
def of_carrier(scs_khz, grid_size_rb, carrier_hz, profiles):
    """The cell with this numerology, block count and carrier frequency, or None."""
    for name, profile in profiles.items():
        carrier = profile["carrier"]
        if (carrier["scs_khz"], carrier["grid_size_rb"], carrier["carrier_hz"]) == (scs_khz, grid_size_rb, carrier_hz):
            return name
    return None


def of_grant(grant, profiles):
    """The cell that a grant record names by its carrier. grant is a pusch-grant/v1 object."""
    try:
        carrier = grant["carrier"]
        found = of_carrier(carrier["scs_khz"], carrier["grid_size_rb"], carrier["carrier_hz"], profiles)
    except (KeyError, TypeError):
        raise CellError("a grant record names its cell by its carrier: scs_khz, grid_size_rb and carrier_hz") from None
    if found is None:
        raise CellError(f"the grant {grant.get('grant_id')!r} lies on a carrier of {carrier['grid_size_rb']} blocks at "
                        f"{carrier['scs_khz']} kHz and {carrier['carrier_hz']} Hz, which is no registered cell")
    return found


def of_support(support, profiles):
    """The cell that a pilot support names: the positions of a window, on the comb or on every subcarrier."""
    try:
        count, step = support["subcarriers"], support["subcarrier_step"]
        first, rx = support.get("first_subcarrier", 0), support.get("rx")
    except (KeyError, TypeError, AttributeError):
        raise CellError("a support names its subcarriers and its subcarrier step") from None
    if type(count) is not int or type(step) is not int or step < 1 or type(first) is not int:
        raise CellError("a support names its subcarriers and its subcarrier step as integers")
    found = [name for name, profile in profiles.items()
             if first + count * step <= SUBCARRIERS_PER_RB * profile["carrier"]["grid_size_rb"]
             and first + count * step > SUBCARRIERS_PER_RB * profile["carrier"]["grid_size_rb"] - step
             and (rx is None or rx == profile["antennas"]["rx_ports"])]
    if len(found) != 1:
        raise CellError(f"a support of {count} positions at step {step} from subcarrier {first} spans the grid of no "
                        "registered cell" if not found else
                        f"a support of {count} positions at step {step} spans the grid of {' and of '.join(found)}")
    return found[0]


def of_record(record, profiles):
    """The cell that a record names: by its key cell, by its carrier, by its grant or by its pilot support.

    A record of the study carries the key cell. A grant record carries a carrier. An episode entry
    and an episode set carry their grant. An artifact, a plan and an engine carry the support of
    the windows they read, as input.spec.support, as support or as input.support.
    """
    if not isinstance(record, dict):
        raise CellError("a record that names a cell is an object")
    if isinstance(record.get("cell"), str):
        if record["cell"] not in profiles:
            raise CellError(f"the cell {record['cell']!r} is no registered cell: " + ", ".join(profiles))
        return record["cell"]
    if isinstance(record.get("cell_profile"), str):
        return of_record({"cell": record["cell_profile"]}, profiles)
    if isinstance(record.get("carrier"), dict):
        return of_grant(record, profiles)
    if isinstance(record.get("grant"), dict):
        return of_grant(record["grant"], profiles)
    made = record.get("input") if isinstance(record.get("input"), dict) else {}
    spec = made.get("spec") if isinstance(made.get("spec"), dict) else {}
    for support in (record.get("support"), made.get("support"), spec.get("support")):
        if isinstance(support, dict):
            return of_support(support, profiles)
    raise CellError("the record names no cell: it holds no key cell, no carrier, no grant and no pilot support")


def require(cell, record, what, profiles=None):
    """Refuse a record on another cell than the one it was made for. Both cells are named.

    what says what the record is, for the refusal: "the artifact cusense-o3", "the grant record".
    Returns the cell.
    """
    profiles = registry() if profiles is None else profiles
    if cell not in profiles:
        raise CellError(f"the cell {cell!r} is no registered cell: " + ", ".join(profiles))
    made_for = of_record(record, profiles)
    if made_for != cell:
        raise CellError(f"{what} was made for the cell {made_for} and is offered to the cell {cell}: a record names "
                        "its cell and is refused on another")
    return cell


def default_grant(profile, grant):
    """What a grant of a cell shares with the PUSCH layout of its profile. Empty: it is the default grant.

    Returns the names of the properties in which the grant departs from the layout: the full band,
    the MCS, the DM-RS layout, the receive ports. A grant on another carrier is refused.
    """
    name = of_grant(grant, {profile["cell"]: profile})
    carrier, pusch = profile["carrier"], profile["pusch"]
    differs = []
    if (grant["bwp"]["start_rb"], grant["bwp"]["size_rb"], grant["allocation"]["prb_start"],
            grant["allocation"]["prb_count"]) != (0, carrier["grid_size_rb"], 0, carrier["grid_size_rb"]):
        differs.append("band")
    if (grant["allocation"]["mapping_type"], grant["allocation"]["symbol_start"],
            grant["allocation"]["symbol_count"]) != (pusch["mapping_type"], pusch["symbol_start"], pusch["symbol_count"]):
        differs.append("symbols")
    if grant["mcs"] != pusch["mcs"]:
        differs.append("mcs")
    if any(grant["dmrs"][key] != pusch["dmrs"][key] for key in DMRS_FIELDS if key != "scrambling_id"):
        differs.append("dmrs")
    if grant["rx_ports"] != list(range(profile["antennas"]["rx_ports"])):
        differs.append("rx_ports")
    if grant["carrier"]["n_cell_id"] != carrier["n_cell_id"]:
        differs.append("n_cell_id")
    return name, differs


def one_factor(first, second):
    """The keys of the carrier, the TDD pattern, the array and the PUSCH layout in which two profiles differ."""
    found = []
    for part in ("carrier", "tdd", "antennas", "pusch"):
        for key in sorted(set(first[part]) | set(second[part])):
            if first[part].get(key) != second[part].get(key):
                found.append(f"{part}.{key}")
    return found


def summary(profile):
    """What a second reader is shown of one profile."""
    made = derived(profile)
    return {"schema": SCHEMA, "cell": profile["cell"], "status": profile["status"],
            "sha256": profile_sha256(profile), "derived": made, "srs": srs_facts(profile)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="The registered cells and what follows from their profiles.")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="print what follows from the profile of one cell")
    show.add_argument("cell", choices=CELLS)
    commands.add_parser("check", help="validate every registered profile and name the keys in which they differ")
    args = parser.parse_args(argv)
    try:
        if args.command == "show":
            print(json.dumps(summary(load(args.cell)), indent=2, sort_keys=True))
            return 0
        profiles = registry()
        for name, profile in profiles.items():
            made = derived(profile)
            print(f"{name}: {made['blocks']} blocks, {made['subcarriers']} subcarriers, "
                  f"{made['occupied_hz'] / 1e6:.2f} MHz, FFT {made['fft_size']}, {len(SOURCES)} sources, "
                  f"profile {profile_sha256(profile)[:16]}")
        first, second = (profiles[name] for name in CELLS)
        print("the two cells differ in: " + ", ".join(one_factor(first, second)))
        return 0
    except CellError as error:
        print(f"cell: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
