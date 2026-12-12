"""An episode as the input of the Aerial Framework's PUSCH receiver (implementation index I-10, selector framework_pusch).

The record aerial-stimulus/v1 of Sprint 10.2, in the layout that the workshop paper needs: for
each opportunity of an episode entry the received grid of Sprint 2.3, Y = g (H X + W), in the
layout that the engine of the pinned Framework reads, beside the parameters that its receiver
takes from the grant. The label of every stimulus written here is tv_direct: the pipeline is fed
at its input tensor, no emulator plays the vector and no fronthaul is exercised.

  grid      the engine reads (n_rxant, n_sym, n_sc, 2) in IEEE half precision, real and imaginary
            part interleaved, in C order. The receiver of DeepSig-OCUDU stores its grid as complex
            bf16, eight significant bits. The export forms the stored grid by the arithmetic of
            the channel application (ocudu_cuda_isac.episodes.stage_views.grid_values), makes the
            cast to half precision once and stores its result, so that every container reads the
            same bytes. A value of eight significant bits is exact in half precision down to
            2**-14; below it the cast rounds, and the export counts where it did
  receiver  the static arguments of the Framework's inner receiver that follow from the grant, the
            parameters of its NumPy outer receiver, and those that its C++ runtime forms its
            outer receiver from. The channel filter is no part of a stimulus: it is an entry of
            the rows and a constant of an engine
  refusals  the JAX receiver of the pin generates its DM-RS for a grid of 3,276 subcarriers and
            reads a type-1 DM-RS of one port on the whole grid, without data on a DM-RS symbol.
            A grant that it cannot read is refused here, before a grid is written. What the
            constants of its C++ runtime do not hold is named by runtime_refusals
  unity     the vector that proves a stimulus: the transmit grid of a grant on every receive
            antenna, with a gain of one and no noise. The Framework's receiver returns the
            original transport block for it, or the export is at fault

A stimulus carries no label, no position and no stored channel: it is what a receiver is handed.
The record and its checks need the standard library alone; forming and reading a grid needs NumPy.

    python scripts/export_aerial_stimulus.py --help
"""

import hashlib
import json
from pathlib import Path
import re

from . import grant as grants

SCHEMA = "aerial-stimulus/v1"
LABEL = "tv_direct"
RECORD_FILE = "stimulus.json"
GRID_DIR = "grids"
SOURCE_DIR = "sources"
# The sensing source of a grant, as its store entry holds it: what the importer forms the pilot support from.
SOURCE_FILES = {"source": "source.json", "pilot_index": "pilot_index.npy", "pilot_ref": "pilot_ref.npy"}
TB_FILE = "tb.bin"
GRID_AXES = ["rx_antenna", "symbol", "subcarrier", "real_imag"]
GRID_DTYPE = "<f2"
KINDS = ("entries", "unity")
# What the pinned Framework (v0.1.0, ec862e6dc4a8) is built on, each read in the file that uses it.
FRAMEWORK = {
    "subcarriers": 3276,       # ran/py/src/ran/trt_plugins/dmrs: the DM-RS plugin dmrs_3276
    "blocks": 273,             # ran/runtime/common/ran_common.hpp: NUM_PRBS_SUPPORTED
    "symbols": 14,             # the same file: OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX
    "scs_khz": 30,             # docs/tutorials/src: the receiver is lowered at 273 blocks and 30 kHz
    "rww_regularizer_val": 1e-8,   # ran/py/tests/phy/jax/pusch/test_pusch_inner_receiver.py
    "apply_cov_shrinkage": True,   # the same fixture
    "max_ldpc_iterations": 10,     # the iteration bound that this export hands the NumPy decoder
}
# The constants that dimension the C++ runtime of the pin (ran/runtime/common/ran_common.hpp), by the field of a
# grant that each bounds. A grant beyond one of them is refused before a launch, with the constant and both values.
RUNTIME_CONSTANTS = (
    ("MAX_UL_LAYERS", 1, "layers"),
    ("MAX_ANTENNAS", 4, "rx_ports"),
    ("NUM_PRBS_SUPPORTED", 273, "blocks"),
    ("MAX_NUM_TBS", 1, "transport_blocks"),
    ("MAX_UES_PER_SLOT", 1, "users"),
    ("MAX_QAM_BITS", 8, "qam_bits"),
)
# What the inner-receiver module of the runtime declares for its soft bits (ran/runtime/pusch/lib/src/
# inner_rx_module.cpp): (14 - MAX_DMRS_OFDM_SYMBOLS, 12 n_prb, MAX_UL_LAYERS, MAX_QAM_BITS). An engine of another
# grant returns another tensor. Whether the module carries it is shown by a decode and by nothing else.
RUNTIME_SOFT_BITS = {"data_symbols": 13, "qam_bits": 8, "dmrs_symbols": 1}
# The limited buffer that the receiver of DeepSig-OCUDU decodes with (include/ocudu/ran/sch/sch_constants.h of
# the pin: tbs_lbrm_default), in bytes. It binds no code block of a grant of the study, and the record says so.
TBS_LBRM_BYTES = 159749
# The lifting sizes of TS 38.212 Table 5.3.2-1, by set index.
LIFTING_SETS = ((2, 4, 8, 16, 32, 64, 128, 256), (3, 6, 12, 24, 48, 96, 192, 384), (5, 10, 20, 40, 80, 160, 320),
                (7, 14, 28, 56, 112, 224), (9, 18, 36, 72, 144, 288), (11, 22, 44, 88, 176, 352),
                (13, 26, 52, 104, 208), (15, 30, 60, 120, 240))
HALF_MAX = 65504.0
HALF_MIN_NORMAL = 2.0 ** -14
NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
RECORD_FIELDS = ("schema", "stimulus_id", "label", "fronthaul", "cell", "carrier", "grid", "gain", "source", "grants",
                 "opportunities", "counts", "sha256")
OPPORTUNITY_FIELDS = ("sequence", "opportunity_id", "realization_id", "episode_key", "opportunity_key", "index",
                      "grant_id", "sfn", "slot", "file", "sha256", "cast")


class StimulusError(ValueError):
    """A stimulus cannot be written, or one that was written is refused. The message says why."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def opaque_key(text):
    """The leading 64 bits of the SHA-256 of a text: the join key that an observation record carries."""
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


# ---------------------------------------------------------------- what the receiver takes from the grant
def ldpc_parameters(tbs_bits, rate_x1024):
    """The code of one transport block by TS 38.212 5.2.2 and 6.2.2, in exact arithmetic.

    Returns the base graph, the code blocks C, the bits of a code block before the filler K', the
    lifting size Zc with its set index, the size of a code block K, the filler bits F and the
    length N of the mother code.
    """
    coding = grants.coding(tbs_bits, rate_x1024)
    first = coding["ldpc_base_graph"] == "BG1"
    total, blocks = tbs_bits + coding["tb_crc_bits"], coding["codeblocks"]
    with_crc = total + (24 * blocks if blocks > 1 else 0)
    if with_crc % blocks:
        raise StimulusError(f"a transport block of {tbs_bits} bits does not divide into {blocks} code blocks: it is no "
                            "transport block size of TS 38.214")
    k_prime = with_crc // blocks
    columns = 22 if first else (10 if total > 640 else 9 if total > 560 else 8 if total > 192 else 6)
    sizes = [size for sizes in LIFTING_SETS for size in sizes if columns * size >= k_prime]
    if not sizes:
        raise StimulusError(f"no lifting size holds a code block of {k_prime} bits")
    zc = min(sizes)
    k = (22 if first else 10) * zc
    return {"base_graph": 1 if first else 2, "tb_crc_bits": coding["tb_crc_bits"], "codeblocks": blocks,
            "k_prime": k_prime, "zc": zc, "set_index": next(i for i, sizes in enumerate(LIFTING_SETS) if zc in sizes),
            "k": k, "filler": k - k_prime, "n": (66 if first else 50) * zc}


def framework_refusal(grant):
    """Why the JAX receiver of the pinned Framework cannot read a grant, or None where it can."""
    dmrs = grant.dmrs
    if (grant.grid_subcarriers, grant.scs_khz) != (FRAMEWORK["subcarriers"], FRAMEWORK["scs_khz"]):
        return (f"the grant {grant.grant_id} lies on a grid of {grant.grid_subcarriers} subcarriers at {grant.scs_khz} "
                f"kHz, and the receiver of the pinned Framework is built on {FRAMEWORK['subcarriers']} subcarriers at "
                f"{FRAMEWORK['scs_khz']} kHz")
    if (grant.crb_start, grant.prb_count) != (0, FRAMEWORK["blocks"]):
        return (f"the grant {grant.grant_id} allocates {grant.prb_count} blocks from block {grant.crb_start}: the "
                f"receiver of the pinned Framework forms its DM-RS reference for the {FRAMEWORK['blocks']} blocks of "
                "the whole grid")
    if (grant.symbol_start, grant.symbol_count) != (0, FRAMEWORK["symbols"]):
        return f"the grant {grant.grant_id} does not allocate the whole slot, which the inner receiver demaps"
    if grant.layers != 1 or dmrs["ports"] != [0] or dmrs["config_type"] != 1 or dmrs["length"] != 1:
        return f"the grant {grant.grant_id} is not one layer on DM-RS port 0 of a single-symbol type-1 DM-RS"
    if dmrs["cdm_groups_without_data"] != 2:
        return (f"the grant {grant.grant_id} leaves {dmrs['cdm_groups_without_data']} CDM group without data: the "
                "inner receiver of the pin demaps no data on a DM-RS symbol")
    return None


def receiver_parameters(grant):
    """What the Framework's receiver takes from one grant: {"inner", "outer", "runtime", "convention"}.

    inner is the static arguments of ran.phy.jax.pusch.pusch_inner_rx but its channel filter,
    outer the fields of ran.phy.numpy.pusch.outer_receiver.OuterRxParams, and runtime what the
    C++ runtime forms its PuschOuterRxParams from. convention states the one difference of
    amplitude between the two stacks. A grant that the receiver cannot read is refused.
    """
    refusal = framework_refusal(grant)
    if refusal:
        raise StimulusError(refusal)
    dmrs, derived = grant.dmrs, grant.derived()
    code = ldpc_parameters(grant.tbs_bits, grant.rate_x1024)
    symbols = list(dmrs["symbols"])
    data = [symbol for symbol in range(FRAMEWORK["symbols"]) if symbol not in symbols]
    groups = dmrs["cdm_groups_without_data"]
    nref = (3 * 8 * TBS_LBRM_BYTES) // (2 * code["codeblocks"])
    inner = {"slot_number": grant.slot, "n_dmrs_id": dmrs["scrambling_id"],
             "rww_regularizer_val": FRAMEWORK["rww_regularizer_val"], "start_prb": grant.crb_start, "nl_offset": 0,
             "scids": [dmrs["n_scid"]], "apply_cov_shrinkage": FRAMEWORK["apply_cov_shrinkage"],
             "qam_bits": grant.bits_per_symbol, "dmrs_sym_idxs": symbols, "data_sym_idxs": data,
             "dmrs_port_nums": [0], "layer2ue": [0], "n_prb": grant.prb_count, "n_ue": 1,
             "n_f": grant.grid_subcarriers, "n_t": FRAMEWORK["symbols"], "energy": float(groups)}
    outer = {"n_id": grant.n_id, "n_rnti": grant.rnti, "bgn": code["base_graph"], "c": code["codeblocks"],
             "k": code["k"], "f": code["filler"], "k_prime": code["k_prime"], "zc": code["zc"], "nl": grant.layers,
             "rv_idx": 0, "nref": nref, "g": derived["coded_bits"], "i_ls": code["set_index"] + 1,
             "max_num_itr_cbs": FRAMEWORK["max_ldpc_iterations"],
             "crc_name": "24A" if code["tb_crc_bits"] == 24 else "16"}
    runtime = {"tb_size_bits": grant.tbs_bits, "code_rate_x1024": grant.rate_x1024,
               "rate_matching_length": derived["coded_bits"], "rv": 0, "mod_order": grant.bits_per_symbol,
               "n_dmrs_cdm_grps_no_data": groups, "ndi": 1, "num_layers": grant.layers,
               "scrambling_init": (grant.rnti << 15) + grant.n_id, "rx_ports": len(grant.rx_ports),
               "dmrs_symbols": len(symbols), "data_symbols": len(data)}
    return {"inner": inner, "outer": outer, "runtime": runtime,
            "convention": {
                "dmrs_amplitude_grant": derived["tx_scale"]["dmrs_amplitude"],
                "dmrs_amplitude_framework": float(groups) ** 0.5,
                "limited_buffer": {"tbs_lbrm_bytes": TBS_LBRM_BYTES, "nref": nref, "n": code["n"],
                                   "binds": nref < code["n"]},
                "note": "the grant boosts its DM-RS by the 3 dB of TS 38.214 Table 6.2.2-1, 10**(3/20), and the "
                        "Framework divides its matched filter by sqrt(energy): the two least squares differ by that "
                        "real factor, the amplitude of the grant over sqrt(energy), and the control of the port "
                        "declares it"}}


def runtime_refusals(parameters):
    """What a constant of the C++ runtime of the pin does not hold of a grant: a list of refusals, each with the
    constant and both values. parameters is receiver_parameters(grant)."""
    inner, runtime = parameters["inner"], parameters["runtime"]
    values = {"layers": runtime["num_layers"], "rx_ports": runtime["rx_ports"], "blocks": inner["n_prb"],
              "transport_blocks": 1, "users": inner["n_ue"], "qam_bits": inner["qam_bits"]}
    return [f"{name} of the pinned runtime is {limit}, and the grant has {values[field]} {field.replace('_', ' ')}"
            for name, limit, field in RUNTIME_CONSTANTS if values[field] > limit]


def runtime_open(parameters):
    """What the runtime of the pin declares otherwise than an engine of this grant returns. No refusal: it is
    not assumed either way, and the decode through the C++ pipeline shows it."""
    inner, runtime = parameters["inner"], parameters["runtime"]
    found = []
    if runtime["dmrs_symbols"] != RUNTIME_SOFT_BITS["dmrs_symbols"]:
        found.append(f"the grant has {runtime['dmrs_symbols']} DM-RS symbols and {runtime['data_symbols']} data symbols, "
                     f"and the inner-receiver module declares the soft bits of {RUNTIME_SOFT_BITS['data_symbols']} "
                     f"data symbols (MAX_DMRS_OFDM_SYMBOLS is {RUNTIME_SOFT_BITS['dmrs_symbols']})")
    if inner["qam_bits"] != RUNTIME_SOFT_BITS["qam_bits"]:
        found.append(f"an engine of this grant returns {inner['qam_bits']} soft bits per resource element, and the "
                     f"inner-receiver module declares {RUNTIME_SOFT_BITS['qam_bits']} (MAX_QAM_BITS)")
    return found


# ---------------------------------------------------------------- the cast
def to_half(values):
    """A complex64 grid [rx, symbol, subcarrier] as the engine reads it: (float16 [rx, symbol, subcarrier, 2], counts).

    The counts say what the cast did: how many parts it changed, how many nonzero parts lie
    under the normal range of half precision, and how many became zero. A part beyond the range
    of half precision is refused: such a grid is no input of the receiver.
    """
    import numpy as np

    values = np.ascontiguousarray(values, dtype="<c8")
    if values.ndim != 3:
        raise StimulusError(f"a grid is [rx, symbol, subcarrier], and this array has {values.ndim} axes")
    parts = values.view("<f4").reshape(values.shape + (2,))
    if not np.isfinite(parts).all() or float(np.abs(parts).max(initial=0.0)) > HALF_MAX:
        raise StimulusError("the grid holds a part that is not finite or lies beyond the range of half precision")
    made = parts.astype(GRID_DTYPE)
    back = made.astype("<f4")
    small = (parts != 0) & (np.abs(parts) < HALF_MIN_NORMAL)
    return made, {"parts": int(parts.size), "inexact": int((back != parts).sum()), "subnormal": int(small.sum()),
                  "to_zero": int(((made == 0) & (parts != 0)).sum())}


def from_half(data, shape):
    """The grid of a stimulus file as complex64 [rx, symbol, subcarrier]. shape is that of the record."""
    import numpy as np

    count = 1
    for size in shape:
        count *= size
    if len(data) != 2 * count:
        raise StimulusError(f"a grid of the shape {list(shape)} holds {2 * count} bytes, and the file {len(data)}")
    parts = np.frombuffer(data, dtype=GRID_DTYPE).astype("<f4").reshape(tuple(shape))
    return (parts[..., 0] + 1j * parts[..., 1]).astype("<c8")


# ---------------------------------------------------------------- export
def _grant_of(item):
    """The verified store entry behind one grant of a channel plan."""
    directory = Path(item["x"]["path"]).parent
    try:
        store = grants.open_store(directory)
    except grants.GrantError as error:
        raise StimulusError(f"the grant {item['grant_id']} has no usable store entry at {directory}: {error}") from None
    if store.manifest["files"].get("x.npy", {}).get("sha256") != item["x"]["sha256"]:
        raise StimulusError(f"the transmit grid of the grant {item['grant_id']} does not have the hash its plan binds")
    return store


def _grant_record(staging, grant_id, store, x_sha256, record_sha256):
    """The grant of a stimulus: its hashes, its receiver parameters, and a copy of its sensing source.

    The copy makes a stimulus whole for the importer on a host that holds no store: the pilot
    support of an imported record is formed from these three files, each against its hash.
    """
    grant = store.grant
    sensing = {"antenna_map": list(range(len(grant.rx_ports)))}
    (staging / SOURCE_DIR / grant_id).mkdir(parents=True)
    for key, name in SOURCE_FILES.items():
        data = (Path(store.directory) / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != store.manifest["files"][name]["sha256"]:
            raise StimulusError(f"{name} of the grant {grant_id} does not have the hash its store names")
        (staging / SOURCE_DIR / grant_id / name).write_bytes(data)
        sensing[key] = {"file": f"{SOURCE_DIR}/{grant_id}/{name}", "sha256": hashlib.sha256(data).hexdigest()}
    # The transport block, for the payload comparison of a receiver that is handed the stimulus and no store.
    (staging / SOURCE_DIR / grant_id / TB_FILE).write_bytes(bytes(grant.tb))
    return {"record_sha256": record_sha256, "slot": grant.slot, "x_sha256": x_sha256,
            "tb_sha256": hashlib.sha256(grant.tb).hexdigest(), "tb_bytes": len(grant.tb),
            "tb_file": f"{SOURCE_DIR}/{grant_id}/{TB_FILE}",
            "rx_ports": list(grant.rx_ports), "receiver": receiver_parameters(grant), "sensing": sensing}


def _carrier(cell, grant, rx_ports):
    return {"scs_khz": grant.scs_khz, "grid_size_rb": grant.grid_size_rb, "subcarriers": grant.grid_subcarriers,
            "symbols": grants.SYMBOLS_PER_SLOT, "rx_ports": rx_ports, "carrier_hz": grant.carrier_hz, "cell": cell}


def _finish(directory, staging, record):
    record["counts"] = {
        "opportunities": len(record["opportunities"]), "grants": len(record["grants"]),
        "slots": sorted({item["slot"] for item in record["opportunities"]}),
        "bytes": record["grid"]["bytes"] * len(record["opportunities"]),
        "cast": {name: sum(item["cast"][name] for item in record["opportunities"])
                 for name in ("parts", "inexact", "subnormal", "to_zero")}}
    record["sha256"] = sha256_of({key: value for key, value in record.items() if key != "sha256"})
    (staging / RECORD_FILE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")
    staging.rename(directory)
    return record


def _begin(directory, stimulus_id):
    directory = Path(directory)
    if directory.exists():
        raise StimulusError(f"{directory} already exists. A stimulus is never overwritten.")
    if not isinstance(stimulus_id, str) or not NAME.match(stimulus_id):
        raise StimulusError("a stimulus is named by lower-case letters, digits, dots, hyphens and underscores")
    staging = directory.with_name(directory.name + ".partial")
    if staging.exists():
        raise StimulusError(f"{staging} holds what an interrupted export left: remove it, and export again")
    (staging / GRID_DIR).mkdir(parents=True)
    return directory, staging


def _base(stimulus_id, cell, carrier, gain, source):
    shape = [carrier["rx_ports"], carrier["symbols"], carrier["subcarriers"], 2]
    return {"schema": SCHEMA, "stimulus_id": stimulus_id, "label": LABEL,
            "fronthaul": {"layout": LABEL, "compression": "none", "exercised": False,
                          "states": "the pipeline is fed at its input tensor: no emulator plays the vector and no "
                                    "fronthaul was exercised"},
            "cell": cell, "carrier": carrier,
            "grid": {"axes": list(GRID_AXES), "shape": shape, "dtype": GRID_DTYPE, "order": "C",
                     "bytes": 2 * shape[0] * shape[1] * shape[2] * 2,
                     "formed_as": "Y = g (H X + W) as the receiver grid of DeepSig-OCUDU stores it, complex bf16",
                     "cast": "each part to IEEE half precision, nearest even, once, at the export"},
            "gain": gain, "source": source, "grants": {}, "opportunities": []}


def export(plan, directory, stimulus_id, cell, limit=None):
    """Write the stimulus of every opportunity of a channel plan (grid-apply-plan/v1) and return its record.

    plan is the plan that the channel application of DeepSig-OCUDU replayed, as
    ocudu_cuda_isac.episodes.grid_apply writes it: the grid of an opportunity is formed from the
    same H, X, W and gain by the same arithmetic. limit keeps the first opportunities of the
    plan, for a quick check.
    """
    import numpy as np

    from . import episode as episodes
    from . import stage_views as views

    directory, staging = _begin(directory, stimulus_id)
    try:
        gain = plan["gain"]["value"]
        stores = {item["grant_id"]: _grant_of(item) for item in plan["grants"]}
        bound = {item["grant_id"]: item for item in plan["grants"]}
        names = {name: case for case, name in episodes.FILES.items() if case in episodes.CASES}
        entries, owner = {}, {}
        for source in plan["sources"]:
            path = Path(source["h"]["path"])
            if path.name not in names:
                raise StimulusError(f"{path} is no channel array of an episode entry")
            entries.setdefault(str(path.parent), views.Entry(path.parent))
            owner[source["realization_id"]] = (str(path.parent), names[path.name], source)
        first = next(iter(stores.values())).grant
        carrier = _carrier(cell, first, plan["carrier"]["rx_ports"])
        if (plan["carrier"]["symbols"], plan["carrier"]["subcarriers"]) != (carrier["symbols"], carrier["subcarriers"]) \
                or plan["carrier"]["tx_ports"] != 1:
            raise StimulusError("the plan does not replay one transmit port on the carrier grid of its grants")
        record = _base(stimulus_id, cell, carrier, {"value": gain, "source": plan["gain"].get("source")},
                       {"kind": "entries", "channel_plan_sha256": sha256_of(plan), "run_id": plan["run_id"],
                        "realizations": [{"realization_id": source["realization_id"],
                                          "episode_key": opaque_key(source["realization_id"]),
                                          "h_sha256": source["h"]["sha256"], "w_sha256": source["w"]["sha256"],
                                          "episode_id": (source.get("entry") or {}).get("episode_id")}
                                         for source in plan["sources"]]})
        for grant_id, store in sorted(stores.items()):
            record["grants"][grant_id] = _grant_record(staging, grant_id, store, bound[grant_id]["x"]["sha256"],
                                                       bound[grant_id]["record_sha256"])
        grids = {grant_id: views.transmit_grid(bound[grant_id]["x"]["path"]) for grant_id in stores}
        chosen = plan["opportunities"] if limit is None else plan["opportunities"][:limit]
        for sequence, item in enumerate(chosen):
            where, case, _ = owner[item["realization_id"]]
            entry = entries[where]
            stored = views.grid_values(np.asarray(entry.h(case, item["index"])), np.asarray(grids[item["grant_id"]])[None],
                                       np.asarray(entry.w(item["index"])), gain)
            record["opportunities"].append(_write(staging, sequence, stored, item, item["realization_id"],
                                                  item["opportunity_id"], carrier))
        for entry in entries.values():
            entry.close()
        return _finish(directory, staging, record)
    except (KeyError, TypeError, IndexError, views.StageViewError) as error:
        raise StimulusError(f"the plan cannot be exported: {error!r}") from None


def _write(staging, sequence, stored, item, realization_id, opportunity_id, carrier):
    if list(stored.shape) != [carrier["rx_ports"], carrier["symbols"], carrier["subcarriers"]]:
        raise StimulusError(f"the grid of the opportunity {opportunity_id} has the shape {list(stored.shape)}")
    half, cast = to_half(stored)
    name = f"{sequence:06d}.f16"
    data = half.tobytes()
    (staging / GRID_DIR / name).write_bytes(data)
    return {"sequence": sequence, "opportunity_id": opportunity_id, "realization_id": realization_id,
            "episode_key": opaque_key(realization_id), "opportunity_key": opaque_key(opportunity_id),
            "index": item["index"], "grant_id": item["grant_id"], "sfn": item["sfn"], "slot": item["slot"],
            "file": f"{GRID_DIR}/{name}", "sha256": hashlib.sha256(data).hexdigest(), "cast": cast}


def export_unity(store_dirs, directory, stimulus_id, cell, noise=None):
    """Write the unity vector of one or more grant stores: the transmit grid on every receive antenna.

    One opportunity per grant, in the order of the slots. The gain is one. Without noise the grid
    is the transmit grid as the receiver stores it, the same on every antenna.

    noise, {"snr_db", "seed"}, gives the unity channel a noise floor: independent complex Gaussian
    noise on every receive antenna, whose variance is the mean power of the occupied elements of
    the transmit grid over 10^(snr_db / 10), drawn from the seed and the position of the grant. A
    receiver that estimates the noise covariance of its antennas needs it: without noise that
    covariance is zero, and the inner receiver of the pinned Framework forms its regularizer in
    half precision, where the value of its fixture, 1e-8, is zero.
    """
    import numpy as np

    from . import stage_views as views

    directory, staging = _begin(directory, stimulus_id)
    try:
        stores = []
        for path in store_dirs:
            try:
                stores.append(grants.open_store(path))
            except grants.GrantError as error:
                raise StimulusError(f"{path} is no usable store entry: {error}") from None
        if not stores or any(store.x is None for store in stores):
            raise StimulusError("a unity vector needs the store entry of a grant with its transmit grid")
        stores.sort(key=lambda store: (store.grant.sfn, store.grant.slot))
        first = stores[0].grant
        carrier = _carrier(cell, first, len(first.rx_ports))
        if noise is not None and (set(noise) != {"snr_db", "seed"} or type(noise["seed"]) is not int
                                  or type(noise["snr_db"]) not in (int, float) or not 0 < noise["snr_db"] <= 80):
            raise StimulusError("the noise floor of a unity vector names snr_db, above 0 and at most 80, and an integer seed")
        record = _base(stimulus_id, cell, carrier, {"value": 1.0, "source": "unity"},
                       {"kind": "unity", "noise": None if noise is None else dict(noise, variance={}),
                        "states": "the transmit grid of each grant on every receive antenna, with a gain of one and "
                                  + ("no noise" if noise is None else
                                     "independent complex Gaussian noise on every antenna at the stated level")})
        for sequence, store in enumerate(stores):
            grant = store.grant
            if _carrier(cell, grant, len(grant.rx_ports)) != carrier:
                raise StimulusError(f"the grant {grant.grant_id} lies on another carrier than {first.grant_id}")
            from . import schedule as schedules
            x_sha256 = store.manifest["files"]["x.npy"]["sha256"]
            record["grants"][grant.grant_id] = _grant_record(staging, grant.grant_id, store, x_sha256,
                                                             schedules.record_sha256(grant.record()))
            x = np.asarray(views.transmit_grid(Path(store.directory) / "x.npy"))
            planes = np.broadcast_to(x[None], (carrier["rx_ports"],) + x.shape)
            w = np.zeros_like(planes)
            if noise is not None:
                occupied = np.abs(x) ** 2
                variance = float(occupied[occupied > 0].mean()) * 10.0 ** (-float(noise["snr_db"]) / 10.0)
                drawn = np.random.default_rng([noise["seed"], sequence]).standard_normal((2,) + planes.shape)
                w = (np.sqrt(variance / 2.0) * (drawn[0] + 1j * drawn[1])).astype(planes.dtype)
                record["source"]["noise"]["variance"][grant.grant_id] = variance
            stored = views.grid_values(np.ones_like(planes), planes, w, 1.0)
            identifier = f"unity.{grant.grant_id}"
            item = {"index": 0, "grant_id": grant.grant_id, "sfn": grant.sfn, "slot": grant.slot}
            record["opportunities"].append(_write(staging, sequence, stored, item, identifier, f"{identifier}.0000",
                                                  carrier))
        return _finish(directory, staging, record)
    except (KeyError, TypeError, views.StageViewError) as error:
        raise StimulusError(f"the unity vector cannot be exported: {error!r}") from None


# ---------------------------------------------------------------- reading
def check_record(record):
    """A stimulus record on its own. Raises StimulusError with the rule. Returns the record."""
    if not isinstance(record, dict) or set(record) != set(RECORD_FIELDS) or record["schema"] != SCHEMA:
        raise StimulusError(f"the record is no {SCHEMA} object with exactly its fields")
    if record["sha256"] != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise StimulusError("the record does not have the hash it names")
    fronthaul = record["fronthaul"]
    if record["label"] != LABEL or not isinstance(fronthaul, dict) or fronthaul.get("layout") != LABEL \
            or fronthaul.get("exercised") is not False:
        raise StimulusError(f"a stimulus of this step carries the label {LABEL}: no fronthaul was exercised")
    grid, carrier = record["grid"], record["carrier"]
    shape = [carrier["rx_ports"], carrier["symbols"], carrier["subcarriers"], 2]
    if grid["axes"] != GRID_AXES or grid["shape"] != shape or grid["dtype"] != GRID_DTYPE or grid["order"] != "C" \
            or grid["bytes"] != 2 * shape[0] * shape[1] * shape[2] * 2:
        raise StimulusError("the grid is not half precision in the layout (n_rxant, n_sym, n_sc, 2) of its carrier")
    if record["cell"] != carrier["cell"] or not isinstance(record["cell"], str):
        raise StimulusError("a stimulus names one cell")
    if record["source"].get("kind") not in KINDS:
        raise StimulusError("a stimulus is formed from episode entries or is a unity vector")
    grants_held = record["grants"]
    if not isinstance(grants_held, dict) or not grants_held:
        raise StimulusError("a stimulus holds the grants of its opportunities")
    for name, item in grants_held.items():
        if not SHA256.match(str(item.get("record_sha256"))) or not SHA256.match(str(item.get("tb_sha256"))) \
                or set(item.get("receiver") or {}) != {"inner", "outer", "runtime", "convention"}:
            raise StimulusError(f"the grant {name} names no record, no transport block or no receiver parameters")
        if item["receiver"]["inner"]["slot_number"] != item["slot"]:
            raise StimulusError(f"the grant {name} names another slot than its receiver parameters")
        sensing = item.get("sensing")
        if not isinstance(sensing, dict) or set(sensing) != set(SOURCE_FILES) | {"antenna_map"} \
                or any(not SHA256.match(str((sensing[key] or {}).get("sha256"))) for key in SOURCE_FILES) \
                or sorted(sensing["antenna_map"]) != list(range(len(item.get("rx_ports") or []))):
            raise StimulusError(f"the grant {name} holds no sensing source with the array element of each receive plane")
    for expected, item in enumerate(record["opportunities"]):
        if not isinstance(item, dict) or set(item) != set(OPPORTUNITY_FIELDS) or item["sequence"] != expected:
            raise StimulusError(f"the opportunity {expected} does not hold exactly its fields, in order")
        if item["grant_id"] not in grants_held or grants_held[item["grant_id"]]["slot"] != item["slot"]:
            raise StimulusError(f"the opportunity {expected} names a grant that the stimulus does not hold in its slot")
        if item["episode_key"] != opaque_key(item["realization_id"]) \
                or item["opportunity_key"] != opaque_key(item["opportunity_id"]) or not SHA256.match(item["sha256"]):
            raise StimulusError(f"the opportunity {expected} carries a key that is not the key of its identifier")
    if record["counts"]["opportunities"] != len(record["opportunities"]) or not record["opportunities"]:
        raise StimulusError("the counts of the record are not those of its opportunities")
    return record


class Stimulus:
    """A stimulus on disk: its record, and the grid of each opportunity."""

    def __init__(self, directory, record):
        self.directory, self.record = Path(directory), record
        self.shape = tuple(record["grid"]["shape"][:3])

    def half(self, sequence):
        """The bytes of one grid as the engine reads them: float16 (n_rxant, n_sym, n_sc, 2)."""
        import numpy as np

        item = self.record["opportunities"][sequence]
        data = (self.directory / item["file"]).read_bytes()
        if len(data) != self.record["grid"]["bytes"]:
            raise StimulusError(f"{item['file']} holds {len(data)} bytes, and the record {self.record['grid']['bytes']}")
        return np.frombuffer(data, dtype=GRID_DTYPE).reshape(tuple(self.record["grid"]["shape"]))

    def sensing(self, grant_id):
        """The sensing source of one grant as a plan binds it: paths, hashes and the antenna map."""
        held = self.record["grants"][grant_id]
        made = {key: {"path": str(self.directory / held["sensing"][key]["file"]), "sha256": held["sensing"][key]["sha256"]}
                for key in SOURCE_FILES}
        return dict(made, grant_id=grant_id, record_sha256=held["record_sha256"],
                    antenna_map=list(held["sensing"]["antenna_map"]))

    def grid(self, sequence):
        """One grid as complex64 [rx, symbol, subcarrier]."""
        item = self.record["opportunities"][sequence]
        return from_half((self.directory / item["file"]).read_bytes(), self.record["grid"]["shape"])


def open_stimulus(directory, verify=True):
    """Read a stimulus and, unless verify is False, compute the hash of every grid again.

    This is how a copy is accepted on another host: both containers are handed the same bytes.
    """
    directory = Path(directory)
    try:
        record = json.loads((directory / RECORD_FILE).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise StimulusError(f"{directory} holds no readable {RECORD_FILE}: {error}") from None
    check_record(record)
    listed = {item["file"] for item in record["opportunities"]}
    held = {f"{GRID_DIR}/{path.name}" for path in (directory / GRID_DIR).iterdir()} if (directory / GRID_DIR).is_dir() \
        else set()
    if listed != held:
        odd = sorted(listed ^ held)[0]
        raise StimulusError(f"the stimulus lists and holds different grids: {odd}")
    for name, grant in record["grants"].items():
        block = directory / str(grant.get("tb_file"))
        if not block.is_file() or file_sha256(block) != grant["tb_sha256"]:
            raise StimulusError(f"the transport block of the grant {name} does not have the hash its record names")
        for key in SOURCE_FILES:
            bound = grant["sensing"][key]
            if not (directory / bound["file"]).is_file() or file_sha256(directory / bound["file"]) != bound["sha256"]:
                raise StimulusError(f"{bound['file']} does not have the hash its record names: the copy is not the export")
    if verify:
        for item in record["opportunities"]:
            if file_sha256(directory / item["file"]) != item["sha256"]:
                raise StimulusError(f"{item['file']} does not have the hash its record names: the copy is not the export")
    return Stimulus(directory, record)


def engine_refusal(record, engine_cell, engine_slots):
    """Why a set of engines cannot replay a stimulus, or None. engine_slots is the slot indices that hold an engine.

    A vector whose cell differs from the cell of an engine is refused with both names, and so is
    one whose slot index has no engine: the slot number is a constant of an engine.
    """
    if record["cell"] != engine_cell:
        return (f"the stimulus {record['stimulus_id']} is of the cell {record['cell']}, and the engines of the cell "
                f"{engine_cell}")
    missing = sorted(set(record["counts"]["slots"]) - set(engine_slots))
    if missing:
        return (f"the stimulus {record['stimulus_id']} holds the slot index {missing[0]}, which has no engine: the "
                f"engines hold {', '.join(str(slot) for slot in sorted(engine_slots)) or 'none'}")
    return None
