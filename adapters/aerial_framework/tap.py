"""The tap on the channel estimator and the inner receiver of the pinned Aerial Framework (implementation index I-10).

Run in the Framework's container, in the Python environment that its build makes, on the copy of
the pinned tree. No file of the Framework is edited and nothing of this repository is imported:
the two sides exchange files. The Framework's inner receiver returns the soft bits, the
post-equalization noise variance and the SINR, and no channel estimate. Its channel estimator, a
function of its own, forms three:

  matched_filter   y conj(x) / sqrt(energy) on the comb, for each DM-RS symbol: the counterpart of
                   the stage O2. The estimator forms it and does not return it, so the tap forms
                   it by the functions that the estimator calls, in its order
  filtered         the estimate of each DM-RS symbol on the comb behind the channel filter: the
                   executed estimate of the Framework. It is not interpolated in frequency
  interpolated     one estimate per slot, averaged over the DM-RS symbols and interpolated to every
                   subcarrier: what the equalizer reads

pusch_tap() calls the Framework's pusch_inner_rx and channel_estimator as they are and returns
their outputs beside the matched filter. It is lowered by the Framework's own route, jax.jit with
its static arguments, jax.export and ran.mlir_trt_wrapper.compile, into one engine for each
uplink slot index: the slot number is a constant of an engine. The same function called without
lowering is the reference arm of an engine. Under identity_filter the filtered estimate is the
matched filter, which holds the tap's copy of the matched filter to the estimator's own.

The timed engine of the workshop paper is not the tap: it is the Framework's pusch_inner_rx,
unchanged, lowered by the same route at TensorRT builder level 5 (receiver_function).

The engine of a grant of the study on the C++ pipeline of the pin is that receiver with its soft
bits written in the layout that the inner-receiver module of the pin declares (module_receiver).
The module declares its soft bits from constants of the runtime, 13 data symbols of 8 bits, and
hands that layout to the derate matcher of cuPHY, which reads 8 soft bits for every resource
element whatever the modulation (QAM_STRIDE of cuphy.h). The receiver of the pin returns the
data symbols and the bits of its grant, 12 of 4 for the grant of the study. The runtime does not
compare the two shapes: an engine that returns another one is read at the wrong places, and its
block fails its CRC. module_receiver fills the shape of the grant up to the declared one with
zeros, behind the receiver and inside the engine, so that the engine returns what the module
declares. No file of the pin is edited, and no soft bit of the receiver is changed.

The fourth filter of the pin, ai_tukey_filter, needs a trained model. A trained configuration is an
entry of this adapter under a name of its own (implementation index I-18, filter_entries.py): the
name is mapped to the method ai_tukey_filter of the pin, and its configuration is the one that the
pin reads from the model directory of the entry, with both files of the model held to the hashes of
its record first. FILTERS stays the three filters of step I-10, whose configurations and static
arguments are what they were.

ASCII only. Python 3.12, as the Framework pins it.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import filter_entries  # noqa: E402 - the entries of the trained filter lie beside this file

OUTPUTS = ("llr", "post_eq_noise_var_db", "post_eq_sinr_db", "matched_filter", "filtered", "interpolated")
RECEIVER_OUTPUTS = OUTPUTS[:3]
ESTIMATES = OUTPUTS[3:]
FILTERS = ("free_energy_filter", "weighted_threshold_filter", "identity_filter")
# The configuration of each channel filter is that of the fixtures of the pin
# (ran/py/tests/phy/jax/pusch/test_pusch_inner_receiver.py and test_channel_estimation.py).
FILTER_CONFIGS = {
    "free_energy_filter": {"fft_size": 2048, "alpha": 2.0, "tau_min": 0, "tau_max_absolute": 1024,
                           "delay_compensation_samples": 50.0},
    "weighted_threshold_filter": {"fft_size": 2048, "delay_compensation_samples": 50.0, "decay_rate": 0.01,
                                  "k_sigma": 3.0},
    "identity_filter": {"fft_size": 2048, "delay_compensation_samples": 50.0},
}
INNER_ORDER = ("slot_number", "n_dmrs_id", "rww_regularizer_val", "start_prb", "nl_offset", "scids",
               "apply_cov_shrinkage", "channel_filter_method", "qam_bits", "dmrs_sym_idxs", "data_sym_idxs",
               "dmrs_port_nums", "layer2ue", "n_prb", "n_ue", "n_f", "n_t", "energy", "channel_filter_config")
# The static arguments that the fixture of the pin hands over as tuples of NumPy integers.
NUMPY_TUPLES = ("scids", "dmrs_sym_idxs", "dmrs_port_nums")
PLUGIN_CALLS = ("tensorrt_dmrs_plugin", "tensorrt_fft_plugin", "tensorrt_cholesky_inv_plugin")
ENGINE_SCHEMA = "framework-engine/v1"
ENGINE_FILE = "tensorrt_cluster_engine_data.trtengine"
DEBUG_LEVEL, RELEASE_LEVEL = 0, 5
# What the inner-receiver module of the pinned runtime declares of its soft bits
# (ran/runtime/pusch/lib/src/inner_rx_module.cpp, the tensor result2), by the constants of its header:
# {OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX - MAX_DMRS_OFDM_SYMBOLS, 12 * blocks, MAX_UL_LAYERS, MAX_QAM_BITS}.
MODULE_HEADER = "ran/runtime/common/ran_common.hpp"
MODULE_CONSTANTS = ("OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX", "MAX_DMRS_OFDM_SYMBOLS", "MAX_UL_LAYERS", "MAX_QAM_BITS")


class TapError(RuntimeError):
    """The tap cannot be formed, lowered or run. The message says why."""


def configure_jax(platform="cuda", memory_fraction="0.05"):
    """What the fixtures of the pin set before they import JAX. Call it before the first import of jax."""
    os.environ.setdefault("JAX_PLATFORMS", platform)
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", memory_fraction)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def filter_names():
    """Every name that this adapter takes for a channel filter: the three of step I-10, then the entries of the
    trained filter of step I-18."""
    return tuple(FILTERS) + filter_entries.names()


def filter_method(name):
    """The method of the pin that a name of this adapter selects: its own name, or ai_tukey_filter for an entry."""
    return filter_entries.METHOD if filter_entries.is_entry(name) else name


def filter_record(name):
    """The configuration of a channel filter as a record of an engine: the values of the fixtures of the pin for the
    three filters, as step I-10 recorded them, and for an entry the hyperparameters and the model by hash."""
    if filter_entries.is_entry(name):
        return filter_entries.identity(name)
    if name not in FILTERS:
        raise TapError(f"the channel filter {name!r} is none of {', '.join(filter_names())}")
    return FILTER_CONFIGS[name]


def filter_config(method):
    """The configuration object of one channel filter of the pin, with the values of its fixtures. For an entry of
    the trained filter it is the configuration that the pin reads from the model directory of the entry."""
    if filter_entries.is_entry(method):
        try:
            return filter_entries.config(method)
        except filter_entries.EntryError as error:
            raise TapError(str(error)) from None
    if method not in FILTERS:
        raise TapError(f"the channel filter {method!r} is none of {', '.join(filter_names())}: the fourth filter of the "
                       "pin, ai_tukey_filter, needs a trained configuration, which is an entry of step I-18 under a name "
                       "of its own")
    if method == "free_energy_filter":
        from ran.phy.jax.pusch.free_energy_filter import FreeEnergyFilterConfig as Config
    elif method == "weighted_threshold_filter":
        from ran.phy.jax.pusch.weighted_threshold_filter import WeightedThresholdFilterConfig as Config
    else:
        from ran.phy.jax.pusch.identity_filter import IdentityFilterConfig as Config
    return Config(**FILTER_CONFIGS[method])


def static_inputs(inner, method):
    """The static arguments of the receiver for one grant and one channel filter, in the order of its signature.

    inner is the block receiver.inner of a grant of an aerial-stimulus/v1 record.

    The types are those of the fixture of the pin (ran/py/tests/phy/jax/pusch/test_pusch_inner_receiver.py),
    which the receiver relies on: the scrambling identities, the DM-RS symbols and the DM-RS ports are tuples of
    NumPy 64-bit integers, as its loader casts them, since the receiver calls array methods on their elements
    (transmitted_dmrs._get_focc_cfg calls astype on a port). The data symbols and the layer map are tuples of
    Python integers, and every scalar is a Python number. Every element stays hashable: a static argument of
    jax.jit.
    """
    import numpy as np

    values = dict(inner, channel_filter_method=filter_method(method), channel_filter_config=filter_config(method))
    made = []
    for name in INNER_ORDER:
        value = values[name]
        if name in NUMPY_TUPLES:
            value = tuple(np.int64(element) for element in value)
        elif isinstance(value, list):
            value = tuple(int(element) for element in value)
        made.append(value)
    return tuple(made)


def pusch_tap(xtf__rxant_sym_sc_ri, slot_number, n_dmrs_id, rww_regularizer_val, start_prb, nl_offset, scids,
              apply_cov_shrinkage, channel_filter_method, qam_bits, dmrs_sym_idxs, data_sym_idxs, dmrs_port_nums,
              layer2ue, n_prb, n_ue, n_f, n_t, energy, channel_filter_config=None):
    """The receiver of the pin and its three estimates of one slot. The outputs are OUTPUTS, in that order."""
    from jax import numpy as jnp
    from ran.phy.jax.pusch.channel_estimation import channel_estimator, dmrs_matched_filter
    from ran.phy.jax.pusch.pusch_inner_receiver import pusch_inner_rx
    from ran.trt_plugins.dmrs import dmrs_3276, extract_raw_dmrs_type1, gen_transmitted_dmrs_with_occ

    # The receiver of the pin, as it is.
    llr, post_eq_noise_var_db, post_eq_sinr_db = pusch_inner_rx(
        xtf__rxant_sym_sc_ri, slot_number, n_dmrs_id, rww_regularizer_val, start_prb, nl_offset, scids,
        apply_cov_shrinkage, channel_filter_method, qam_bits, dmrs_sym_idxs, data_sym_idxs, dmrs_port_nums, layer2ue,
        n_prb, n_ue, n_f, n_t, energy, channel_filter_config)
    # Its estimator, as it is, on the layout that the receiver hands it.
    xtf__ri_sym_rxant_sc = jnp.einsum("abcd->dbac", xtf__rxant_sym_sc_ri)
    h_interp, _n_cov, h_est, _noise_var_db, _rsrp_db, _sinr_db = channel_estimator(
        xtf__ri_sym_rxant_sc=xtf__ri_sym_rxant_sc, slot_number=slot_number, n_dmrs_id=n_dmrs_id,
        rww_regularizer_val=rww_regularizer_val, start_prb=start_prb, scids=scids,
        apply_cov_shrinkage=apply_cov_shrinkage, channel_filter_method=channel_filter_method,
        dmrs_sym_idxs=dmrs_sym_idxs, dmrs_port_nums=dmrs_port_nums, layer2ue=layer2ue, n_prb=n_prb, n_ue=n_ue,
        n_f=n_f, n_t=n_t, energy=energy, channel_filter_config=channel_filter_config)
    # The matched filter, which the estimator forms and does not return: its own calls, in its own order.
    y_dmrs, _per_prb, _grids = extract_raw_dmrs_type1(
        xtf__ri_sym_rxant_sc=xtf__ri_sym_rxant_sc, dmrs_sym_idxs=jnp.asarray(dmrs_sym_idxs), n_prb=n_prb,
        start_prb=start_prb, dmrs_port_nums=dmrs_port_nums)
    r_dmrs, _ = dmrs_3276(slot_number=slot_number, n_dmrs_id=n_dmrs_id)
    r_dmrs = jnp.array(r_dmrs, dtype=jnp.float16)
    x_dmrs = gen_transmitted_dmrs_with_occ(r_dmrs__ri_sym_cdm_dsc=r_dmrs, dmrs_port_nums=dmrs_port_nums, scids=scids,
                                           dmrs_sym_idxs=dmrs_sym_idxs, n_dmrs_sc=6 * n_prb)
    h_mf = dmrs_matched_filter(y_dmrs__ri_dsym_rxant_dsc=y_dmrs, x_dmrs__ri_port_dsym_dsc=x_dmrs, energy=energy)
    # The estimates leave as single precision: a widening of half precision is exact.
    return (llr, post_eq_noise_var_db, post_eq_sinr_db, h_mf.astype(jnp.float32), h_est.astype(jnp.float32),
            h_interp.astype(jnp.float32))


def receiver_function():
    """The inner receiver of the pin, unchanged: the function of a timed engine."""
    from ran.phy.jax.pusch.pusch_inner_receiver import pusch_inner_rx
    return pusch_inner_rx


def module_layout(tree):
    """The soft-bit layout that the inner-receiver module of the pin declares: {"data_symbols", "layers", "qam_bits"}.

    Read from the header of the runtime in the tree that is given, so that an engine follows the
    pin that it runs on and no value is carried here. A constant that the header does not hold as
    one integer is refused by name.
    """
    import re

    path = Path(tree) / MODULE_HEADER
    try:
        text = path.read_text(encoding="ascii", errors="replace")
    except OSError as error:
        raise TapError(f"the header of the runtime of the pin is not readable: {error}") from None
    found = {}
    for name in MODULE_CONSTANTS:
        match = re.search(r"\b" + name + r"\s*=\s*(\d+)\s*;", text)
        if not match:
            raise TapError(f"{path} does not define {name} as one integer: the layout of the soft bits of the module "
                           "is not read")
        found[name] = int(match.group(1))
    return {"data_symbols": found["OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX"] - found["MAX_DMRS_OFDM_SYMBOLS"],
            "layers": found["MAX_UL_LAYERS"], "qam_bits": found["MAX_QAM_BITS"], "source": MODULE_HEADER,
            "constants": found}


def module_padding(shape, layout):
    """How far the soft bits of a grant, (data symbols, subcarriers, layers, bits), lie under the declared layout:
    the count of zero rows behind each axis, as numpy.pad takes it. A grant beyond the layout is refused."""
    symbols, _, layers, bits = (int(value) for value in shape)
    if symbols > layout["data_symbols"] or bits > layout["qam_bits"] or layers != layout["layers"]:
        raise TapError(f"the receiver returns {symbols} data symbols of {bits} bits on {layers} layer(s), and the module "
                       f"of the pin declares {layout['data_symbols']} of {layout['qam_bits']} on {layout['layers']}: "
                       "the engine of this grant is not carried by the module")
    return ((0, layout["data_symbols"] - symbols), (0, 0), (0, 0), (0, layout["qam_bits"] - bits))


def module_receiver(layout):
    """The inner receiver of the pin with its soft bits in the layout of its module: the function of an engine of
    a grant on the C++ pipeline.

    The soft bits of the receiver stand where they stood: the bits of a resource element first in
    its row of the declared width, the data symbols in their order, and zeros behind both. The
    derate matcher reads the first bits of every resource element and as many resource elements
    as the rate matching length of the grant gives, so it reads no zero that was added.
    """
    from jax import numpy as jnp
    from ran.phy.jax.pusch.pusch_inner_receiver import pusch_inner_rx

    def pusch_inner_rx_module_layout(xtf__rxant_sym_sc_ri, *static):
        llr, post_eq_noise_var_db, post_eq_sinr_db = pusch_inner_rx(xtf__rxant_sym_sc_ri, *static)
        return jnp.pad(llr, module_padding(llr.shape, layout)), post_eq_noise_var_db, post_eq_sinr_db

    return pusch_inner_rx_module_layout


def module_soft_bits(llr, shape):
    """The soft bits of a grant, of the shape that its receiver returns, out of the layout of the module, with the
    count of values that are not zero in what was added: (soft bits, count)."""
    import numpy as np

    llr = np.asarray(llr)
    symbols, _, _, bits = shape
    kept = llr[:symbols, :, :, :bits]
    return kept, int(np.count_nonzero(llr)) - int(np.count_nonzero(kept))


# The names under which the inner-receiver module of the pin binds the tensors of its engine
# (ran/runtime/pusch/lib/src/inner_rx_module.cpp): the grid, and the soft bits in half precision.
MODULE_INPUT, MODULE_SOFT_BITS = "arg0", "result2"


def engine_bindings(path):
    """The tensors of a TensorRT engine file as its own API names them: [{"name", "mode", "shape", "dtype"}].

    The module of the pin binds the tensors of its engine by name and hands each a buffer of the
    size that it declares, and the runtime compares neither: this is where the names and the
    shapes of an engine are read before the C++ pipeline is handed it. The plugins of the engine
    are registered first, as for every engine that is read from its file.
    """
    import tensorrt as trt

    plugin_configs()
    logger = trt.Logger(trt.Logger.ERROR)
    engine = trt.Runtime(logger).deserialize_cuda_engine(Path(path).read_bytes())
    if engine is None:
        raise TapError(f"TensorRT did not read the engine {path}")
    made = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        made.append({"name": name, "mode": str(engine.get_tensor_mode(name)).rsplit(".", 1)[-1].lower(),
                     "shape": [int(value) for value in engine.get_tensor_shape(name)],
                     "dtype": str(engine.get_tensor_dtype(name)).rsplit(".", 1)[-1].lower()})
    return made


def module_refusal(bindings, blocks, layout):
    """Why the inner-receiver module of the pin cannot be handed an engine with these tensors, or None.

    The module writes the soft bits to the tensor that it names result2, into a buffer of the
    layout that it declares, in half precision. An engine whose tensor of that name has another
    shape or type would be written past its buffer or read at the wrong places.
    """
    wanted = [layout["data_symbols"], 12 * blocks, layout["layers"], layout["qam_bits"]]
    by_name = {item["name"]: item for item in bindings}
    soft = by_name.get(MODULE_SOFT_BITS)
    said = "; ".join(f"{item['name']} {item['mode']} {item['shape']} {item['dtype']}" for item in bindings)
    if soft is None or soft["mode"] != "output" or MODULE_INPUT not in by_name:
        return (f"the engine holds no output {MODULE_SOFT_BITS} beside an input {MODULE_INPUT}, the names under which the "
                f"module of the pin binds its engine: {said}")
    if soft["shape"] != wanted or soft["dtype"] not in ("half", "float16"):
        return (f"the output {MODULE_SOFT_BITS} of the engine is {soft['shape']} {soft['dtype']}, and the module of the pin "
                f"declares its soft bits as {wanted} in half precision: {said}")
    return None


def plugin_configs():
    """The TensorRT plugins that the receiver lowers with, as the fixture of the pin names them."""
    from ran.trt_plugins.cholesky_factor_inv import cholesky_inv_4x4
    from ran.trt_plugins.dmrs import dmrs_3276
    from ran.trt_plugins.fft import fft_2048, ifft_2048
    return {"tensorrt_dmrs_plugin": dmrs_3276.get_config(), "tensorrt_fft_plugin_forward": fft_2048.get_config(),
            "tensorrt_fft_plugin_inverse": ifft_2048.get_config(),
            "tensorrt_cholesky_inv_plugin": cholesky_inv_4x4.get_config()}


def gpu():
    """The GPU that computes: its name, UUID, compute capability and driver, as nvidia-smi reports them."""
    try:
        said = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,compute_cap,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=60, check=False)
        parts = [part.strip() for part in said.stdout.splitlines()[0].split(",")] if said.returncode == 0 else []
    except (OSError, subprocess.SubprocessError, IndexError):
        parts = []
    names = ("name", "uuid", "compute_capability", "driver")
    return dict(zip(names, parts)) if len(parts) == len(names) else {"name": None, "problem": "nvidia-smi gave no GPU"}


def versions():
    """The versions of what lowers and executes an engine. A module that is absent is named as such."""
    found = {}
    for name in ("jax", "tensorrt", "numpy"):
        try:
            found[name] = __import__(name).__version__
        except Exception as error:  # noqa: BLE001 - whatever an absent or broken module raises is the answer
            found[name] = f"absent: {type(error).__name__}"
    try:
        from importlib import metadata
        for name in ("mlir-tensorrt-compiler", "mlir-tensorrt-runtime", "ran"):
            try:
                found[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                found[name] = "absent"
    except ImportError:
        pass
    return found


def lower(function, name, dynamic, static, directory, level, compile_timeout_s=1800):
    """Lower one function by the route of the pin and return (executable, reference outputs, engine record).

    dynamic and static are the positional arguments, the static ones behind the dynamic ones.
    The reference outputs are those of the function called without lowering on the same input.
    The executable, its serialized form <name>.bin and the TensorRT engine are in directory.
    ran.mlir_trt_wrapper.compile runs the compiler of the pin a second time as a process, for its
    C++ artifacts, with a timeout of 180 s that it does not expose: that one call is wrapped here
    to carry compile_timeout_s, and no file of the pin is edited.
    """
    import functools

    import jax
    from jax import export
    import numpy as np
    from ran import mlir_trt_wrapper as mtw

    if level not in range(6):
        raise TapError("a TensorRT builder level is 0 to 5")
    directory = Path(directory)
    if directory.exists():
        raise TapError(f"{directory} already exists. An engine is never overwritten.")
    directory.mkdir(parents=True)
    everything = tuple(dynamic) + tuple(static)
    static_argnums = tuple(range(len(dynamic), len(everything)))
    began = time.monotonic()
    reference = tuple(np.asarray(value) for value in function(*everything))
    jitted = jax.jit(function, static_argnums=static_argnums)
    exported = jax.export.export(
        jitted, disabled_checks=[export.DisabledSafetyCheck.custom_call(call) for call in PLUGIN_CALLS])(*everything)
    flags = [f"tensorrt-builder-opt-level={level}", "tensorrt-workspace-memory-pool-limit=50MiB",
             f"artifacts-dir={directory}"]
    original = mtw.mlir_tensorrt_compiler
    mtw.mlir_tensorrt_compiler = functools.partial(original, timeout=int(compile_timeout_s))
    try:
        executable = mtw.compile(stablehlo_mlir=exported.mlir_module(), name=name, export_path=directory,
                                 mlir_entry_point="main", mlir_tensorrt_compilation_flags=flags,
                                 trt_plugin_configs=plugin_configs())
    finally:
        mtw.mlir_tensorrt_compiler = original
    files = {path.name: file_sha256(path) for path in (directory / f"{name}.bin", directory / ENGINE_FILE)
             if path.is_file()}
    if f"{name}.bin" not in files:
        raise TapError(f"the compiler of the pin left no {name}.bin in {directory}")
    record = {"schema": ENGINE_SCHEMA, "name": name, "builder_level": level, "flags": flags,
              "compile_timeout_s": int(compile_timeout_s), "executable": f"{name}.bin", "files": files,
              "tensorrt_engine": ENGINE_FILE if ENGINE_FILE in files else None,
              "inputs": [{"shape": list(np.shape(value)), "dtype": str(np.asarray(value).dtype)} for value in dynamic],
              "outputs": [{"shape": list(value.shape), "dtype": str(value.dtype)} for value in reference],
              "gpu": gpu(), "versions": versions(), "seconds": round(time.monotonic() - began, 1)}
    return executable, reference, record


def write_engine(directory, record):
    Path(directory, "engine.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")


def pin_runtime():
    """(compiler, runtime): the MLIR-TensorRT bindings of the pin, imported in the order the pin needs.

    The bindings link libtvm_ffi.so and do not find it by themselves. ran/__init__.py loads that library
    of its environment into the process where the package ran is first imported, and every module of the
    pin imports ran before the bindings for that reason. A process that imports the bindings first ends
    with "ImportError: libtvm_ffi.so: cannot open shared object file". The wrappers of the plugins
    register the plugin library with TensorRT where they are imported, and an engine that is read from
    its file needs them registered. Both are done here, before the bindings are imported: no function of
    this adapter imports mlir_tensorrt by another way.
    """
    import ran  # noqa: F401 - the import is what loads libtvm_ffi.so
    plugin_configs()
    import mlir_tensorrt.compiler.api as compiler
    import mlir_tensorrt.runtime.api as runtime
    return compiler, runtime


# What this adapter takes of the runtime bindings of MLIR-TensorRT, by class: the names of the type stubs of the
# wheels of the pin, mlir_tensorrt_runtime 0.4.2.dev20251112 for CUDA 12 and TensorRT 10.12, read on 2026-12-11.
# An executable is made of the bytes of its file by the constructor of its class. The docstring of
# ran/mlir_trt_wrapper/execute.py names a method Executable.from_bytes, which those bindings do not hold.
BINDINGS = {"Executable": (), "RuntimeClient": ("get_devices", "create_memref", "copy_to_host"),
            "RuntimeSession": ("execute_function",), "RuntimeSessionOptions": (), "Device": ("stream",),
            "Stream": ("sync",)}


def bindings_report():
    """Which names of BINDINGS the bindings of this environment do not hold: {"checked", "missing"}.

    It is asked once, by the description of the container, before an engine is lowered: a name that a
    version of the bindings does not hold is then a line of the environment and no fault of a replay.
    """
    _, runtime = pin_runtime()
    checked, missing = 0, []
    for name, members in BINDINGS.items():
        held = getattr(runtime, name, None)
        checked += 1
        if held is None:
            missing.append(f"runtime.{name}")
            continue
        for member in members:
            checked += 1
            if not hasattr(held, member):
                missing.append(f"runtime.{name}.{member}")
    return {"checked": checked, "missing": missing}


def load_engine(directory):
    """(executable, engine record) of an engine directory. Every file is held to the hash of its record.

    The executable is the one of the runtime bindings, made of the bytes that the compile step of the pin
    wrote with serialize(): runtime.Executable(bytes), the class that a runtime session takes.
    """
    directory = Path(directory)
    try:
        record = json.loads((directory / "engine.json").read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise TapError(f"{directory} holds no readable engine.json: {error}") from None
    for name, digest in record["files"].items():
        if not (directory / name).is_file() or file_sha256(directory / name) != digest:
            raise TapError(f"{directory / name} is absent or does not have the hash of its engine record")
    _, runtime = pin_runtime()  # the plugins of the engine are registered before it is read
    return runtime.Executable((directory / record["executable"]).read_bytes()), record


class Session:
    """One runtime session of an executable, kept over the calls of a replay.

    ran.mlir_trt_wrapper.execute opens a client and a session for every call. This class makes
    the same calls of the MLIR-TensorRT runtime and opens them once. Where it fails on its first
    call, the caller falls back to the function of the pin.
    """

    def __init__(self, executable, outputs):
        import numpy as np

        _, runtime = pin_runtime()
        self.client = runtime.RuntimeClient()
        self.device = self.client.get_devices()[0]
        self.session = runtime.RuntimeSession(self.client, runtime.RuntimeSessionOptions(num_devices=1, device_id=0),
                                              executable)
        self.outputs = [np.zeros(item["shape"], dtype=item["dtype"]) for item in outputs]

    def run(self, inputs):
        import ctypes

        import numpy as np

        made = [self.client.create_memref(np.ascontiguousarray(value), device=self.device) for value in inputs]
        held = [self.client.create_memref(value, device=self.device) for value in self.outputs]
        self.session.execute_function(name="main", in_args=made, out_args=held)
        self.device.stream.sync()
        for value, memory in zip(self.outputs, held):
            result = self.client.copy_to_host(memory)
            ctypes.memmove(value.ctypes.data, result.ptr, value.nbytes)
        self.device.stream.sync()
        return [value.copy() for value in self.outputs]


def execute_pin(executable, inputs, outputs):
    """One call through ran.mlir_trt_wrapper.execute, the executor of the pin, as its fixtures call it."""
    import numpy as np
    from ran import mlir_trt_wrapper as mtw

    held = tuple(np.zeros(item["shape"], dtype=item["dtype"]) for item in outputs)
    mtw.execute(exe=executable, inputs=tuple(np.ascontiguousarray(value) for value in inputs), outputs=held,
                sync_stream=True, mlir_entry_point="main")
    return list(held)


def agreement(found, reference, names=OUTPUTS):
    """How far the outputs of an engine lie from those of its reference: per output the largest absolute
    difference, the largest magnitude of the reference and the count of elements.

    The figures are taken over the elements whose difference is a number, and not_finite counts the
    others: a value that is no number is in no largest difference, and is beyond every tolerance.
    """
    import numpy as np

    made = {}
    for name, mine, theirs in zip(names, found, reference):
        mine, theirs = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
        if mine.shape != theirs.shape:
            made[name] = {"shape_differs": [list(mine.shape), list(theirs.shape)]}
            continue
        difference = np.abs(mine - theirs)
        good = np.isfinite(difference)
        made[name] = {"elements": int(mine.size), "not_finite": int(mine.size - good.sum()),
                      "largest_absolute": float(difference[good].max(initial=0.0)),
                      "largest_reference": float(np.abs(theirs[np.isfinite(theirs)]).max(initial=0.0)),
                      "mean_absolute": float(difference[good].mean()) if good.any() else 0.0}
    return made


def within(found, tolerance):
    """Does an agreement hold? tolerance maps an output, or "estimates" and "receiver", to
    {"absolute", "relative"}: the largest difference against absolute + relative * the largest reference.
    The soft bits are not held to a tolerance: their proof is the decode, as in the fixture of the pin."""
    for name, item in found.items():
        if name == "llr":
            continue
        if "shape_differs" in item or item.get("not_finite"):
            return False
        rule = tolerance.get(name) or tolerance["estimates" if name in ESTIMATES else "receiver"]
        if not (item["largest_absolute"] <= rule["absolute"] + rule["relative"] * item["largest_reference"]):
            return False
    return True
