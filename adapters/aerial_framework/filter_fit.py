#!/usr/bin/env python3
"""The generator and the trainer of the fourth channel filter of the pinned Aerial Framework, as processes of this
step (implementation index I-18).

Run in the Framework's container, by the Python of the environment that its build made, on the
copy of the pinned tree. Nothing of this repository is imported and no file of the pin is edited:
the two stacks exchange files. Every command is a process of its own.

    python filter_fit.py describe
        what this environment answers before anything long is asked of it: whether JAX computes on the
        device, whether the DM-RS plugin of the pin answers the one call that the trainer makes of it, and
        whether the generator finds Sionna
    python filter_fit.py dmrs --output DIR
        the DM-RS of the call that the trainer makes, dmrs_3276(slot_number, n_dmrs_id), by the plugin of
        the pin, as two files held by hash
    python filter_fit.py generate --base YAML --overrides JSON --output DIR --seed N
        the generator of the pin as it is, gen_ai_tukey_filter_cdl_training_dataset, on its own file with
        the keys of --overrides set, into a new directory, with its time, its peak memory and its files
    python filter_fit.py fit --base YAML --overrides JSON --output DIR [--dmrs DIR]
        the trainer of the pin as it is, train_ai_tukey_filter_model, on its own file with the keys of
        --overrides set. The record names every key in which the two differ, the loss of every epoch, the
        epoch of the model, the time of every epoch and the peak memory
    python filter_fit.py features --request JSON --output JSON
        the three inputs of the model, formed twice: by the trainer's own function on a stored channel at a
        noise level, and by the arithmetic of the wrapper of the pin on a replayed grid
    python filter_fit.py predict --model DIR --inputs NPZ --output JSON
        the window that a model predicts on given inputs: its length and its taper

What the trainer takes of a TensorRT plugin. Read at the pin (v0.1.0, ec862e6dc4a8) on 2026-12-17:
train_ai_tukey_filter_model.py calls dmrs_3276 once, before its first epoch, and nothing else of a
plugin: its transforms are jax.numpy.fft. The wrappers of the three plugins of the pin compute
outside a lowered engine by building a TensorRT engine of one plugin layer
(ran/trt_plugins/dmrs/dmrs_trt_plugin.py, _get_or_build_trt_context), so that one call needs a GPU
that the TensorRT of the pin builds for. Where it does not, as on a GPU of compute capability
10.3 under TensorRT 10.12, --dmrs hands the trainer the two tensors of that call, formed by the
same plugin on a host where it answers and held by hash: the call is answered from the files
where its arguments are those of the files, and refused otherwise. The sequence is a constant of
its two arguments. Nothing else of the trainer is touched, and the record of the fit says which
of the two it was.

ASCII only. Python 3.12, as the Framework pins it.
"""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tap  # noqa: E402

FIT_SCHEMA = "filter-fit/v1"
GENERATE_SCHEMA = "filter-generate/v1"
DMRS_SCHEMA = "filter-dmrs/v1"
FEATURES_SCHEMA = "filter-features/v1"
PREDICT_SCHEMA = "filter-predict/v1"
DMRS_FILES = {"r_dmrs": "r_dmrs.npy", "scr_seq": "scr_seq.npy"}
TENSOR = "H__sc_sym_rxant"
CHANNEL_FILES = ("train_data.safetensors", "val_data.safetensors", "test_data.safetensors")
# The places of the cumulative power that a record keeps: every 64th, the samples that the model of the package reads.
KEPT_STRIDE = 64


class FitError(RuntimeError):
    """A command of this tool cannot do what was asked. The message says why."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="ascii")
    os.replace(partial, path)


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def peak_memory():
    """The peak resident memory of this process in bytes, as the kernel counts it."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def flattened(value, prefix=""):
    made = {}
    for key, item in (value or {}).items():
        name = f"{prefix}{key}"
        if isinstance(item, dict) and item:
            made.update(flattened(item, name + "."))
        else:
            made[name] = item
    return made


def differences(base, made):
    """Every key in which a configuration differs from its base file: {dotted key: [base, here]}."""
    first, second = flattened(base), flattened(made)
    return {key: [first.get(key), second.get(key)] for key in sorted(set(first) | set(second))
            if first.get(key) != second.get(key)}


def with_overrides(base, overrides):
    """A copy of a configuration with some dotted keys set. A key whose parent the file does not hold is refused."""
    made = copy.deepcopy(base)
    for key, value in sorted(overrides.items()):
        parts, where = key.split("."), made
        for part in parts[:-1]:
            if not isinstance(where.get(part), dict):
                raise FitError(f"the file of the pin holds no section {part!r} for the key {key}")
            where = where[part]
        if parts[-1] not in where:
            raise FitError(f"the file of the pin holds no key {key}: a fit sets keys of that file and adds none")
        where[parts[-1]] = value
    return made


def read_header(path):
    """The header of a safetensors file as a dict, and the offset of its data."""
    with open(path, "rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length).decode("utf-8"))
    header.pop("__metadata__", None)
    return header, 8 + length


def channel_count(path):
    return int(read_header(path)[0][f"{TENSOR}.real"]["shape"][0])


def channel_power(path, chunk=256):
    """The mean power of the channels of one file, in double precision, formed in pieces from the mapped file."""
    import numpy as np

    header, start = read_header(path)
    parts = [np.memmap(path, dtype="<f4", mode="r", offset=start + header[f"{TENSOR}.{part}"]["data_offsets"][0],
                       shape=tuple(header[f"{TENSOR}.{part}"]["shape"])) for part in ("real", "imag")]
    total, count = 0.0, 0
    for begin in range(0, parts[0].shape[0], chunk):
        for part in parts:
            piece = np.asarray(part[begin:begin + chunk], dtype=np.float64)
            total += float((piece * piece).sum())
        count += int(np.prod(parts[0][begin:begin + chunk].shape))
    return total / count if count else 0.0


def load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the DM-RS of the trainer
def dmrs_by_plugin(slot_number, n_dmrs_id):
    """The call that the trainer of the pin makes of its DM-RS plugin, as it makes it: two NumPy arrays."""
    import numpy as np
    from ran.trt_plugins.dmrs import dmrs_3276

    r_dmrs, scr_seq = dmrs_3276(slot_number=slot_number, n_dmrs_id=n_dmrs_id)
    return np.asarray(r_dmrs, dtype=np.float32), np.asarray(scr_seq, dtype=np.int32)


def read_dmrs(directory):
    """The record and the two tensors of a DM-RS that was handed over, each file held to its hash."""
    import numpy as np

    directory = Path(directory)
    try:
        record = json.loads((directory / "dmrs.json").read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise FitError(f"{directory} holds no readable dmrs.json: {error}") from None
    if record.get("schema") != DMRS_SCHEMA:
        raise FitError(f"{directory / 'dmrs.json'} is no {DMRS_SCHEMA} record")
    arrays = {}
    for name, item in DMRS_FILES.items():
        if file_sha256(directory / item) != record["files"][item]:
            raise FitError(f"{item} of {directory} does not have the hash of its record: it is not the DM-RS that the "
                           "plugin of the pin formed")
        arrays[name] = np.load(directory / item, allow_pickle=False)
    return record, arrays


def handed_dmrs(directory):
    """A function with the signature of dmrs_3276 that answers the one call of the record from its files."""
    from jax import numpy as jnp

    record, arrays = read_dmrs(directory)

    def dmrs_handed_over(slot_number, n_dmrs_id):
        asked = {"slot_number": int(slot_number), "n_dmrs_id": int(n_dmrs_id)}
        if asked != record["call"]:
            raise FitError(f"the trainer asks the DM-RS of {asked}, and the files that were handed over are of "
                           f"{record['call']}: the call is answered for its own arguments alone")
        return jnp.array(arrays["r_dmrs"], dtype=jnp.float32), jnp.array(arrays["scr_seq"], dtype=jnp.int32)

    return dmrs_handed_over, record


# ---------------------------------------------------------------- commands
# What the trainer of the pin asks of JAX, each as a program of its own: a sum by elements, a matrix product called
# directly and under jit, the product of a Flax dense layer with a kernel of three axes (the one that the attention
# of the model makes), the attention itself, a transform by FFT, and one step of Adam. Each prints how far its result
# lies from that of NumPy, relative to the largest value, and the device that JAX named.
OPERATIONS_PRELUDE = """
import numpy as np, jax, jax.numpy as jnp
rng = np.random.default_rng(0)
def apart(found, wanted):
    found, wanted = np.asarray(found), np.asarray(wanted)
    if found.shape != wanted.shape or not np.isfinite(found).all():
        return float("inf")
    return float(np.max(np.abs(found - wanted))) / (float(np.max(np.abs(wanted))) or 1.0)
"""
OPERATIONS = {
    "elementwise": """
x = jnp.arange(1024, dtype=jnp.float32)
error = abs(float(jnp.sum(x * x)) - 357389824.0) / 357389824.0
""",
    "dot_eager": """
a = rng.standard_normal((64, 64)).astype(np.float32); b = rng.standard_normal((64, 64)).astype(np.float32)
error = apart(jnp.dot(jnp.asarray(a), jnp.asarray(b)), a.astype(np.float64) @ b.astype(np.float64))
""",
    "dot_jit": """
a = rng.standard_normal((32, 64, 64)).astype(np.float32); b = rng.standard_normal((64, 64)).astype(np.float32)
f = jax.jit(lambda p, q: jnp.einsum("bij,jk->bik", p, q))
error = apart(f(jnp.asarray(a), jnp.asarray(b)), a.astype(np.float64) @ b.astype(np.float64))
""",
    "dense_general": """
a = rng.standard_normal((1, 64, 64)).astype(np.float32); k = rng.standard_normal((64, 4, 16)).astype(np.float32)
error = apart(jnp.tensordot(jnp.asarray(a), jnp.asarray(k), axes=1),
              np.tensordot(a.astype(np.float64), k.astype(np.float64), axes=1))
""",
    "attention": """
import flax.linen as nn
m = nn.MultiHeadDotProductAttention(num_heads=4, qkv_features=64)
x = jnp.asarray(rng.standard_normal((1, 64, 64)).astype(np.float32))
y = np.asarray(m.apply(m.init(jax.random.PRNGKey(0), x), x))
error = 0.0 if y.shape == (1, 64, 64) and np.isfinite(y).all() else float("inf")
""",
    "fft": """
x = (rng.standard_normal((4, 2048)) + 1j * rng.standard_normal((4, 2048))).astype(np.complex64)
error = apart(jnp.fft.ifft(jnp.asarray(x), axis=-1), np.fft.ifft(x.astype(np.complex128), axis=-1))
""",
    "adam_step": """
import flax.linen as nn, optax
m = nn.Dense(8); x = jnp.ones((16, 64), jnp.float32); p = m.init(jax.random.PRNGKey(0), x)
opt = optax.adam(1e-3); s = opt.init(p)
@jax.jit
def step(p, s, x):
    loss, g = jax.value_and_grad(lambda q: jnp.mean(m.apply(q, x) ** 2))(p)
    u, s = opt.update(g, s)
    return optax.apply_updates(p, u), s, loss
p, s, loss = step(p, s, x)
error = 0.0 if np.isfinite(float(loss)) else float("inf")
""",
}
OPERATIONS_ENDING = """
print("RESULT", repr(error), str(jax.devices()[0]))
"""
PLATFORMS = ("cuda", "cpu")
ERROR_WORDS = ("ptxas", "Check failed", "INTERNAL:", "FATAL", "out of memory")
CLEARED = ("JAX_PLATFORMS", "XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE",
           "XLA_PYTHON_CLIENT_ALLOCATOR")


def no_core():
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def operation(platform, name, tolerance, where, timeout=600):
    """One operation of the trainer on one platform of JAX, in a process of its own: a process that XLA ends takes
    nothing else with it. Returns {"result", "largest_relative", "device", "error", "seconds"}."""
    import signal

    env = {key: value for key, value in os.environ.items() if key not in CLEARED}
    env.update(JAX_PLATFORMS=platform, XLA_PYTHON_CLIENT_MEM_FRACTION="0.05")
    began = time.monotonic()
    try:
        done = subprocess.run([sys.executable, "-c", OPERATIONS_PRELUDE + OPERATIONS[name] + OPERATIONS_ENDING], env=env,
                              cwd=str(where), capture_output=True, text=True, errors="replace", timeout=timeout,
                              check=False, preexec_fn=no_core)
        status, out, err = done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired as error:
        status, out, err = None, str(error.stdout or ""), str(error.stderr or "")
    made = {"result": None, "largest_relative": None, "device": None, "error": None,
            "seconds": round(time.monotonic() - began, 1)}
    said = [line.split(None, 2) for line in out.splitlines() if line.startswith("RESULT ")]
    if status == 0 and said and len(said[-1]) == 3:
        made["largest_relative"], made["device"] = float(said[-1][1]), said[-1][2]
        made["result"] = "ok" if made["largest_relative"] <= tolerance else "wrong"
    elif status is None:
        made["result"] = "timeout"
    elif status < 0:
        made["result"] = "died " + signal.Signals(-status).name
    else:
        made["result"] = f"exit {status}"
    if made["result"] not in ("ok", "wrong"):
        lines = [line.strip() for line in err.splitlines() if any(word in line for word in ERROR_WORDS)]
        made["error"] = (lines or [line.strip() for line in err.splitlines() if line.strip()][-1:] or ["no line"])[0][:400]
    return made


def operations(tolerance, platforms=PLATFORMS):
    """Every operation on every platform, and the platforms on which all of them pass."""
    import tempfile

    with tempfile.TemporaryDirectory() as where:
        found = {platform: {name: operation(platform, name, tolerance, where) for name in OPERATIONS}
                 for platform in platforms}
    return {"tolerance": tolerance, "operations": found,
            "platforms": [platform for platform in platforms
                          if all(item["result"] == "ok" for item in found[platform].values())],
            "devices": {platform: next((item["device"] for item in found[platform].values() if item["device"]), None)
                        for platform in platforms}}


def command_describe(args):
    made = {"python": sys.version.split()[0], "utc": utc_now(), "gpu": tap.gpu(), "versions": tap.versions()}
    tap.configure_jax(args.jax_platform)
    # JAX is asked in processes of their own and for what the trainer asks of it. A sum by elements alone passed on
    # a GPU on which the first matrix product of the model ended the process (the GB300, 2026-12-17).
    made["jax"] = dict(operations(args.operations_tolerance), version=made["versions"].get("jax"))
    made["jax"]["computed"] = "cuda" in made["jax"]["platforms"]
    try:
        r_dmrs, scr_seq = dmrs_by_plugin(args.slot_number, args.n_dmrs_id)
        made["dmrs"] = {"answered": True, "call": {"slot_number": args.slot_number, "n_dmrs_id": args.n_dmrs_id},
                        "shapes": [list(r_dmrs.shape), list(scr_seq.shape)],
                        "sha256": hashlib.sha256(r_dmrs.tobytes() + scr_seq.tobytes()).hexdigest()}
    except Exception as error:  # noqa: BLE001 - the answer of TensorRT to this GPU is what is asked
        made["dmrs"] = {"answered": False, "call": {"slot_number": args.slot_number, "n_dmrs_id": args.n_dmrs_id},
                        "problem": f"{type(error).__name__}: {error}"[:600],
                        "trace": traceback.format_exc().strip().splitlines()[-4:]}
    found = subprocess.run([sys.executable, "-c", "import sionna; print(sionna.__version__)"], capture_output=True,
                           text=True, timeout=600, check=False)
    made["sionna"] = {"found": found.returncode == 0, "version": found.stdout.strip() or None,
                      "problem": None if found.returncode == 0 else (found.stderr.strip().splitlines() or ["?"])[-1][:300]}
    print(json.dumps(made, indent=2, sort_keys=True))
    return 0


def command_dmrs(args):
    import numpy as np

    out = Path(args.output)
    if out.exists():
        raise FitError(f"{out} already exists. Evidence is never overwritten.")
    tap.configure_jax(args.jax_platform)
    r_dmrs, scr_seq = dmrs_by_plugin(args.slot_number, args.n_dmrs_id)
    out.mkdir(parents=True)
    np.save(out / DMRS_FILES["r_dmrs"], r_dmrs)
    np.save(out / DMRS_FILES["scr_seq"], scr_seq)
    record = {"schema": DMRS_SCHEMA, "call": {"slot_number": args.slot_number, "n_dmrs_id": args.n_dmrs_id},
              "function": "ran.trt_plugins.dmrs.dmrs_3276 of the pin, as train_ai_tukey_filter_model.py calls it",
              "shapes": {"r_dmrs": list(r_dmrs.shape), "scr_seq": list(scr_seq.shape)},
              "files": {name: file_sha256(out / name) for name in DMRS_FILES.values()}, "gpu": tap.gpu(),
              "versions": tap.versions(), "utc": utc_now()}
    write_json(out / "dmrs.json", record)
    print(f"dmrs: the DM-RS of {record['call']} by the plugin of the pin on {record['gpu'].get('name')}: {out}")
    return 0


def command_generate(args):
    out = Path(args.output)
    if out.exists():
        raise FitError(f"{out} already exists. A body of channels is written once, and the generator of the pin erases "
                       "a directory that it is given")
    base = load_yaml(args.base)
    overrides = json.loads(Path(args.overrides).read_text(encoding="ascii")) if args.overrides else {}
    unknown = sorted(set(overrides) - set(base))
    if unknown:
        raise FitError(f"the file of the generator holds no key {unknown[0]}")
    config = dict(base, **overrides)
    config["output_dir"] = str(out)
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    tap.configure_jax(args.jax_platform)
    seeded = {}
    try:
        import tensorflow as tf

        tf.random.set_seed(args.seed)
        seeded["tensorflow"] = args.seed
        # Which devices TensorFlow computes the channels on: a build without CUDA names no GPU, and says so here.
        seeded["tensorflow_gpus"] = [device.name for device in tf.config.list_physical_devices("GPU")]
    except Exception as error:  # noqa: BLE001 - a body is held by hash, whatever seeds it
        seeded["tensorflow_problem"] = f"{type(error).__name__}: {error}"[:200]
    try:
        import sionna

        sionna.phy.config.seed = args.seed
        seeded["sionna"] = args.seed
    except Exception as error:  # noqa: BLE001
        seeded["sionna_problem"] = f"{type(error).__name__}: {error}"[:200]
    from ran.phy.jax.pusch.ai_tukey_filter import gen_ai_tukey_filter_cdl_training_dataset

    began = time.monotonic()
    directory, n_train, n_val, n_test = gen_ai_tukey_filter_cdl_training_dataset(config_dict=dict(config),
                                                                               make_new_dataset=True)
    seconds = time.monotonic() - began
    peak = peak_memory()
    files = {name: {"sha256": file_sha256(out / name), "bytes": (out / name).stat().st_size}
             for name in CHANNEL_FILES + ("dataset_config.yaml",)}
    record = {"schema": GENERATE_SCHEMA, "base": {"path": str(args.base), "sha256": file_sha256(args.base)},
              "differs": differences({key: value for key, value in base.items() if key != "output_dir"},
                                     {key: value for key, value in config.items() if key != "output_dir"}),
              "config": config, "seed": args.seed, "seeded": seeded,
              "counts": {"train": int(n_train), "val": int(n_val), "test": int(n_test),
                         "generated": int(config["train_total"]) + int(config["test_total"])},
              "mean_power": {"train": channel_power(out / CHANNEL_FILES[0]), "val": channel_power(out / CHANNEL_FILES[1])},
              "files": files, "seconds": seconds,
              "channels_per_second": (int(config["train_total"]) + int(config["test_total"])) / seconds if seconds else None,
              "memory": {"peak_bytes": peak}, "gpu": tap.gpu(), "versions": tap.versions(), "utc": utc_now(),
              "states": "the generator of the pin as it is. The key prng_seed of its file seeds its split alone; the "
                        "seed of this record is given to TensorFlow and to Sionna before it is called, and the body "
                        "is held by the hash of its files, whatever seeded it"}
    write_json(out / "generate.json", record)
    print(f"generate: {n_train} training and {n_val} validation channels in {seconds:.0f} s, peak memory "
          f"{peak / 2 ** 30:.1f} GiB: {directory}")
    return 0


def command_fit(args):
    import yaml

    out = Path(args.output)
    if out.exists():
        raise FitError(f"{out} already exists. A fit is never overwritten.")
    base = load_yaml(args.base)
    overrides = json.loads(Path(args.overrides).read_text(encoding="ascii"))
    overrides["paths.output_dir"] = str(out)
    config = with_overrides(base, overrides)
    out.mkdir(parents=True)
    path = out / "train_config.yaml"
    path.write_text(yaml.dump(config, default_flow_style=False, sort_keys=False), encoding="utf-8")
    dataset = Path(config["paths"]["dataset_dir"])
    counts = {"train": channel_count(dataset / CHANNEL_FILES[0]), "val": channel_count(dataset / CHANNEL_FILES[1])}
    batch, epochs = int(config["training"]["batch_size"]), int(config["training"]["num_epochs"])
    tap.configure_jax(args.jax_platform)
    import jax
    import ran.phy.jax.pusch.ai_tukey_filter.train_ai_tukey_filter_model as trainer
    from ran.phy.jax.pusch.ai_tukey_filter import TrainConfig

    dmrs = {"route": "plugin", "states": "the DM-RS plugin of the pin answered the call of the trainer on this host"}
    if args.dmrs:
        handed, record = handed_dmrs(args.dmrs)
        trainer.dmrs_3276 = handed
        dmrs = {"route": "handed_over", "call": record["call"], "files": record["files"],
                "formed_on": record["gpu"].get("name"), "record_utc": record["utc"],
                "states": "the one call that the trainer makes of the DM-RS plugin of the pin was answered from the two "
                          "tensors that the same plugin formed on a host where it answers, held by hash. Nothing else "
                          "of the trainer was touched"}
    cfg = TrainConfig.from_yaml(path)
    marks = [time.monotonic()]
    history_path = out / "history.jsonl"

    def epoch_done(epoch, train_loss, val_loss, history):
        marks.append(time.monotonic())
        line = {"epoch": int(epoch), "train_loss": float(train_loss), "val_loss": float(val_loss),
                "seconds": marks[-1] - marks[-2], "utc": utc_now()}
        with open(history_path, "a", encoding="ascii") as stream:
            stream.write(json.dumps(line, sort_keys=True) + "\n")
        steady = [second - first for first, second in zip(marks[1:-1], marks[2:])] or [line["seconds"]]
        left = (epochs - int(epoch)) * sum(steady) / len(steady)
        print(f"fit: epoch {epoch} of {epochs}: train {train_loss:.5f}, validation {val_loss:.5f}, {line['seconds']:.0f} s; "
              f"about {left / 3600:.2f} h remain", flush=True)

    began = time.monotonic()
    result = trainer.train_ai_tukey_filter_model(verbose=False, config=cfg, epoch_callback=epoch_done)
    seconds = time.monotonic() - began
    checkpoints = Path(result["checkpoint_dir"])
    model = {name: file_sha256(checkpoints / name) for name in ("model_params.flax", "model_config.yaml")}
    fit = {"schema": FIT_SCHEMA,
           "config": {"base": str(args.base), "base_sha256": file_sha256(args.base), "fit": str(path),
                      "fit_sha256": file_sha256(path), "differs": differences(base, config)},
           "overrides": overrides, "dataset": {"directory": str(dataset), "counts": counts,
                                               "files": {name: (dataset / name).stat().st_size for name in CHANNEL_FILES[:2]}},
           "batch": batch, "epochs": epochs, "steps": ((counts["train"] + batch - 1) // batch) * epochs,
           "seed": int(config["training"]["seed"]),
           "history": {"train_loss": [float(value) for value in result["history"]["train_loss"]],
                       "val_loss": [float(value) for value in result["history"]["val_loss"]]},
           "best_epoch": int(result["best_epoch"]), "best_val_loss": float(result["best_val_loss"]),
           "parameters": int(result["n_params"]), "seconds": seconds,
           "epoch_seconds": [second - first for first, second in zip(marks[:-1], marks[1:])],
           "memory": {"peak_bytes": peak_memory()}, "dmrs": dmrs,
           "model": {"directory": str(checkpoints), "files": model},
           "jax": {"version": jax.__version__, "platform": os.environ.get("JAX_PLATFORMS"),
                   "devices": [str(device) for device in jax.devices()],
                   "memory_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION")},
           "gpu": tap.gpu(), "versions": tap.versions(), "utc": utc_now()}
    write_json(out / "fit.json", fit)
    print(f"fit: {epochs} epochs and {fit['steps']} steps in {seconds:.0f} s; the model of the trainer is that of epoch "
          f"{fit['best_epoch']} with a validation loss of {fit['best_val_loss']:.5f}: {checkpoints}")
    return 0


def kept_profile(values):
    """The cumulative power at the places that a record keeps, as plain numbers."""
    import numpy as np

    return [[float(value) for value in row] for row in np.asarray(values, dtype=np.float64)[..., ::KEPT_STRIDE]]


def trainer_setup(config):
    """What train_ai_tukey_filter_model forms before its first epoch, by its own lines: the transmitted DM-RS and
    the places of its subcarriers and symbols. config is the configuration of a fit as a dict."""
    import numpy as np
    from jax import numpy as jnp
    from ran.trt_plugins.dmrs import dmrs_3276, gen_transmitted_dmrs_with_occ

    dmrs, blocks = config["dmrs_config"], int(config["channel"]["n_prb"])
    n_dmrs_sc = 6 * blocks
    r_dmrs, _ = dmrs_3276(slot_number=dmrs["slot_number"], n_dmrs_id=dmrs["n_dmrs_id"])
    x_ri = gen_transmitted_dmrs_with_occ(r_dmrs__ri_sym_cdm_dsc=r_dmrs,
                                         dmrs_port_nums=jnp.asarray(np.array(dmrs["port_idx"], dtype=np.int32)),
                                         scids=tuple(int(value) for value in dmrs["vec_scid"]),
                                         dmrs_sym_idxs=tuple(dmrs["dmrs_idx"]), n_dmrs_sc=n_dmrs_sc)
    x_dmrs = np.ascontiguousarray(x_ri[0] + 1j * x_ri[1], dtype=np.complex64)
    grid_cfg = (dmrs["port_idx"][0] & 0b010) >> 1
    sc_idxs = 12 * dmrs["start_prb"] + 2 * np.arange(n_dmrs_sc) + grid_cfg
    return (jnp.array(x_dmrs, dtype=jnp.complex64), jnp.array(sc_idxs, dtype=jnp.int32),
            jnp.array(dmrs["dmrs_idx"], dtype=jnp.int32), tuple(dmrs["port_idx"]))


def level_of_trainer(signal_power, noise_power):
    """The noise level in dB at which awgn of the pin adds noise_power to a realization of signal_power: it forms
    its noise as signal_power / 10^(level / 10), so the level is 10 log10(signal_power / noise_power)."""
    if not signal_power > 0 or not noise_power > 0:
        raise ValueError("a noise level is formed of two powers, both above zero")
    return 10.0 * math.log10(signal_power / noise_power)


def trainer_level(trainer, config, setup, channel, noise_power):
    """The noise level that the trainer is asked for so that it adds the noise that an entry holds:
    {"snr_db", "signal_power", "noise_power"}.

    The trainer and a set name a noise level against two different powers. The trainer names it
    against the realization that it reads, with its DM-RS applied: awgn of the pin adds
    mean |h_tx|^2 / 10^(level / 10) to every resource element. A set names it against the
    target-absent case of the first opportunity of its entry, which its grid gain brings to one.
    noise_power is what the entry holds on a resource element of the grid that reaches the filter.
    The power of the realization is formed here by the function that the trainer calls.
    """
    from jax import numpy as jnp

    x_dmrs, sc_idxs, sym_idxs, _ = setup
    sent = trainer.apply_dmrs_to_channel(jnp.array(channel), x_dmrs, sc_idxs, sym_idxs, config["dmrs_config"]["energy"])
    signal_power = float(jnp.mean(jnp.abs(sent) ** 2))
    return {"snr_db": level_of_trainer(signal_power, float(noise_power)), "signal_power": signal_power,
            "noise_power": float(noise_power)}


def trainer_inputs(trainer, config, setup, channel, snr_db, key):
    """The three inputs of the model as the trainer forms them of one clean channel at one noise level of its own
    definition, by its own function _compute_features: {"noise_db", "energy_db", "cumulative_power"}, each for every
    antenna."""
    from jax import numpy as jnp

    x_dmrs, sc_idxs, sym_idxs, ports = setup
    cumulative, noise_db, energy_db, _, _ = trainer._compute_features(
        key, jnp.array(channel), float(snr_db), x_dmrs, sc_idxs, sym_idxs, ports,
        tau_max=config["model"]["tau_max"], n_prb=int(config["channel"]["n_prb"]),
        start_prb=config["dmrs_config"]["start_prb"], energy=config["dmrs_config"]["energy"],
        delay_compensation=config["model"]["delay_compensation_samples"], fft_size=config["model"]["fft_size"])
    return {"noise_db": [float(value) for value in noise_db], "energy_db": [float(value) for value in energy_db],
            "cumulative_power": kept_profile(cumulative)}


def stored_inputs(trainer, config, setup, channel, item, gain, key):
    """The inputs that the trainer forms of the stored channel of one opportunity as an entry presents it: under the
    gain of the entry, and with the noise that the entry holds under that gain.

    item names the opportunity, the noise level of its set and the noise power of its grid. The
    gain of an entry is applied to the grid ahead of its engine, so the channel and the noise
    behind it carry it: the channel is taken times the gain and the noise power times its square.
    """
    import numpy as np

    if "noise_power" not in item:
        raise ValueError(f"the stored channel {item.get('key')} names no noise power of its entry: the trainer and "
                         "the set name a noise level against two different powers")
    channel = (np.asarray(channel) * np.float64(gain)).astype(np.complex64)
    level = trainer_level(trainer, config, setup, channel, float(item["noise_power"]) * float(gain) ** 2)
    return dict(trainer_inputs(trainer, config, setup, channel, level["snr_db"], key), key=item["key"],
                snr_db=item["snr_db"], trainer_snr_db=level["snr_db"], signal_power=level["signal_power"],
                noise_power=level["noise_power"], gain=float(gain),
                mean_power=float(np.mean(np.abs(channel.astype(np.complex128)) ** 2)))


def wrapper_inputs(grid, inner, hyper):
    """The three inputs of the model as the wrapper of the pin forms them of one grid: for each DM-RS symbol and
    antenna, {"noise_db", "energy_db", "cumulative_power"} as [symbol][antenna].

    The wrapper forms its inputs and does not return them. They are formed here by the functions
    that it calls, in its order (ai_tukey_filter_model_pusch_channel_estimation_wrapper.py,
    ai_tukey_filter): the matched filter of the estimator, as the tap forms it, then the delay
    compensation, the padding, the inverse transform of the pin in single precision scaled by the
    transform length, the power, the noise of the last third and the cumulative power.
    """
    import numpy as np
    from jax import numpy as jnp
    from ran.phy.jax.pusch.channel_estimation import dmrs_matched_filter
    from ran.phy.jax.pusch.delay_compensation import delay_compensate
    from ran.trt_plugins.dmrs import dmrs_3276, extract_raw_dmrs_type1, gen_transmitted_dmrs_with_occ
    from ran.trt_plugins.fft import ifft_2048

    static = dict(zip(tap.INNER_ORDER, tap.static_inputs(inner, "identity_filter")))
    xtf = jnp.einsum("abcd->dbac", jnp.asarray(grid))
    y_dmrs, _, _ = extract_raw_dmrs_type1(xtf__ri_sym_rxant_sc=xtf, dmrs_sym_idxs=jnp.asarray(static["dmrs_sym_idxs"]),
                                          n_prb=static["n_prb"], start_prb=static["start_prb"],
                                          dmrs_port_nums=static["dmrs_port_nums"])
    r_dmrs, _ = dmrs_3276(slot_number=static["slot_number"], n_dmrs_id=static["n_dmrs_id"])
    r_dmrs = jnp.array(r_dmrs, dtype=jnp.float16)
    x_dmrs = gen_transmitted_dmrs_with_occ(r_dmrs__ri_sym_cdm_dsc=r_dmrs, dmrs_port_nums=static["dmrs_port_nums"],
                                           scids=static["scids"], dmrs_sym_idxs=static["dmrs_sym_idxs"],
                                           n_dmrs_sc=6 * static["n_prb"])
    h_mf = dmrs_matched_filter(y_dmrs__ri_dsym_rxant_dsc=y_dmrs, x_dmrs__ri_port_dsym_dsc=x_dmrs, energy=static["energy"])
    n_port, n_dsym, n_rx = (int(value) for value in h_mf.shape[1:4])
    n_f, fft_size, max_tau = 6 * static["n_prb"], int(hyper["fft_size"]), int(hyper["max_tau"])
    h = h_mf.reshape(2, n_port * n_dsym * n_rx, n_f)
    h = delay_compensate(h, delay_samples=float(hyper["delay_compensation_samples"]), forward=True)
    h = jnp.pad(h, ((0, 0), (0, 0), (0, fft_size - n_f)), mode="constant", constant_values=0)
    real, imag = ifft_2048(h[0].astype(jnp.float32), h[1].astype(jnp.float32))
    real, imag = real * fft_size, imag * fft_size
    power = real ** 2 + imag ** 2
    noise = jnp.mean(power[:, int(2 * fft_size / 3):fft_size], axis=1, keepdims=True)
    cumulative = jnp.cumsum(power[:, :max_tau], axis=1)
    total = cumulative[:, -1:]
    shape = (n_port * n_dsym, n_rx)
    noise_db = np.asarray(10.0 * jnp.log10(noise + 1e-10), dtype=np.float64).reshape(shape)
    energy_db = np.asarray(10.0 * jnp.log10(total + 1e-10), dtype=np.float64).reshape(shape)
    profile = np.asarray(cumulative / (total + 1e-10), dtype=np.float64).reshape(shape + (max_tau,))
    return {"noise_db": noise_db.tolist(), "energy_db": energy_db.tolist(),
            "cumulative_power": [kept_profile(row) for row in profile]}


def command_features(args):
    import numpy as np

    request = json.loads(Path(args.request).read_text(encoding="ascii"))
    tap.configure_jax(args.jax_platform)
    import jax
    import ran.phy.jax.pusch.ai_tukey_filter.train_ai_tukey_filter_model as trainer

    config = with_overrides(load_yaml(request["trainer_config"]), request.get("overrides") or {})
    config["channel"] = {"n_prb": int(request["blocks"])}
    setup = trainer_setup(config)
    key = jax.random.PRNGKey(int(request["seed"]))
    made = {"schema": FEATURES_SCHEMA, "trainer_config": request["trainer_config"], "overrides": request.get("overrides") or {},
            "hyperparameters": {"fft_size": config["model"]["fft_size"], "max_tau": config["model"]["tau_max"],
                                "delay_compensation_samples": config["model"]["delay_compensation_samples"]},
            "kept_stride": KEPT_STRIDE, "trainer": [], "wrapper": [], "bodies": {}, "gain": 1.0}
    # The gain of an entry lies ahead of its engine: both sides of the comparison are formed under it.
    gain = tap.filter_entries.gain_of(request["filter"]) if request.get("filter") else float(request.get("gain") or 1.0)
    made["gain"] = gain
    for item in request.get("channels") or []:
        key, mine = jax.random.split(key)
        channel = np.load(item["file"], allow_pickle=False)
        made["trainer"].append(stored_inputs(trainer, config, setup, channel, item, gain, mine))
    if request.get("stimulus"):
        import replay

        record = replay.read_stimulus(request["stimulus"])
        hyper = made["hyperparameters"]
        if request.get("filter"):
            hyper = tap.filter_entries.identity(request["filter"])["hyperparameters"]
            made["entry"] = {"name": request["filter"], "hyperparameters": hyper}
        for item in record["opportunities"]:
            if request.get("sequences") is not None and item["sequence"] not in request["sequences"]:
                continue
            grid, _ = tap.filter_entries.scaled(replay.read_grid(request["stimulus"], record, item), gain)
            inner = record["grants"][item["grant_id"]]["receiver"]["inner"]
            made["wrapper"].append(dict(wrapper_inputs(grid, inner, hyper), sequence=item["sequence"],
                                        opportunity_key=item["opportunity_key"], slot=item["slot"]))
    for body in request.get("bodies") or []:
        header, start = read_header(Path(body["directory"]) / CHANNEL_FILES[0])
        parts = [np.memmap(Path(body["directory"]) / CHANNEL_FILES[0], dtype="<f4", mode="r",
                           offset=start + header[f"{TENSOR}.{part}"]["data_offsets"][0],
                           shape=tuple(header[f"{TENSOR}.{part}"]["shape"])) for part in ("real", "imag")]
        rows = []
        for index in range(min(int(body["count"]), parts[0].shape[0])):
            channel = (np.asarray(parts[0][index]) + 1j * np.asarray(parts[1][index])).astype(np.complex64)
            for level in body["snr_db"]:
                key, mine = jax.random.split(key)
                rows.append(dict(trainer_inputs(trainer, config, setup, channel, level, mine), key=f"{body['name']}-{index}",
                                 snr_db=level, mean_power=float(np.mean(np.abs(channel.astype(np.complex128)) ** 2))))
        made["bodies"][body["name"]] = rows
    made.update(gpu=tap.gpu(), utc=utc_now())
    write_json(args.output, made)
    print(f"features: {len(made['trainer'])} stored channel(s) by the function of the trainer, {len(made['wrapper'])} "
          f"grid(s) by the arithmetic of the wrapper, {len(made['bodies'])} body(ies) of a fit")
    return 0


def command_channels(args):
    """A directory of channels through the reader of the trainer of the pin, as the trainer reads it: the count, the
    shape and the type of each part, and the power of its first and of its last channel."""
    import types

    import numpy as np
    import ran.phy.jax.pusch.ai_tukey_filter.train_ai_tukey_filter_model as trainer

    directory = Path(args.directory)
    cfg = types.SimpleNamespace(paths=types.SimpleNamespace(dataset_path=directory))
    made = {"schema": "filter-channels-read/v1", "directory": str(directory), "utc": utc_now(), "parts": {},
            "reader": "_load_channel_data of train_ai_tukey_filter_model.py of the pin, which reads with safetensors"}
    for name, data in zip(("train", "val"), trainer._load_channel_data(cfg)):
        if TENSOR not in data:
            raise FitError(f"the reader of the trainer found no tensor {TENSOR} in the {name} file: {sorted(data)}")
        value = data[TENSOR]
        first, last = np.asarray(value[0]), np.asarray(value[-1])
        made["parts"][name] = {"keys": sorted(data), "shape": [int(size) for size in value.shape], "dtype": str(value.dtype),
                               "first_power": float(np.mean(np.abs(first.astype(np.complex128)) ** 2)),
                               "last_power": float(np.mean(np.abs(last.astype(np.complex128)) ** 2))}
    write_json(args.output, made)
    print("channels: " + "; ".join(f"{name} {item['shape']} {item['dtype']}" for name, item in made["parts"].items()))
    return 0


def platform_of_devices(devices):
    """The platform of this tool that the devices of JAX are of, by their names: "cpu", "cuda", or None where the
    names say neither. JAX names a device of the CPU TFRT_CPU_0 and one of a GPU cuda:0."""
    names = [str(device).lower() for device in devices]
    if names and all("cpu" in name for name in names):
        return "cpu"
    if any("cuda" in name or "gpu" in name for name in names):
        return "cuda"
    return None


def command_predict(args):
    # JAX reads its platform when it is imported: the platform is set first, as in every command of this file. Until
    # 2026-12-17 this command imported JAX first, so it computed on the GPU whatever platform it was given, and on a
    # GPU whose matrix products XLA does not compile it ended there.
    tap.configure_jax(args.jax_platform)
    import jax
    import numpy as np

    devices = [str(device) for device in jax.devices()]
    held = platform_of_devices(devices)
    if held is not None and held != args.jax_platform:
        raise FitError(f"the platform {args.jax_platform} was asked of JAX, and it holds the devices {devices}: the "
                       "platform of JAX is set before its first import, and something imported it earlier")
    from ran.phy.jax.pusch.ai_tukey_filter import load_model_config_from_yaml
    from ran.phy.jax.pusch.ai_tukey_filter import ai_tukey_filter_model_pusch_channel_estimation_wrapper as wrapper

    inputs = np.load(args.inputs, allow_pickle=False)
    config = load_model_config_from_yaml(args.model, fft_size=tap.filter_entries.FFT_SIZE)
    model, params, found = wrapper._get_or_load_model(config)
    if not found:
        raise FitError(f"the loader of the pin found no model in {args.model}")
    tau, alpha = model.apply({"params": params}, inputs["cumulative_power"], inputs["noise_db"], inputs["energy_db"],
                             training=False)
    made = {"schema": PREDICT_SCHEMA, "model": {name: file_sha256(Path(args.model) / name)
                                               for name in ("model_params.flax", "model_config.yaml")},
            "inputs_sha256": file_sha256(args.inputs), "count": int(inputs["noise_db"].shape[0]),
            "tau": [float(value) for value in np.asarray(tau).ravel()],
            "alpha": [float(value) for value in np.asarray(alpha).ravel()],
            "function": "the Transformer of the model alone, by the loader and the apply of the pin: the one learned part "
                        "of the filter, in JAX, with no plugin and no engine",
            "jax": {"platform": os.environ.get("JAX_PLATFORMS"), "devices": devices},
            "gpu": tap.gpu(), "versions": tap.versions(), "utc": utc_now()}
    write_json(args.output, made)
    print(f"predict: {made['count']} windows by the model of {args.model}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="The generator and the trainer of the trained filter of step I-18.")
    parser.add_argument("--jax-platform", default="cuda", choices=PLATFORMS)
    commands = parser.add_subparsers(dest="command", required=True)
    describe = commands.add_parser("describe")
    dmrs = commands.add_parser("dmrs")
    describe.add_argument("--operations-tolerance", type=float, default=0.02,
                          help="how far an operation of the trainer may lie from NumPy, relative to the largest value")
    for command in (describe, dmrs):
        command.add_argument("--slot-number", type=int, default=0)
        command.add_argument("--n-dmrs-id", type=int, default=0)
    dmrs.add_argument("--output", required=True, type=Path)
    generate = commands.add_parser("generate")
    generate.add_argument("--base", required=True, type=Path, help="the file of the generator, of the pin")
    generate.add_argument("--overrides", type=Path, help="a JSON object of the keys that are set")
    generate.add_argument("--output", required=True, type=Path, help="a new directory")
    generate.add_argument("--seed", required=True, type=int)
    fit = commands.add_parser("fit")
    fit.add_argument("--base", required=True, type=Path, help="the file of the trainer, of the pin")
    fit.add_argument("--overrides", required=True, type=Path, help="a JSON object of the dotted keys that are set")
    fit.add_argument("--output", required=True, type=Path, help="a new directory")
    fit.add_argument("--dmrs", type=Path, help="the DM-RS of the trainer's call, formed where the plugin answers")
    features = commands.add_parser("features")
    features.add_argument("--request", required=True, type=Path)
    features.add_argument("--output", required=True, type=Path)
    channels = commands.add_parser("channels")
    channels.add_argument("--directory", required=True, type=Path, help="train_data.safetensors and val_data.safetensors")
    channels.add_argument("--output", required=True, type=Path)
    predict = commands.add_parser("predict")
    predict.add_argument("--model", required=True, type=Path)
    predict.add_argument("--inputs", required=True, type=Path)
    predict.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        return {"describe": command_describe, "dmrs": command_dmrs, "generate": command_generate, "fit": command_fit,
                "features": command_features, "channels": command_channels,
                "predict": command_predict}[args.command](args)
    except (FitError, tap.TapError, tap.filter_entries.EntryError) as error:
        print(f"filter_fit: {error}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - the traceback of the pin is the evidence of a run that failed
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    sys.exit(main())
