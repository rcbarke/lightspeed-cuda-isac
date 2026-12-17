"""The trained configurations of the fourth channel filter of the pin, as entries of this adapter (implementation index I-18).

The pinned Aerial Framework holds four channel filters, and its fourth, ai_tukey_filter, is a
small Transformer that needs a trained model: a directory with model_params.flax and
model_config.yaml, read by load_model_config_from_yaml of the pin. The release names a default
model and holds none, so a model is fitted here by the trainer of the pin, and each fit is an
entry of this adapter under a name of its own. The stage tool of the campaign hands the adapter
the name of a filter and nothing else: what an entry needs beyond its name is found here.

An entry is a directory below out/ of the copy of the pinned tree, which every container mounts:

    <tree>/out/isac_ws/filters/<entry>/model_params.flax
    <tree>/out/isac_ws/filters/<entry>/model_config.yaml
    <tree>/out/isac_ws/filters/<entry>/trained_filter.json   the record trained-filter/v1 of its fit
    <tree>/out/isac_ws/filters/<entry>/entry.json            the record filter-entry/v1: the two files of
                                                             the model by hash, the gain of the entry for
                                                             its cell, the host of its fit and who trained it

Both files of the model are held to the hashes of entry.json before anything is lowered or run,
and those hashes stand in the static arguments of an engine beside the hyperparameters that the
pin reads from model_config.yaml: an engine of one model is refused for another. The path of the
directory is no part of that identity. The three filters of step I-10 are not touched by this
module: their configurations and the hash of their static arguments are what they were.

The gain. The model reads the noise and the total energy of a delay profile in dB as they are,
so a grid reaches it at the level of the channels of its fit. A fit on the channels of the room
is written at the level at which the tap presents a grid, and its gain is one. A fit on
generated channels has one gain for the cell, formed from training entries alone. The replay
applies it to the grid ahead of the engine and takes it out of the estimates that the engine
returns, outside the engine. What the equalizer of the pin leaves is a ratio and carries none.

No file of the pin is edited and nothing of this repository is imported: the standard library
where this module is imported, and the package of the pin where a configuration is formed.
ASCII only.
"""

import hashlib
import json
import math
import os
from pathlib import Path

METHOD = "ai_tukey_filter"
# The entries of the addendum: the recipe of the package and that of the room, each with a second fit, and a model
# that NVIDIA supplies. The probe is the model of the quick check, under the configuration of the tutorial of the pin:
# it shows that the path holds from a fit to a decode and is a row of nothing.
NAMES = ("ai_tukey_filter", "ai_tukey_filter_b", "ai_tukey_filter_site", "ai_tukey_filter_site_b",
         "ai_tukey_filter_released")
PROBE = "ai_tukey_filter_probe"
RELEASED = "ai_tukey_filter_released"
ENTRY_SCHEMA = "filter-entry/v1"
ENTRY_FILE = "entry.json"
RECORD_FILE = "trained_filter.json"
MODEL_FILES = ("model_params.flax", "model_config.yaml")
ROOT_ENV = "AERIAL_FRAMEWORK_ROOT"
AREA = "out/isac_ws/filters"
# The transform length of the fixtures of the pin, which the three other filters are configured with (tap.py).
FFT_SIZE = 2048
HYPERPARAMETERS = ("compressed_len", "d_model", "n_heads", "n_layers", "max_tau", "input_subsample_factor", "fft_size",
                   "delay_compensation_samples")
HALF_MAX = 65504.0


class EntryError(RuntimeError):
    """An entry of the trained filter cannot be used. The message names the entry and the file."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_entry(name):
    return name in NAMES or name == PROBE


def names():
    """Every name that the adapter takes for a trained configuration, the probe last."""
    return NAMES + (PROBE,)


def area(root=None):
    """Where the entries lie: below out/ of the copy of the pinned tree, by the mount that the container names."""
    root = root if root is not None else os.environ.get(ROOT_ENV)
    if not root:
        raise EntryError(f"the copy of the pinned tree is not named: {ROOT_ENV} is not set, and an entry of the trained "
                         "filter lies below its out/")
    return Path(root) / AREA


def directory(name, root=None):
    if not is_entry(name):
        raise EntryError(f"{name!r} is no entry of the trained filter: " + ", ".join(names()))
    return area(root) / name


def load(name, root=None):
    """The record of one entry, with both files of its model held to the hashes that the record names.

    Returns {"name", "directory", "files", "gain", "record"}. An entry without a model, with one
    file of two, or with a file whose hash is not that of its record is refused with the name of
    the file, and so is the entry of a supplied model without the record of who supplied it.
    """
    where = directory(name, root)
    path = where / ENTRY_FILE
    try:
        record = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise EntryError(f"the entry {name} has no readable {ENTRY_FILE} below {where}: {error}. The filter "
                         f"{METHOD} of the pin needs a trained model, and an entry is made of the files that a fit "
                         "left: python scripts/trained_filter.py run") from None
    if not isinstance(record, dict) or record.get("schema") != ENTRY_SCHEMA or record.get("entry") != name \
            or record.get("method") != METHOD:
        raise EntryError(f"{path} is no {ENTRY_SCHEMA} record of the entry {name} for the method {METHOD}")
    files = (record.get("model") or {}).get("files")
    if not isinstance(files, dict) or sorted(files) != sorted(MODEL_FILES):
        raise EntryError(f"{path} names the two files of its model by hash: " + " and ".join(MODEL_FILES))
    for item in MODEL_FILES:
        if not (where / item).is_file():
            raise EntryError(f"the entry {name} holds no {item} below {where}: a model is both of its files")
        found = file_sha256(where / item)
        if found != files[item]:
            raise EntryError(f"{item} of the entry {name} has the hash {found[:16]}, and its record names "
                             f"{str(files[item])[:16]}: the file is not the one that was fitted")
    gain = record.get("gain")
    value = gain.get("value") if isinstance(gain, dict) else None
    if type(value) not in (int, float) or not math.isfinite(value) or not value > 0:
        raise EntryError(f"{path} names no gain of the entry: a finite, positive real number, one where the fit read "
                         "channels at the level of the tap")
    if name == RELEASED and not str(record.get("supplied_by") or "").strip():
        raise EntryError(f"the entry {RELEASED} is a model that was supplied, and {path} does not say by whom")
    return {"name": name, "directory": where, "files": dict(files), "gain": float(value), "record": record}


def read_pin(where):
    """The configuration object that the pin forms of a model directory, at the transform length of its fixtures."""
    from ran.phy.jax.pusch.ai_tukey_filter import load_model_config_from_yaml

    return load_model_config_from_yaml(where, fft_size=FFT_SIZE)


def config(name, root=None, read=read_pin):
    """The configuration of the filter for one entry: AITukeyFilterConfig of the pin, by its own reader."""
    return read(load(name, root)["directory"])


def identity(name, root=None, read=read_pin):
    """What an engine of an entry is lowered with, as a record: the hyperparameters that the pin read and the two
    files of the model by hash. The path of the model and the name of the entry are no part of it."""
    entry = load(name, root)
    made = read(entry["directory"])
    return {"hyperparameters": {key: getattr(made, key) for key in HYPERPARAMETERS}, "model": dict(entry["files"])}


def gain_of(name, root=None):
    return load(name, root)["gain"] if is_entry(name) else 1.0


def scaled(grid, gain):
    """A grid of the stimulus under the gain of an entry, as the engine reads it: (half precision grid, cast record).

    The product is formed in single precision and cast to half precision once. A part beyond
    the largest half-precision number is refused: the gain is then no gain for this grid.
    """
    import numpy as np

    if gain == 1.0:
        return grid, {"gain": 1.0, "parts": int(grid.size), "inexact": 0}
    wide = np.asarray(grid, dtype=np.float32) * np.float32(gain)
    beyond = int((np.abs(wide) > HALF_MAX).sum())
    if beyond or not np.isfinite(wide).all():
        raise EntryError(f"under the gain {gain:g} of the entry {beyond} of {wide.size} parts of the grid lie beyond half "
                         "precision: the grid does not reach the engine at the level of the fit")
    half = wide.astype(np.float16)
    return np.ascontiguousarray(half), {"gain": float(gain), "parts": int(half.size),
                                        "inexact": int((half.astype(np.float32) != wide).sum())}


SCALED_OUTPUTS = ("matched_filter", "filtered", "interpolated")


def unscaled(outputs, names_, gain):
    """The outputs of an engine with the gain of its entry taken out: the three estimates divided by it.

    Nothing else that the tap returns is in the units of its grid. The soft bits are ratios, and
    what the equalizer of the pin leaves is one too: its post_eq_noise_var_db is the negative of
    its post_eq_sinr_db (ran/phy/jax/pusch/equalizer.py, post_eq_noisevar_sinr), the error of a
    symbol of unit power. They stay as the engine returned them.
    """
    import numpy as np

    if gain == 1.0:
        return list(outputs)
    made = []
    for name, value in zip(names_, outputs):
        value = np.asarray(value)
        if name in SCALED_OUTPUTS:
            value = (value.astype(np.float64) / gain).astype(value.dtype)
        made.append(value)
    return made
