"""Statistics on the input of the cuSense-like chain that fit no model (implementation index I-06.5, one entry of Sprint 6.2 read ahead).

The cuSense-like chain reads the uplink slots of one TDD period and a template of the room
without a target: its step background_magnitude subtracts the magnitude of the mean of the
target-absent training windows, as the published system subtracts a template of a run without a
target. This module asks what that input holds before a model reads it. It forms the same
difference with the functions of the accepted front end, ocudu_cuda_isac.sensing.cusense, and
reduces it to one number per window in three ways:

  template_energy           the mean square of d = |H_t| - |H_B| over the valid positions, with
                            the one template that the artifact of the chain holds
  template_energy_nearest   the same with one template for each clutter state of the training
                            group, and the least of the energies taken
  template_delay            of the difference to that nearest template: the mean power in the
                            delay bins from zero to a declared bound over the median power of
                            the other bins, with the power summed over the antennas first

It is a control of the cuSense-like chain and no chain of its own: it has no fit beyond its
templates and its threshold, and no native unit. A template is fitted on target-absent windows
of the training group alone. The clutter state of a training entry is a label of its
calibration, which a system that stores a template holds. The clutter state of a window that is
scored is never an input: score() takes none, and the template that a window is set against is
chosen from the window alone.

The fixed background subtraction in the magnitude domain is one entry of the comparison of
clutter suppression of Sprint 6.2. That ticket extends this module with its other entries and
rebuilds nothing of it.

NumPy on the CPU, with the accepted front end. ASCII only.

The module itself imports the standard library alone. NumPy and the front end, which imports
PyTorch, are imported by the functions that use them: the import rule of the sensing package
(tests/unit/test_core_imports.py, Sprint 3.3) imports every module of the package on a host
without NumPy and on one without PyTorch, and names the modules that it leaves out there.
"""

import hashlib
import json
import math
from pathlib import Path

SCHEMA = "template-control/v1"
MANIFEST_FILE = "templates.json"
STATISTICS = ("template_energy", "template_energy_nearest", "template_delay")
POOLED = "pooled"
# The runtime of the accepted front end, cusense.RUNTIME, written out: the front end is not imported here.
# tests/unit/test_template_control.py holds the two equal.
RUNTIME = "reference"
RULES = {
    "template_energy": "the mean over the valid positions of d^2, with d = |H_t| - |H_B| averaged over the DM-RS symbols "
                       "and H_B the one template of the chain",
    "template_energy_nearest": "the same with one template for each clutter state of the training group: the least of "
                               "the energies",
    "template_delay": "of d against the template of that least energy: the power of its transform along the positions, "
                      "summed over the antennas, as the mean of the bins 0 to the delay bin over the median of the bins "
                      "above it",
}


class TemplateError(ValueError):
    """A template or a statistic of the control is refused. The message says why."""


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


# ---------------------------------------------------------------- templates
def fit_templates(rows, means, counts, states):
    """The templates of the control from the calibration windows of a sample set.

    rows, means and counts are the calibration windows and their tensors, and states names the
    clutter state of each: the label of its calibration. A window of another group than
    training and a target-present window are refused by the accepted fit of the template.
    Returns {name: template}: the pooled template, which is the one that an artifact of the
    chain holds, and one for each state, each as cusense.fit_template returns it.
    """
    if not len(rows) or len(rows) != len(states) or len(rows) != len(means) or len(rows) != len(counts):
        raise TemplateError("a template is fitted on calibration windows, each with its tensors and its clutter state")
    if any(not isinstance(state, str) or not state or state == POOLED for state in states):
        raise TemplateError(f"a clutter state is a name, and {POOLED!r} names the template over every state")
    from . import cusense
    try:
        made = {POOLED: cusense.fit_template(list(rows), means, counts)}
        for state in sorted(set(states)):
            chosen = [index for index, held in enumerate(states) if held == state]
            made[state] = cusense.fit_template([rows[index] for index in chosen], means[chosen], counts[chosen])
    except cusense.CuSenseError as error:
        raise TemplateError(str(error)) from None
    return made


def difference(mean, count, template):
    """d = |H_t| - |H_B| averaged over the DM-RS symbols for one window: (d [A, K] float64, valid [A, K])."""
    from . import cusense
    try:
        return cusense.background_subtract(mean, count, template["values"], template["count"])
    except cusense.CuSenseError as error:
        raise TemplateError(str(error)) from None


def energy(d, valid):
    """The mean square of a difference over its valid positions. A window without a valid position has none: 0."""
    import numpy as np
    held = int(np.count_nonzero(valid))
    return float((np.where(valid, d, 0.0) ** 2).sum() / held) if held else 0.0


def delay_bin(bound_ns, positions, spacing_hz):
    """The delay bin of a bound: the bound over the width of a bin, rounded up to a whole bin.

    positions is the count of the positions along frequency and spacing_hz their spacing, so a
    bin is 1 / (positions * spacing_hz) wide: 54.47 ns on the 306 pilots of demo_20mhz and on its
    612 subcarriers, and 10.18 ns on the 1,638 pilots of ota_100mhz and on its 3,276 subcarriers.
    """
    if type(positions) is not int or positions < 4 or not spacing_hz > 0 or not bound_ns > 0:
        raise TemplateError("a delay bound takes a positive bound, four positions or more and their spacing")
    found = int(math.ceil(bound_ns * 1e-9 * positions * spacing_hz - 1e-9))
    found = max(found, 1)
    if found + 2 > positions // 2:
        raise TemplateError(f"the delay bound {bound_ns:g} ns is the bin {found} of {positions // 2 + 1}: it leaves no "
                            "bins above it to take a median of")
    return found


def delay_ratio(d, low):
    """The power of a difference in its delay bins 0 to low over the median power of the bins above them.

    d is real [A, K]. Its transform along the positions is taken per antenna and the power is
    summed over the antennas first. A difference without power above the bound gives the ratio
    of its power to the smallest positive float.
    """
    import numpy as np
    power = (np.abs(np.fft.rfft(np.asarray(d, dtype=np.float64), axis=1)) ** 2).sum(axis=0)
    if low + 1 >= power.shape[0]:
        raise TemplateError("the delay bound leaves no bin above it")
    return float(power[:low + 1].mean() / max(float(np.median(power[low + 1:])), 1e-300))


def score_window(mean, count, templates, low):
    """The three statistics of one window, and the name of the template that lies nearest to it.

    The nearest template is the one of the least energy among the templates of the clutter
    states. It is chosen from the window alone.
    """
    import numpy as np
    states = sorted(name for name in templates if name != POOLED)
    if POOLED not in templates or not states:
        raise TemplateError(f"the control reads the template {POOLED!r} and one template for each clutter state")
    d, valid = difference(mean, count, templates[POOLED])
    found, nearest, held = {"template_energy": energy(d, valid)}, None, None
    for state in states:
        d, valid = difference(mean, count, templates[state])
        value = energy(d, valid)
        if nearest is None or value < found["template_energy_nearest"]:
            found["template_energy_nearest"], nearest, held = value, state, np.where(valid, d, 0.0)
    found["template_delay"] = delay_ratio(held, low)
    return found, nearest


def score(means, counts, templates, low, states=None):
    """The three statistics of every window of a set: ({statistic: [float]}, [nearest template]).

    states must be None: the clutter state of a window that is scored is never an input. The
    argument exists so that a caller that passes one is refused, and not silently ignored.
    """
    if states is not None:
        raise TemplateError("the clutter state of a window that is scored is never an input of a statistic: the state of "
                            "a training entry is a label of its calibration, and that of a validation or a held-out "
                            "window is read by the evaluator alone")
    if len(means) != len(counts):
        raise TemplateError("there is one mean and one count per window")
    made, chosen = {name: [] for name in STATISTICS}, []
    for index in range(len(means)):
        found, nearest = score_window(means[index], counts[index], templates, low)
        for name in STATISTICS:
            made[name].append(found[name])
        chosen.append(nearest)
    return made, chosen


# ---------------------------------------------------------------- the templates as an artifact
def write_templates(directory, templates, spec, calibration, delay):
    """Write the templates of one arm into a new directory, with a manifest that names each by its hash. Returns it.

    calibration says what the templates were fitted on: the group, the label, the count of the
    windows and the hash of their sample file. delay is the bound of the delay statistic with
    the bin it gives on this support.
    """
    import numpy as np
    from . import cusense
    directory = Path(directory)
    if directory.exists():
        raise TemplateError(f"{directory} already exists. The templates of an arm are never overwritten.")
    if calibration.get("group") != "training" or calibration.get("label") != 0:
        raise TemplateError("the templates of the control are fitted on target-absent windows of the training group")
    directory.mkdir(parents=True)
    listed = {}
    for name in sorted(templates):
        values = np.ascontiguousarray(templates[name]["values"], dtype="<c8")
        count = np.ascontiguousarray(templates[name]["count"], dtype="<u4")
        if list(values.shape) != cusense.shape_of(spec) or values.shape != count.shape:
            raise TemplateError(f"the template {name} has the shape {list(values.shape)}, and a window of the "
                                f"specification {cusense.shape_of(spec)}")
        (directory / f"{name}.c64").write_bytes(values.tobytes())
        (directory / f"{name}.count.u4").write_bytes(count.tobytes())
        listed[name] = {"file": f"{name}.c64", "sha256": _sha256(values.tobytes()), "count_file": f"{name}.count.u4",
                        "count_sha256": _sha256(count.tobytes()), "shape": list(values.shape),
                        "state": None if name == POOLED else name, "fitted_on": dict(templates[name]["fitted_on"])}
    manifest = {"schema": SCHEMA, "spec_id": spec["spec_id"], "spec_sha256": cusense.spec_sha256(spec),
                "statistics": dict(RULES), "templates": listed, "calibration": dict(calibration), "delay": dict(delay),
                "runtime": RUNTIME}
    manifest["sha256"] = _sha256(canonical(manifest))
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return manifest


def open_templates(directory, sha256=None):
    """Verify the templates of one arm and return (manifest, {name: template})."""
    import numpy as np
    directory = Path(directory)
    try:
        manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise TemplateError(f"{directory} holds no readable {MANIFEST_FILE}: {error}") from None
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA \
            or manifest.get("sha256") != _sha256(canonical({key: value for key, value in manifest.items() if key != "sha256"})):
        raise TemplateError(f"{directory / MANIFEST_FILE} is no {SCHEMA} object with the hash it names")
    if sha256 is not None and manifest["sha256"] != sha256:
        raise TemplateError(f"the templates have the hash {manifest['sha256']}, and {sha256} was asked for")
    made, names = {}, {MANIFEST_FILE}
    for name, entry in manifest["templates"].items():
        try:
            values, count = (directory / entry["file"]).read_bytes(), (directory / entry["count_file"]).read_bytes()
        except OSError as error:
            raise TemplateError(f"the template {name} is not whole: {error}") from None
        if _sha256(values) != entry["sha256"] or _sha256(count) != entry["count_sha256"]:
            raise TemplateError(f"the template {name} does not have the hash that its manifest names: the background was "
                                "altered")
        shape = tuple(entry["shape"])
        made[name] = {"values": np.frombuffer(values, dtype="<c8").reshape(shape),
                      "count": np.frombuffer(count, dtype="<u4").reshape(shape), "fitted_on": entry["fitted_on"]}
        names.update((entry["file"], entry["count_file"]))
    extra = sorted(path.name for path in directory.iterdir() if path.name not in names)
    if extra:
        raise TemplateError(f"the templates hold {extra[0]}, which their manifest does not list")
    return manifest, made
