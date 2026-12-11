"""The kept job of I-08 as the interval sweep reads it, and the place of the target (implementation index I-08.5).

A half step behind I-08, selector srs_sdk_baseline. This step launches no receiver and traces
no set. It reads two kept jobs: that of I-07 through the reader of I-08, for the occasions of
this project's chain, and that of I-08 itself, results/runs/i08-baseline-<plan>/<cell>, for the
traces that the SDK's own writer wrote, the frozen arm at_point at the interval of 32
occasions, its decisions and the head i32.

  Kept          the job of I-08 at one cell, read as that job wrote it: every file that this
                step reads of it is held against the hash that a record of that job binds it
                by, and the record of at_point against the hash it names
  place_of      the place of the target in one window: the peak, inside the search region, of
                the delay-Doppler map of the stored channel g H on the comb with the window
                mean removed. No taper and no correction; the map is sampled finer than its
                cell by zero padding, as the diagnostic of I-08 sampled its own
  places        the place of the target in every window of the target-present member of some
                entries, for several intervals at once, from the sets

The stored channel is the oracle stage of I-08. It holds no noise, so the place it gives is
that of the mover where the window holds moving power and is none where it holds none: a
window in which the target stands still has no place, and an alert of it is counted as that.
"""

import json
import math
from pathlib import Path

import numpy as np

from ..evaluation import srs_baseline as sb
from ..evaluation import srs_sweep as sweep
from . import channel_sources as kept_reader
from . import episode as episodes
from . import srs_baseline as baseline
from . import stage_views as views

CASES = baseline.CASE_NAMES  # {"a": "negatives", "b": "positives"}
READS = ("export", "trace", "shipped", "point", "detect", "chain", "rows")
RECORDS = {"export": "export.json", "trace": "trace.json", "shipped": "as_shipped.json", "point": "at_point.json",
           "detect": "detect.json", "chain": "chain.json", "rows": "rows.json"}
VERIFY_FILE = "verify.json"


class KeptError(ValueError):
    """The job of I-08 does not hold what this step reads of it, or a file is not what that job wrote."""


def read_json(path):
    try:
        return kept_reader.read_json(path)
    except kept_reader.SourceStageError as error:
        raise KeptError(str(error)) from None


# ---------------------------------------------------------------- the kept job of I-08 at one cell
class Kept:
    """The job of I-08 at one cell, read as that job wrote it."""

    def __init__(self, job, cell, locate=None):
        self.job, self.cell, self.directory = Path(job), cell, Path(job) / cell
        # locate turns a path that a record of the job names into a path of this host: the tool of the job
        # names a file as its own tool shows it, relative to the checkout where it lies inside it.
        self.locate = locate or Path
        missing = [name for name in RECORDS.values() if not (self.directory / name).is_file()]
        if missing or not (self.job / VERIFY_FILE).is_file():
            raise KeptError(f"{self.directory} holds no complete job of {sweep.PARENT}: "
                            + (f"{missing[0]} is missing" if missing else f"{VERIFY_FILE} is missing"))
        self.records = {stage: read_json(self.directory / name) for stage, name in RECORDS.items()}
        for stage in READS:
            if self.records[stage].get("cell", cell) != cell:
                raise KeptError(f"{self.directory / RECORDS[stage]} is the record of another cell than {cell}")
        self.checked = []
        self._exports = {}

    def __getitem__(self, stage):
        return self.records[stage]

    def _hold(self, path, wanted, what):
        found = baseline.sha256_file(path)
        if found != wanted:
            raise KeptError(f"{path} is not {what} that a record of the job of {sweep.PARENT} binds: its hash is "
                            f"{found[:16]}, and the record holds {str(wanted)[:16]}")
        self.checked.append({"file": str(path), "sha256": found, "bytes": path.stat().st_size})

    def capture(self, name):
        """The trace of one member of the pair, as the SDK's writer left it."""
        return self.directory / "trace" / name / "srs_iq.trace"

    def exported(self, name):
        """The export of one member of the pair: (its record, the times of arrival of each member in ns)."""
        if name not in self._exports:
            try:
                self._exports[name] = baseline.read_export(self.directory / "export" / name)
            except (baseline.ExportError, kept_reader.SourceStageError, OSError, ValueError, KeyError) as error:
                raise KeptError(f"{self.directory / 'export' / name}: {error}") from None
        return self._exports[name]

    def verify(self):
        """Hold every file that this step reads of the job against the hash that the job binds it by. Returns the count.

        The traces by the hash of trace.json, the exports by the hashes of export.json, the
        record of at_point by the hash it names, the decisions and the results documents of
        at_point by the hashes of detect.json, and the scores of the head i32 by the hash of
        chain.json. A hash says that a file is intact; that this tree still reads it as the tree
        that wrote it did is shown by the decisions formed again (rule 21 of the testing page).
        """
        export, trace, point, detect, chain = (self.records[stage] for stage in ("export", "trace", "point", "detect",
                                                                                 "chain"))
        try:
            for name in CASES.values():
                made, _ = self.exported(name)
                where = self.directory / "export" / name
                self._hold(where / baseline.EXPORT_FILE, export["cases"][name]["export_sha256"], "the export")
                self._hold(where / made["grid"]["file"], made["grid"]["sha256"], "the grid")
                self._hold(where / made["occasions"]["file"], made["occasions"]["sha256"], "the list of occasions")
                self._hold(self.capture(name), trace["traces"][name]["sha256"], "the trace")
            if point["sha256"] != sb.sha256_of({key: value for key, value in point.items() if key != "sha256"}):
                raise KeptError(f"{self.directory / RECORDS['point']} does not have the hash it names")
            if detect["baseline_record_sha256"] != point["sha256"] or chain["baseline_record_sha256"] != point["sha256"]:
                raise KeptError(f"{self.directory}: the decisions or the chain of the job name another record of "
                                f"{sweep.ARM} than the job holds")
            arm = detect["arms"].get(sweep.ARM)
            if arm is not None:
                self._hold(self.directory / arm["decisions"]["file"], arm["decisions"]["sha256"], "the decisions")
                for name in CASES.values():
                    results = arm["runs"][name]["results"]
                    self._hold(Path(self.locate(results["file"])), results["sha256"], "the results document")
            for head in chain["heads"]:
                self._hold(self.directory / head["scores"]["file"], head["scores"]["sha256"], "the scores")
        except (KeyError, TypeError) as error:
            raise KeptError(f"{self.directory}: a record of the job of {sweep.PARENT} is incomplete: {error!r}") from None
        return len(self.checked)

    def results(self, name):
        """The results document of at_point on one member of the pair, as the SDK wrote it; None where the arm is blocked."""
        arm = self.records["detect"]["arms"].get(sweep.ARM)
        if arm is None:
            return None
        return read_json(Path(self.locate(arm["runs"][name]["results"]["file"])))

    def decisions(self):
        """The decisions of at_point that the job kept, one line per member of both traces; None where it is blocked."""
        arm = self.records["detect"]["arms"].get(sweep.ARM)
        if arm is None:
            return None
        text = (self.directory / arm["decisions"]["file"]).read_text(encoding="ascii")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def head(self, tag):
        """The head of this project's chain on one window of the job, with its scores: (head, scores)."""
        try:
            head = next(item for item in self.records["chain"]["heads"] if item["window"] == tag)
        except StopIteration:
            raise KeptError(f"{self.directory}: the job of {sweep.PARENT} holds no head of the window {tag}") from None
        return head, read_json(self.directory / head["scores"]["file"])


# ---------------------------------------------------------------- the place of the target
def region_bins(region, resolution_ns, pilots, oversampling):
    """The delay bins of an oversampled map that lie inside a search region: (indices of the transform, delays in ns).

    The region is the delay bins of this project's view with half a cell on either side, closed
    below and open above, as the checker of I-08 holds an observation to it. In steps of the
    oversampled map that is a range of whole numbers, formed in whole numbers.
    """
    step = resolution_ns / oversampling
    steps = np.arange(-(oversampling // 2), ((2 * region["delay_bins"] - 1) * oversampling + 1) // 2)
    return (steps % (oversampling * pilots)).astype(np.int64), steps * step


def place_of(channel, region, resolution_ns, period_s, oversampling=8, floor_db=120.0):
    """The place of the target in one window, from the stored channel on the comb: [occasion, rx, pilot].

    The window mean is removed, which leaves what moved. The delay axis is the inverse transform
    over the comb and the Doppler axis the transform over the occasions, as the delay-Doppler
    chain of this project forms them, without a taper and without a correction; both are
    sampled oversampling times finer than their cell. The place is the peak of the power, summed
    over the antennas, inside the search region. Returns {"delay_ns", "doppler_hz",
    "peak_over_median_db", "moving_db"}, or None where the window holds less moving power than
    floor_db under its whole power: a target that stands still has no place.
    """
    held = np.asarray(channel, dtype=np.complex128)
    if held.ndim != 3 or held.shape[0] < 2:
        raise KeptError("the place of a target is formed from a window [occasion, rx, pilot] of two occasions or more")
    occasions, _, pilots = held.shape
    whole = float(np.sum(np.abs(held) ** 2))
    moving = held - held.mean(axis=0, keepdims=True)
    left = float(np.sum(np.abs(moving) ** 2))
    if not whole > 0 or not left > 0 or 10.0 * math.log10(left / whole) < -float(floor_db):
        return None
    bins, delays = region_bins(region, resolution_ns, pilots, oversampling)
    size = oversampling * occasions
    delay = np.fft.ifft(moving, n=oversampling * pilots, axis=2)[:, :, bins]
    power = (np.abs(np.fft.fft(delay, n=size, axis=0)) ** 2).sum(axis=1)
    row, column = np.unravel_index(int(np.argmax(power)), power.shape)
    median = float(np.median(power))
    shift = (row if row < size - size // 2 else row - size) / (size * period_s)
    return {"delay_ns": float(delays[column]), "doppler_hz": float(shift),
            "peak_over_median_db": 10.0 * math.log10(float(power[row, column]) / median) if median > 0 else None,
            "moving_db": 10.0 * math.log10(left / whole)}


def stored_channel(source, row, case, resource):
    """The stored channel g H on the comb of every occasion of one member of an entry: [occasion, rx, pilot]."""
    comb, start = baseline.comb_of(resource), resource["srs"]["start_symbol"]
    entry = views.Entry(Path(row["directory"]))
    try:
        made = [views.scaled_channel(entry.h(case, index)[:, start, :][:, comb], row["grid_gain"])
                for index, _, _, _ in source.occasions(row, case)]
    except (views.StageViewError, baseline.ExportError, OSError, KeyError, ValueError) as error:
        raise KeptError(f"the stored channel of the entry {row['episode_id']} was not read: {error}") from None
    finally:
        entry.close()
    return np.stack(made)


def places(source, rows, entries, resource, region, period_s, place):
    """The place of the target in every window of the target-present member of some entries: {tag: [line]}.

    entries are those of sweep.entries_of. A line names its window as a decision of the
    released chain names it, by entry of the set, member and first occasion, and holds the place
    or None. place is the declared rule of the study: its oversampling and its floor.
    """
    case = next(name for name, label in episodes.CASES.items() if label)
    resolution = region["delay_resolution_ns"]
    made = {entry["tag"]: [] for entry in entries}
    for row in rows:
        held = stored_channel(source, row, case, resource)
        for entry in entries:
            if held.shape[0] % entry["occasions"]:
                raise KeptError(f"the entry {row['episode_id']} holds {held.shape[0]} occasions, which windows of "
                                f"{entry['occasions']} do not divide")
            for first, stop in sweep.windows_of(held.shape[0], entry["occasions"]):
                found = place_of(held[first:stop], region, resolution, period_s, place["oversampling"], place["floor_db"])
                made[entry["tag"]].append({"episode_id": row["episode_id"], "case": case, "first_occasion": first,
                                           "occasions": entry["occasions"], "place": found})
    return made


__all__ = ["KeptError", "Kept", "place_of", "places", "stored_channel", "region_bins"]
