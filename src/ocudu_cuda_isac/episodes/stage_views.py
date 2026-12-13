"""The four receiver stages of one opportunity on one pilot support (implementation index I-06, selector domain_matrix).

A replay of a research set through the staged harness keeps two records of every opportunity: the
pilot least squares of the observer, the stage O2, and the receiver's own estimate, the stage O3.
This module forms the two other stages offline, and puts all four on the pilot elements of the
grant, so that a sensing chain is fitted and tested on each of them through one code path and the
stage is the one factor of a comparison:

  o0_reference   g H on the pilot elements: the stored channel of the episode as it enters the
                 grid, with the grid gain of the replay and without noise, storage or an
                 estimator. Evaluator only
  o1_grid        the least squares that a sensor would compute from the grid exported at ingress.
                 The grid is formed from the stored H, X and W by the arithmetic of the channel
                 application, in its order and precision, and stored as the receiver stores it,
                 complex bf16; the least squares is the kernel of the observer. Both are those of
                 ocudu_cuda_isac.episodes.grid_apply and ocudu_cuda_isac.sensing.pilot_ls, written
                 here for whole arrays: the same operations on the same operands, one by one
  o2_pilot_ls    the record of the observer, as it is
  o3_executed    the receiver's estimate at the pilot subcarriers of each DM-RS symbol: the values
                 that the resident kernels wrote there, widened from FP16 once. Nothing is
                 interpolated and nothing is averaged

A view of a stage is a list of records in the layout of the observer, ocudu_o2_comb_c64, one per
opportunity, with the header of the O2 record of that opportunity: its keys, its allocation, its
array and its sample times. The accepted streams of the two chains bind their input entry to that
layout and to the stage code of the observer, so a view carries both, whatever stage it holds.
The stage of a view is the name it is kept under and a field of the run that made it, and a view
is no record of a receiver: it is formed offline, from an archive, and is published on no ring.

On the pilot support the least squares of o1_grid equals o2_pilot_ls: an ingress tap exposes on
the pilots what the pilot stage exposes. compare() states that for every opportunity of a replay.

NumPy on the CPU. Nothing here is imported by the sensing package.
"""

import numpy as np

from ..sensing import native_estimate as o3_reference
from ..sensing import obs
from ..sensing import pilot_ls as o2_reference
from . import episode as episodes

STAGES = ("o0_reference", "o1_grid", "o2_pilot_ls", "o3_executed")
VIEW_LAYOUT, VIEW_DTYPE = o2_reference.LAYOUT, o2_reference.DTYPE
# The steps that a view names in its header: what was done to the grid to obtain its values.
STEPS = {"o0_reference": 0, "o1_grid": 1, "o2_pilot_ls": 1}
STEP_BITS = {name: bit for bit, name in obs.STEPS.items()}
RULES = {
    "o0_reference": "g H[rx, symbol, subcarrier] on the pilot elements, each part computed in double precision and "
                    "converted to single precision once",
    "o1_grid": "Y = bf16(single(g (H X + W))) on the pilot elements, then H = Y conj(X) / |X|^2 in double precision "
               "from single-precision operands, converted to single precision once",
    "o2_pilot_ls": "the record of the observer, unchanged",
    "o3_executed": "the receiver's estimate at the pilot subcarriers of each DM-RS symbol, widened from FP16 once",
}


class StageViewError(ValueError):
    """A stage cannot be formed on the pilot support of a record. The message says why."""


# ---------------------------------------------------------------- arithmetic on whole arrays
def bf16(values):
    """Round float32 values the way the pinned resource grid stores them. The array form of grant.bf16."""
    raw = np.ascontiguousarray(values, dtype="<f4").view("<u4").astype(np.uint64)
    raw = (raw + 0x7FFF + ((raw >> 16) & 1)) & 0xFFFF0000
    return raw.astype("<u4").view("<f4")


def grid_values(h, x, w, gain):
    """The values that the receiver grid stores at some elements: complex64 of the shape of h.

    h is the channel of one transmit port, x the transmit grid and w the noise at those elements,
    as the complex64 arrays hold them. Each product is formed as (hr xr - hi xi, hr xi + hi xr),
    the noise is added, each part is multiplied by the gain in double precision, converted to
    single precision and stored as complex bf16: grid_apply.apply and grid_apply.stored for one
    transmit port, operation by operation.
    """
    if type(gain) not in (int, float) or not np.isfinite(gain) or not gain > 0:
        raise StageViewError("the grid gain of a replay is a finite, positive real number")
    hr, hi = np.asarray(h.real, dtype=np.float64), np.asarray(h.imag, dtype=np.float64)
    xr, xi = np.asarray(x.real, dtype=np.float64), np.asarray(x.imag, dtype=np.float64)
    wr, wi = np.asarray(w.real, dtype=np.float64), np.asarray(w.imag, dtype=np.float64)
    real = ((hr * xr - hi * xi) + wr) * float(gain)
    imag = ((hr * xi + hi * xr) + wi) * float(gain)
    if not (np.isfinite(real).all() and np.isfinite(imag).all()):
        raise StageViewError("channel application produced a nonfinite value")
    made = np.empty(real.shape, dtype="<c8")
    made.real, made.imag = bf16(real.astype("<f4")), bf16(imag.astype("<f4"))
    return made


def least_squares(received, reference):
    """The pilot least squares of whole arrays: (values complex64, valid bool). The array form of pilot_ls.ls.

    received and reference hold single-precision parts. A reference of zero power is refused,
    and an estimate that is not finite as single precision is zero with a false validity bit.
    """
    yr, yi = np.asarray(received.real, dtype=np.float64), np.asarray(received.imag, dtype=np.float64)
    xr, xi = np.asarray(reference.real, dtype=np.float64), np.asarray(reference.imag, dtype=np.float64)
    d = xr * xr + xi * xi
    if (d == 0).any():
        raise StageViewError("a configured pilot has zero reference power")
    with np.errstate(over="ignore", invalid="ignore"):
        hr = ((yr * xr + yi * xi) / d).astype("<f4")
        hi = ((yi * xr - yr * xi) / d).astype("<f4")
    valid = np.isfinite(hr) & np.isfinite(hi)
    made = np.zeros(hr.shape, dtype="<c8")
    made.real, made.imag = np.where(valid, hr, 0), np.where(valid, hi, 0)
    return made, valid


def scaled_channel(h, gain):
    """g H as complex64: the channel as it enters the grid. Each part in double precision, converted once."""
    if type(gain) not in (int, float) or not np.isfinite(gain) or not gain > 0:
        raise StageViewError("the grid gain of a replay is a finite, positive real number")
    made = np.empty(np.shape(h), dtype="<c8")
    made.real = (np.asarray(h.real, dtype=np.float64) * float(gain)).astype("<f4")
    made.imag = (np.asarray(h.imag, dtype=np.float64) * float(gain)).astype("<f4")
    return made


# ---------------------------------------------------------------- the pilot rectangle of a grant
class Lattice:
    """The pilot rectangle of one sensing source: its rows, its columns, and the pilot of each element.

    source is the compiled source of ocudu_cuda_isac.sensing.pilot_ls, as a plan binds it to a
    grant. An element of the rectangle that holds no pilot of the record is a hole: its value is
    zero and its validity bit false in every stage.
    """

    def __init__(self, source):
        self.symbols, self.subcarriers = list(source.symbols), list(source.subcarriers)
        self.planes, self.step = source.rx_planes, source.subcarrier_step
        which = np.array([[-1 if cell is None else cell for cell in row] for row in source.cells], dtype=np.int64)
        self.filled = which >= 0
        self.which = np.where(self.filled, which, 0)
        self.reference = np.array(source.reference, dtype="<c8")
        self.shape = (self.planes, len(self.symbols), len(self.subcarriers))
        self.elements = int(np.prod(self.shape))

    def take(self, array):
        """The elements of the rectangle out of an array whose last two axes are symbol and subcarrier."""
        return np.asarray(array[..., self.symbols, :][..., self.subcarriers])

    def pilots(self):
        """The reference symbol of each element of the rectangle. A hole holds one, and is masked afterwards."""
        made = self.reference[self.which]
        return np.where(self.filled, made, 1)


def o1_view(lattice, h, x, w, gain):
    """The stage o1_grid of one opportunity: (values [rx plane, symbol, pilot] complex64, valid).

    h is [rx, symbol, subcarrier] of one transmit port, x [symbol, subcarrier] of that port and
    w [rx, symbol, subcarrier], over the whole carrier grid of the opportunity.
    """
    grid = grid_values(lattice.take(h), lattice.take(x)[None], lattice.take(w), gain)
    values, valid = least_squares(grid, lattice.pilots()[None])
    valid = valid & lattice.filled[None]
    return np.where(valid, values, 0).astype("<c8"), valid


def o0_view(lattice, h, gain):
    """The stage o0_reference of one opportunity: g H on the pilot elements. Evaluator only."""
    values = scaled_channel(lattice.take(h), gain)
    valid = np.isfinite(values.real) & np.isfinite(values.imag) & lattice.filled[None]
    return np.where(valid, values, 0).astype("<c8"), valid


def o2_view(record):
    """The stage o2_pilot_ls of one opportunity, from its record: (values, valid) in the layout of the record."""
    shape = tuple(record.shape)
    elements = int(np.prod(shape))
    if obs.LAYOUTS.get(record.header["layout"]) != VIEW_LAYOUT or len(record.payload) != 8 * elements:
        raise StageViewError("the record is not in the layout of the observer")
    values = np.frombuffer(record.payload, dtype="<c8").reshape(shape)
    bits = np.unpackbits(np.frombuffer(record.mask, dtype=np.uint8), bitorder="little")[:elements]
    return values, bits.reshape(shape).astype(bool)


def o3_view(record, base):
    """The stage o3_executed of one opportunity on the pilot support of its O2 record: (values, valid).

    record is the O3 record of the opportunity, [dmrs_symbol][prb][rx_port][subcarrier_in_prb] as
    complex FP16, and base its O2 record. The receive planes are put in the order of the O2
    record by their array elements. A pilot outside the allocation of the estimate is refused.
    """
    header, wanted = record.header, base.header
    if obs.LAYOUTS.get(header["layout"]) == VIEW_LAYOUT:
        return viewed_estimate(record, base)
    if obs.LAYOUTS.get(header["layout"]) != o3_reference.LAYOUT or header["rank"] != 4:
        raise StageViewError("the record is not the receiver's estimate in the layout ocudu_o3_fp16")
    if (header["episode"], header["opportunity"], header["absolute_slot"]) \
            != (wanted["episode"], wanted["opportunity"], wanted["absolute_slot"]):
        raise StageViewError("the two records are not of one opportunity")
    if header["dmrs_symbols"] != wanted["dmrs_symbols"] or header["rx_count"] != wanted["rx_count"]:
        raise StageViewError("the two records do not hold the same DM-RS symbols on the same number of receive planes")
    symbols, blocks, rx, per_block = record.shape
    elements = symbols * blocks * rx * per_block
    if len(record.payload) != o3_reference.ELEMENT_BYTES * elements:
        raise StageViewError("the payload of the estimate does not have the size of its shape")
    parts = np.frombuffer(record.payload, dtype="<f2").astype("<f4").reshape(symbols, blocks, rx, per_block, 2)
    values = (parts[..., 0] + 1j * parts[..., 1]).astype("<c8").transpose(2, 0, 1, 3).reshape(rx, symbols, blocks * per_block)
    bits = np.unpackbits(np.frombuffer(record.mask, dtype=np.uint8), bitorder="little")[:elements].astype(bool)
    valid = bits.reshape(symbols, blocks, rx, per_block).transpose(2, 0, 1, 3).reshape(rx, symbols, blocks * per_block)
    columns = wanted["first_subcarrier"] - header["first_subcarrier"] \
        + wanted["subcarrier_step"] * np.arange(wanted["subcarrier_count"])
    if header["subcarrier_step"] != 1 or columns.min() < 0 or columns.max() >= blocks * per_block:
        raise StageViewError("a pilot of the O2 record lies outside the allocation of the estimate")
    mine, theirs = list(header["antenna_map"][:rx]), list(wanted["antenna_map"][:rx])
    if sorted(mine) != sorted(theirs):
        raise StageViewError("the two records were not taken on one array")
    order = [mine.index(element) for element in theirs]
    values, valid = values[order][:, :, columns], valid[order][:, :, columns]
    valid = valid & np.isfinite(values.real) & np.isfinite(values.imag)
    return np.where(valid, values, 0).astype("<c8"), valid


def viewed_estimate(record, base):
    """An executed estimate that lies on the pilot support of its O2 record already: (values, valid).

    The import of a second receiver writes its filtered estimate so, in the layout of the
    observer, where the estimate of DeepSig-OCUDU covers every subcarrier of its allocation. It
    is read here as that one is read: the record of the same opportunity, on the same pilots and
    the same array, with its planes in the order of the O2 record.
    """
    header, wanted = record.header, base.header
    if (header["episode"], header["opportunity"], header["absolute_slot"]) \
            != (wanted["episode"], wanted["opportunity"], wanted["absolute_slot"]):
        raise StageViewError("the two records are not of one opportunity")
    same = ("first_subcarrier", "subcarrier_step", "subcarrier_count", "dmrs_symbols", "rx_count")
    if tuple(record.shape) != tuple(base.shape) or any(header[name] != wanted[name] for name in same):
        raise StageViewError("an estimate on the pilot support does not lie on the pilots of its O2 record")
    rx = header["rx_count"]
    mine, theirs = list(header["antenna_map"][:rx]), list(wanted["antenna_map"][:rx])
    if sorted(mine) != sorted(theirs):
        raise StageViewError("the two records were not taken on one array")
    values, valid = o2_view(record)
    order = [mine.index(element) for element in theirs]
    values, valid = values[order], valid[order]
    valid = valid & np.isfinite(values.real) & np.isfinite(values.imag)
    return np.where(valid, values, 0).astype("<c8"), valid


def view_record(base, values, valid, steps):
    """A record of a view: the header of the O2 record of the opportunity with the values of another stage.

    steps is the bit set of the producer steps that the values went through. The record carries
    no digest: a view is formed offline and is hashed with the windows that are made of it.
    """
    shape = tuple(base.shape)
    if values.shape != shape or valid.shape != shape:
        raise StageViewError(f"a view of the shape {list(values.shape)} does not fit a record of the shape {list(shape)}")
    payload = np.ascontiguousarray(np.where(valid, values, 0), dtype="<c8").tobytes()
    mask = np.packbits(np.ascontiguousarray(valid, dtype=np.uint8).ravel(), bitorder="little").tobytes()
    header = dict(base.header, producer_steps=int(steps), payload_bytes=len(payload), mask_bytes=len(mask),
                  valid=int(valid.sum()), digest_kind=0, digest=bytes(32))
    return obs.Record(header, base.host, mask, payload, depth=base.depth)


def steps_of(record):
    """The producer steps of a record as its header holds them: a bit set."""
    return int(record.header["producer_steps"])


def step_names(bits):
    return [name for bit, name in obs.STEPS.items() if bits & bit]


def compare(values, valid, other, other_valid, tolerance=None):
    """Two stages of one opportunity on one support, element by element: what differs and by how much.

    tolerance, {"absolute", "relative"}, is the declared tolerance of the arithmetic: an element
    lies beyond it when its difference exceeds absolute + relative * the magnitude of the second
    stage. Without one, an element that is not bit-identical lies beyond it.
    """
    if values.shape != other.shape or values.dtype != np.dtype("<c8") or other.dtype != np.dtype("<c8"):
        raise StageViewError("the two stages do not lie on one support as complex64")
    both = valid & other_valid
    difference = np.abs(values.astype(np.complex128) - other.astype(np.complex128))
    magnitude = np.abs(other.astype(np.complex128))
    first, second = np.ascontiguousarray(values).view("<u4"), np.ascontiguousarray(other).view("<u4")
    same = (first == second).reshape(values.shape + (2,)).all(axis=-1)
    allowed = 0.0 if tolerance is None else tolerance["absolute"] + tolerance["relative"] * magnitude
    beyond = (~same if tolerance is None else difference > allowed) & both
    return {"elements": int(values.size), "valid_in_both": int(both.sum()),
            "validity_differs": int((valid != other_valid).sum()), "bit_identical": int((same & both).sum()),
            "beyond_tolerance": int(beyond.sum()),
            "largest_absolute": float(difference[both].max()) if both.any() else 0.0,
            "largest_relative": float((difference[both] / np.maximum(magnitude[both], 1e-300)).max()) if both.any() else 0.0}


def merge_comparisons(found):
    """The comparisons of many opportunities as one: counts added, the largest difference kept."""
    made = {"opportunities": len(found), "elements": 0, "valid_in_both": 0, "validity_differs": 0, "bit_identical": 0,
            "beyond_tolerance": 0, "largest_absolute": 0.0, "largest_relative": 0.0}
    for item in found:
        for name in ("elements", "valid_in_both", "validity_differs", "bit_identical", "beyond_tolerance"):
            made[name] += item[name]
        for name in ("largest_absolute", "largest_relative"):
            made[name] = max(made[name], item[name])
    return made


def within(comparison):
    """Does a comparison hold? Every element valid in both stages, no validity bit apart, none beyond the tolerance."""
    return comparison["validity_differs"] == 0 and comparison["valid_in_both"] > 0 and comparison["beyond_tolerance"] == 0


# ---------------------------------------------------------------- the arrays of an entry
class Entry:
    """The three arrays of one episode entry, mapped and not read: H of both cases and W."""

    def __init__(self, directory):
        self.directory = directory
        self._maps = {}

    def _open(self, name):
        if name not in self._maps:
            self._maps[name] = np.load(self.directory / name, mmap_mode="r", allow_pickle=False)
        return self._maps[name]

    def h(self, case, index):
        """H of one case at one opportunity for transmit port 0: [rx, symbol, subcarrier]."""
        stored = self._open(episodes.FILES[case])
        if stored.ndim != 5 or stored.shape[2] != 1:
            raise StageViewError(f"{self.directory}: the channel is not [opportunity, rx, one tx, symbol, subcarrier]: "
                                 "this step forms the stages of one transmit port")
        return stored[index, :, 0]

    def w(self, index):
        return self._open(episodes.FILES["w"])[index]

    def close(self):
        self._maps.clear()


def transmit_grid(path):
    """The transmit grid of a grant store, x.npy, for port 0: [symbol, subcarrier], mapped."""
    stored = np.load(path, mmap_mode="r", allow_pickle=False)
    if stored.ndim != 3 or stored.shape[0] != 1 or stored.dtype != np.dtype("<c8"):
        raise StageViewError(f"{path} is not the complex64 transmit grid [one tx, symbol, subcarrier] of a grant")
    return stored[0]
