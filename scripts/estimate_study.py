#!/usr/bin/env python3
"""The study behind the parity tolerances of the receiver's estimate, at the block count of a cell.

Sprint 5.2 declared its tolerances for the stage O3 on a CPU model of the three steps of the
receiver's estimate, on calibration channels of 51 resource blocks. This tool runs that model at
any block count, so that the tolerances of another cell are declared on a study of that cell and
not carried over. It needs no device and no build: the model is
src/ocudu_cuda_isac/sensing/native_estimate.py.

Calibration channels: 2 to 6 paths, the first at delay zero and the others with excess delays up
to 50, 100, 200, 400 and 800 ns, at unit power, without noise and at 30, 20 and 10 dB, a number
of seeds each. One receive port and one DM-RS symbol: the steps act on each alone. The matched
estimator reads every unfiltered pilot. Beside it: the same without a fused multiply-add, and the
in-place filter in ascending order, in descending order and in four random orders of the blocks.

    python scripts/estimate_study.py --blocks 273 --seeds 12
"""

import argparse
import cmath
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.sensing import native_estimate as reference  # noqa: E402

SCHEMA = "estimate-study/v1"
UNITY = 1.001186490058899  # a unity channel as the stage O2 reads it
PATHS = (2, 3, 4, 5, 6)
SPREADS_NS = (50, 100, 200, 400, 800)
NOISE_DB = (None, 30, 20, 10)
RANDOM_ORDERS = 4
SUBCARRIER_HZ = 30e3


def channel(blocks, paths, spread_ns, snr_db, seed):
    """The FP16 pilots of one calibration channel: six per block, on every second subcarrier."""
    generator = random.Random(f"{blocks}:{paths}:{spread_ns}:{snr_db}:{seed}")
    taps = [(1.0, 0.0)] + [(generator.uniform(0.1, 0.7), generator.uniform(0, spread_ns) * 1e-9)
                           for _ in range(paths - 1)]
    phases = [generator.uniform(0, 2 * math.pi) for _ in taps]
    norm = math.sqrt(sum(amplitude * amplitude for amplitude, _ in taps))
    sigma = 0.0 if snr_db is None else UNITY * 10 ** (-snr_db / 20) / math.sqrt(2)
    row = []
    for pilot in range(reference.PILOTS_PER_PRB * blocks):
        frequency = (2 * pilot - reference.PILOTS_PER_PRB * blocks) * SUBCARRIER_HZ
        value = sum(amplitude / norm * cmath.exp(1j * (phase - 2 * math.pi * frequency * delay))
                    for (amplitude, delay), phase in zip(taps, phases))
        row.append(reference.chalf(UNITY * value + complex(generator.gauss(0, sigma), generator.gauss(0, sigma))))
    return row, generator


def study(blocks, seeds, tolerance_nmse=1e-6, smoothing_fraction=0.25, paths=PATHS, spreads_ns=SPREADS_NS,
          noise_db=NOISE_DB):
    """Run the model on every calibration channel. Returns the largest deviations, as the tolerances name them."""
    pilots = reference.PILOTS_PER_PRB * blocks
    shape = [1, 1, pilots]
    found = {"max_fraction_of_smoothing_effect": 0.0, "max_nmse_noiseless": 0.0, "max_nmse_at_30_db": 0.0,
             "min_unsmoothed_nmse_at_30_db": math.inf, "max_nmse_over_declared_bound": 0.0,
             "max_nmse_where_the_floor_decides": 0.0, "no_fused_multiply_add_max_fp16_ulps": 0.0}
    cases, began = 0, time.monotonic()
    for count in paths:
        for spread in spreads_ns:
            for snr in noise_db:
                for seed in range(seeds):
                    row, generator = channel(blocks, count, spread, snr, seed)
                    matched, out = reference.matched(row, shape)
                    raw = reference.matched(row, shape, smoothing=False)[0]
                    effect = reference.parity(raw, matched, out)["nmse"]
                    plain = reference.parity(reference.matched(row, shape, fused=False)[0], matched, out)
                    found["no_fused_multiply_add_max_fp16_ulps"] = max(found["no_fused_multiply_add_max_fp16_ulps"],
                                                                       plain["max_fp16_ulps"])
                    orders = [reference.matched(row, shape, order=order)[0] for order in ("ascending", "descending")]
                    for _ in range(RANDOM_ORDERS):
                        order = list(range(blocks))
                        generator.shuffle(order)
                        orders.append([value for block in reference.smooth(row, waves=[[block] for block in order])
                                       for value in block])
                    bound = max(tolerance_nmse, smoothing_fraction * effect)
                    for other in orders:
                        nmse = reference.parity(other, matched, out)["nmse"]
                        found["max_nmse_over_declared_bound"] = max(found["max_nmse_over_declared_bound"], nmse / bound)
                        if smoothing_fraction * effect > tolerance_nmse:
                            found["max_fraction_of_smoothing_effect"] = max(found["max_fraction_of_smoothing_effect"],
                                                                            nmse / effect)
                        else:
                            found["max_nmse_where_the_floor_decides"] = max(found["max_nmse_where_the_floor_decides"],
                                                                            nmse)
                        if snr is None:
                            found["max_nmse_noiseless"] = max(found["max_nmse_noiseless"], nmse)
                        if snr == 30:
                            found["max_nmse_at_30_db"] = max(found["max_nmse_at_30_db"], nmse)
                    if snr == 30:
                        found["min_unsmoothed_nmse_at_30_db"] = min(found["min_unsmoothed_nmse_at_30_db"], effect)
                    cases += 1
    flat = [reference.chalf(complex(UNITY, 0.0))] * pilots
    matched, out = reference.matched(flat, shape)
    found["flat_max_fp16_ulps"] = max(reference.parity(reference.matched(flat, shape, order=order)[0], matched,
                                                       out)["max_fp16_ulps"] for order in ("ascending", "descending"))
    found["flat_value"] = matched[0].real
    return {"schema": SCHEMA, "blocks": blocks, "seeds": seeds, "cases": cases, "orders_per_case": 2 + RANDOM_ORDERS,
            "declared": {"nmse": tolerance_nmse, "smoothing_fraction": smoothing_fraction}, "found": found,
            "seconds": round(time.monotonic() - began, 1)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blocks", type=int, required=True, help="resource blocks of the allocation, from 2")
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args(argv)
    if args.blocks < 2 or args.seeds < 1:
        parser.error("the study needs at least two blocks and one seed")
    print(json.dumps(study(args.blocks, args.seeds), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
