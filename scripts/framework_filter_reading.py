#!/usr/bin/env python3
"""A reading of two channel filters of the pinned Aerial Framework on a synthetic channel (workshop step I-10).

The run of step I-10 recorded, and did not explain, that at 30 dB the filtered estimate of the
Framework does not lie under its own least squares against the stored channel: 1.5 dB above with
free_energy_filter and 3.8 dB above with weighted_threshold_filter, one pair and sixty grids at
one noise level. This tool is the arithmetic of those two filters, written again in NumPy from
their source at the pin, ran/py/src/ran/phy/jax/pusch/free_energy_filter.py,
weighted_threshold_filter.py and delay_compensation.py, with the configurations of the fixtures
of the pin that the study uses (adapters/aerial_framework/tap.py). It applies them to the least
squares of a synthetic channel on the comb of the cell ota_100mhz, 1,638 pilots at 60 kHz, and
prints the error of each estimate against that channel by noise level.

    python scripts/framework_filter_reading.py
    python scripts/framework_filter_reading.py --snr-db 0 5 10 15 20 25 30 35 40

What it says is a reading and no measurement. It runs no line of the Framework, no engine and no
stored channel of the study, and it is in no record of a run. It predicts what the run of the
frozen chain on the research set should show by noise level, which is the run that measures it:

    python scripts/framework_replay.py research --capture <a kept validation capture of I-06> --output <new directory>

Both filters transform the padded comb to the delay domain and keep what they take for the
channel: free_energy_filter keeps the delays below a cutoff that it chooses from the cumulative
energy against a noise level read in the last third of the transform, and
weighted_threshold_filter keeps the delays whose power lies above a threshold that rises with
the delay. A comb of 1,638 pilots padded to 2,048 is a truncated spectrum, so a path is no single
delay there: its leakage lies along every delay, and what a filter removes of it is an error that
does not fall with the noise. Under that floor the least squares is the better estimate, and
above it the filter is. NumPy, and no other dependency. ASCII only.
"""

import argparse
import sys

import numpy as np

# The configurations of the fixtures of the pin, as adapters/aerial_framework/tap.py hands them to the receiver.
FILTER_CONFIGS = {
    "free_energy_filter": {"fft_size": 2048, "alpha": 2.0, "tau_min": 0, "tau_max_absolute": 1024,
                           "delay_compensation_samples": 50.0},
    "weighted_threshold_filter": {"fft_size": 2048, "delay_compensation_samples": 50.0, "decay_rate": 0.01,
                                  "k_sigma": 3.0},
}
PILOTS, SPACING_HZ = 1638, 60e3   # the DM-RS comb of 273 blocks at 30 kHz: every second subcarrier
# A direct path and six scatterers within 60 ns, 15 to 30 dB under it: (amplitude, delay in seconds).
PATHS = ((1.0, 5e-9),) + tuple((10 ** (-loss_db / 20), delay_ns * 1e-9) for loss_db, delay_ns in
                               ((15, 12), (18, 21), (20, 27), (24, 35), (27, 48), (30, 60)))


def delay_compensate(estimate, samples, forward=True):
    """delay_compensation.py: a phase ramp along the comb, by a delay in samples of the transform of its own length."""
    count = estimate.shape[-1]
    ramp = np.exp((-2j if forward else 2j) * np.pi * np.arange(count) * samples / count)
    return estimate * ramp


def free_energy_filter(estimate, fft_size, alpha, tau_min, tau_max_absolute, delay_compensation_samples):
    """free_energy_filter.py: a hard cutoff in the delay domain, at the delay that minimizes the free energy.

    Returns the filtered estimate and the cutoff of every row.
    """
    count = estimate.shape[-1]
    padded = np.pad(delay_compensate(estimate, delay_compensation_samples), ((0, 0), (0, fft_size - count)))
    delays = np.fft.ifft(padded, axis=-1)
    power = np.abs(delays) ** 2
    noise = power[:, int(2 * fft_size / 3):].mean(axis=1, keepdims=True)
    tau = np.arange(1, tau_max_absolute + 1)
    energy = -np.cumsum(power[:, :tau_max_absolute], axis=1) + alpha * noise * tau
    cutoff = np.argmin(np.where(tau >= tau_min, energy, np.inf), axis=1) + 1
    kept = np.arange(fft_size)[None, :] < cutoff[:, None]
    filtered = np.fft.fft(delays * kept, axis=-1)[:, :count]
    return delay_compensate(filtered, delay_compensation_samples, forward=False), cutoff


def weighted_threshold_filter(estimate, fft_size, delay_compensation_samples, decay_rate, k_sigma):
    """weighted_threshold_filter.py: every delay under a threshold that rises with the delay is set to zero."""
    count = estimate.shape[-1]
    padded = np.pad(delay_compensate(estimate, delay_compensation_samples), ((0, 0), (0, fft_size - count)))
    delays = np.fft.ifft(padded, axis=-1)
    power = np.abs(delays) ** 2
    tail = power[:, int(2 * fft_size / 3):]
    threshold = (tail.mean(axis=1, keepdims=True) + k_sigma * tail.std(axis=1, keepdims=True)) \
        * np.exp(decay_rate * np.arange(fft_size))[None, :]
    filtered = np.fft.fft(np.where(power < threshold, 0.0, delays), axis=-1)[:, :count]
    return delay_compensate(filtered, delay_compensation_samples, forward=False)


def channel(realizations, generator, pilots=PILOTS, spacing_hz=SPACING_HZ, paths=PATHS):
    """The synthetic channel on the comb: the paths, each with a phase of its own in every realization."""
    index = np.arange(pilots)
    made = np.zeros((realizations, pilots), complex)
    for amplitude, delay in paths:
        phase = np.exp(1j * generator.uniform(0, 2 * np.pi, (realizations, 1)))
        made += amplitude * phase * np.exp(-2j * np.pi * index * spacing_hz * delay)
    return made


def error_db(estimate, truth):
    """The error of an estimate against the channel, in dB under the power of the channel (negative: under it)."""
    return float(10 * np.log10(np.mean(np.abs(estimate - truth) ** 2) / np.mean(np.abs(truth) ** 2)))


def reading(snr_db, realizations=64, seed=7):
    """One row per noise level: the error of the least squares and of each filtered estimate against the channel.

    The least squares of a pilot is the channel with the noise of its element, 3 dB under the
    noise of a data element: the DM-RS of the grant is sent with two CDM groups without data.
    """
    generator = np.random.default_rng(seed)
    truth = channel(realizations, generator)
    rows = []
    for level in snr_db:
        # Half the noise power of a data element on a pilot, and half of that in each of its two components.
        sigma = np.sqrt(np.mean(np.abs(truth) ** 2) / 10 ** (level / 10) / 4)
        noise = generator.standard_normal(truth.shape) + 1j * generator.standard_normal(truth.shape)
        least_squares = truth + sigma * noise
        free, cutoff = free_energy_filter(least_squares, **FILTER_CONFIGS["free_energy_filter"])
        weighted = weighted_threshold_filter(least_squares, **FILTER_CONFIGS["weighted_threshold_filter"])
        rows.append({"snr_db": float(level), "least_squares_db": error_db(least_squares, truth),
                     "free_energy_filter_db": error_db(free, truth), "free_energy_cutoff_median": int(np.median(cutoff)),
                     "weighted_threshold_filter_db": error_db(weighted, truth)})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snr-db", type=float, nargs="+", default=[10.0, 20.0, 30.0, 40.0])
    parser.add_argument("--realizations", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    print("A reading on a synthetic channel, and no measurement: the error against the channel in dB, by noise level, "
          "and in parentheses against the least squares of the same row.")
    print(f"{PILOTS} pilots at {SPACING_HZ / 1e3:g} kHz, {len(PATHS)} paths within 60 ns, {args.realizations} "
          "realizations, the filter configurations of the fixtures of the pin.")
    print(f"{'SNR dB':>7}  {'least squares':>13}  {'free_energy_filter':>24}  {'weighted_threshold_filter':>26}  cutoff")
    for row in reading(args.snr_db, args.realizations, args.seed):
        base = row["least_squares_db"]
        free, weighted = row["free_energy_filter_db"], row["weighted_threshold_filter_db"]
        print(f"{row['snr_db']:7.1f}  {base:13.1f}  {free:15.1f} ({free - base:+5.1f})  {weighted:17.1f} "
              f"({weighted - base:+5.1f})  {row['free_energy_cutoff_median']:6d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
