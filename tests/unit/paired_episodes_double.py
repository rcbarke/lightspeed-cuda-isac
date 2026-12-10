"""A tracer double for the unit gate of implementation index I-03 (selector paired_episodes).

It stands where rt_channel.Tracer stands in research_set.trace_set and answers every question that
the trace asks of the simulation environment: pair, description and close. The channel is a known
one, so that a unit case can state what a stored coefficient must be:

    H_a[rx, t, k] = A[state] * exp(-j 2 pi f_k TAU_DIRECT)                    the static scene
    H_b = H_a + ECHO * exp(-j 2 pi f_k TAU_ECHO + j 2 pi DOPPLER t)           the scene with the target

with t the time of the symbol from the start of the schedule. The static amplitude depends on the
clutter state, so that the target-absent member of a pair changes with the state as the
target-present member does. No simulator, no device and no file of the host is read.
"""

import math

import numpy as np

from ocudu_cuda_isac.episodes import episode as episodes
from ocudu_cuda_isac.episodes.episode import TC_PER_SECOND

TAU_DIRECT, TAU_ECHO, DOPPLER, ECHO = 40e-9, 1e-6, 50.0, 1e-3


class DoubleTracer:
    """One static scene of one clutter state. stop_after, a count, makes the next pair fail: a trace cut short."""

    built = []

    def __init__(self, research_set, state, variant, stop_after=None):
        self.research_set, self.state, self.variant = research_set, state, variant
        self.amplitude = 1e-3 * (1 + list(research_set.common["clutter"]).index(state))
        self.stop_after, self.pairs, self.closed = stop_after, 0, False
        DoubleTracer.built.append(self)

    def pair(self, schedule, motion, noise):
        if self.stop_after is not None and self.pairs >= self.stop_after:
            raise KeyboardInterrupt("the double stops the trace here")
        self.pairs += 1
        base = schedule.base
        h_shape, w_shape = episodes.shapes(schedule)
        offsets = np.array([base.subcarrier_offset_hz(k) for k in range(base.grid_subcarriers)], dtype=np.float64)
        static = self.amplitude * np.exp(-2j * np.pi * offsets * TAU_DIRECT)
        a = np.broadcast_to(static, h_shape).astype("<c8")
        b = np.empty(h_shape, dtype="<c8")
        truth = []
        for opportunity in schedule.opportunities:
            times = np.array([opportunity.symbol_time_tc(symbol) / TC_PER_SECOND for symbol in range(h_shape[3])])
            echo = ECHO * np.exp(-2j * np.pi * offsets[None, :] * TAU_ECHO + 2j * np.pi * DOPPLER * times[:, None])
            b[opportunity.index, :, 0] = static[None, None, :] + echo[None, :, :]
            position, velocity = episodes.target_state(motion, opportunity.slot_start_tc / TC_PER_SECOND)
            truth.append({"opportunity": opportunity.index, "time_s": opportunity.slot_start_tc / TC_PER_SECOND,
                          "position_m": [float(v) for v in position], "velocity_m_s": [float(v) for v in velocity]})
        power = float(np.mean(np.abs(a[0]) ** 2))
        sigma = math.sqrt(power * 10 ** (-noise["snr_db"] / 10))
        generator = np.random.Generator(np.random.PCG64(noise["seed"]))
        w = generator.standard_normal(w_shape) + 1j * generator.standard_normal(w_shape)
        w = (w * (sigma / math.sqrt(2.0))).astype("<c8")
        measured = {"a": {"paths": 1}, "b": {"scattered_to_direct_db": {"median": 20 * math.log10(ECHO / self.amplitude)}}}
        parts = {"noise": {"snr_db": float(noise["snr_db"]), "sigma": sigma, "seed": noise["seed"],
                           "definition": "the noise of the double"},
                 "calibration": {"reference_power": power, "grid_gain": 1.0 / math.sqrt(power),
                                 "grid_gain_rule": "the rule of the double"},
                 "time_evolution": {"method": "double"}}
        return {"a": a.tobytes(), "b": b.tobytes(), "w": w.tobytes()}, truth, measured, parts

    def description(self, config_sha256, parts, labels=None, motion=None):
        common = self.research_set.common
        ports = len(self.research_set.base.rx_ports)
        return {"geometry": {"frame": "the frame of the double", "ue_tx_m": common["endpoints"]["ue_tx_m"], "gnb_rx_m": common["endpoints"]["gnb_rx_m"],
                             "rx_element_offsets_m": [[0.0, 0.04 * port, 0.0] for port in range(ports)]},
                "array": dict(common["array"]), "scene": dict(self.research_set.tracer_config(self.state)["scene"],
                                                              sha256="double-" + self.state),
                "target": dict(common["target"], motion=motion), "solver": {"double": True},
                "software": {"tracer": "double"}, "provenance": {"config_sha256": config_sha256, "modules": {}},
                "labels": labels, **parts}

    def close(self):
        self.closed = True


def factory(stop_after=None):
    """A tracer factory for research_set.trace_set. stop_after counts pairs over the whole trace."""
    budget = {"left": stop_after}

    def make(research_set, state, variant):
        tracer = DoubleTracer(research_set, state, variant, budget["left"])
        if budget["left"] is not None:
            original = tracer.pair

            def counted(*args):
                result = original(*args)
                budget["left"] -= 1
                tracer.stop_after = tracer.pairs + budget["left"]
                return result

            tracer.pair = counted
        return tracer

    return make
