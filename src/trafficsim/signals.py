"""Single-intersection experiment: fixed-time versus sensor-actuated (adaptive) traffic lights.

Two conflicting streams (north-south and east-west) arrive as Poisson processes whose rates change
over a 3-hour morning period (north-south dominates the peak, as in a commuter corridor). Each
second, the green stream discharges at the saturation flow. Loop detectors upstream give the
controller the current queue lengths.
"""
from __future__ import annotations

import numpy as np

SAT_FLOW = 0.5        # vehicles per second of green per stream (1 800 veh/h, ~1 lane)
YELLOW = 4            # s of lost time when switching


def arrival_rates(t_s: np.ndarray) -> np.ndarray:
    """Arrival rate (veh/s) of the two streams over 3 hours, peak around 1h15."""
    h = t_s / 3600
    peak = np.exp(-0.5 * ((h - 1.25) / 0.45) ** 2)
    ns = 0.12 + 0.20 * peak
    ew = 0.10 + 0.05 * peak
    return np.stack([ns, ew], axis=1)


def run(controller: str, seed: int = 0, duration_s: int = 3 * 3600, cycle: int = 90, split: float = 0.5,
        min_green: int = 10, max_green: int = 60):
    rng = np.random.default_rng(seed)
    rates = arrival_rates(np.arange(duration_s))
    arrivals = rng.poisson(rates)
    queue = np.zeros(2)
    queue_hist = np.zeros((duration_s, 2))
    green, since_switch, yellow_left = 0, 0, 0
    served_total = 0
    for t in range(duration_s):
        queue += arrivals[t]
        if controller == "fixed":
            pos = t % cycle
            g_ns = int(split * cycle)
            in_yellow = (g_ns - YELLOW <= pos < g_ns) or (cycle - YELLOW <= pos)
            green = 0 if pos < g_ns else 1
            can_serve = not in_yellow
        else:  # actuated: keep green while it is useful, switch to the longer queue
            if yellow_left > 0:
                yellow_left -= 1
                can_serve = False
                if yellow_left == 0:
                    green, since_switch = 1 - green, 0
            else:
                can_serve = True
                other = 1 - green
                gap_out = queue[green] < 1 and since_switch >= min_green
                pressure = queue[other] > 1.5 * queue[green] + 3 and since_switch >= min_green
                if (gap_out and queue[other] > 0) or pressure or since_switch >= max_green:
                    yellow_left = YELLOW
                    can_serve = False
            since_switch += 1
        if can_serve:
            # one vehicle crosses with probability SAT_FLOW each second of green (stochastic discharge)
            s = min(queue[green], rng.binomial(1, SAT_FLOW))
            queue[green] -= s
            served_total += s
        queue_hist[t] = queue
    # Little's law: average delay = average queue / average arrival rate
    total_queue = queue_hist.sum(axis=1)
    avg_delay = total_queue.mean() / arrivals.sum(axis=1).mean()
    return {"controller": controller, "avg_delay_s": float(avg_delay),
            "max_queue_ns": float(queue_hist[:, 0].max()), "max_queue_ew": float(queue_hist[:, 1].max()),
            "served": float(served_total), "arrived": float(arrivals.sum()),
            "queue_series": queue_hist}
