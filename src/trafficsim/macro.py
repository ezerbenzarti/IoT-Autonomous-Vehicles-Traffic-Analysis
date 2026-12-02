"""City-scale (macroscopic) traffic simulation at 1-minute resolution, and the loop-detector model.

Each segment is a queue: vehicles arrive according to a time-varying demand and leave at most at
the segment's capacity (reduced by traffic lights, rain, incidents and downstream spillback).
Speeds follow the Greenshields fundamental diagram plus signal delay (Webster) and queueing delay.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .network import CYCLE_S, JAM_DENSITY, upstream_index


@dataclass
class SimConfig:
    days: int = 28
    start: str = "2026-03-02"          # a Monday
    seed: int = 42
    rain_prob: float = 0.25
    incidents_per_day: float = 4.0
    missing_rate: float = 0.005        # random missing sensor readings
    stuck_per_day: float = 1.5         # sensors that freeze for a few hours each day


def _gauss(h, mu, sigma):
    return np.exp(-0.5 * ((h - mu) / sigma) ** 2)


def demand_profile(minute_of_day: np.ndarray, weekend: bool) -> np.ndarray:
    """Share of the segment's design demand, as a function of the time of day."""
    h = minute_of_day / 60
    if weekend:
        return 0.12 + 0.62 * _gauss(h, 13.5, 3.2) + 0.15 * _gauss(h, 19, 2)
    return (0.10 + 1.02 * _gauss(h, 8.0, 0.9) + 0.50 * _gauss(h, 12.8, 1.6)
            + 1.10 * _gauss(h, 17.6, 1.1) + 0.22 * _gauss(h, 20.5, 1.5))


def simulate(net: pd.DataFrame, cfg: SimConfig = SimConfig()):
    rng = np.random.default_rng(cfg.seed)
    S = len(net)
    T = cfg.days * 1440
    ts = pd.date_range(cfg.start, periods=T, freq="min")
    feeders = upstream_index(net)

    lanes = net.lanes.to_numpy(float)
    L = net.length_m.to_numpy()
    vf = net.vfree_kmh.to_numpy()
    g = net.green_ratio.to_numpy()
    cap0 = net.capacity_vph.to_numpy()
    lane_q = net.lane_capacity_vph.to_numpy()
    storage = net.storage_veh.to_numpy()
    base = net.demand_ratio.to_numpy() * cap0

    # --- exogenous scenario: weather and incidents ---------------------------------------
    rain_day = rng.random(cfg.days) < cfg.rain_prob
    weather = pd.DataFrame({"date": pd.date_range(cfg.start, periods=cfg.days, freq="D").date, "rain": rain_day})
    n_inc = rng.poisson(cfg.incidents_per_day * cfg.days)
    # incidents are more likely when traffic is heavy: sample start minutes from the weekday profile
    mod = np.arange(1440)
    w = demand_profile(mod, False) + 0.2
    inc_start = rng.integers(0, cfg.days, n_inc) * 1440 + rng.choice(1440, n_inc, p=w / w.sum())
    inc = pd.DataFrame({
        "incident_id": [f"I{k:03d}" for k in range(n_inc)],
        "segment_idx": rng.integers(0, S, n_inc),
        "start_min": inc_start,
        "duration_min": np.clip(rng.lognormal(np.log(40), 0.5, n_inc), 10, 150).round().astype(int),
        "capacity_factor": rng.uniform(0.25, 0.6, n_inc).round(2),   # share of capacity left
    }).sort_values("start_min").reset_index(drop=True)
    inc["segment_id"] = net.segment_id.to_numpy()[inc.segment_idx]
    inc["start"] = ts[inc.start_min.clip(0, T - 1)]
    inc["end"] = inc.start + pd.to_timedelta(inc.duration_min, unit="min")
    inc_factor = np.ones((T, S))
    for r in inc.itertuples():
        inc_factor[r.start_min:r.start_min + r.duration_min, r.segment_idx] = np.minimum(
            inc_factor[r.start_min:r.start_min + r.duration_min, r.segment_idx], r.capacity_factor)

    # --- state and outputs ----------------------------------------------------------------
    Q = np.zeros(S)                          # queued vehicles
    out_count = np.zeros((T, S), np.float32)
    out_occ = np.zeros((T, S), np.float32)
    out_speed = np.zeros((T, S), np.float32)
    out_queue = np.zeros((T, S), np.float32)
    day_factor = 1.0
    seg_noise = np.zeros(S)

    for t in range(T):
        d, m = divmod(t, 1440)
        if m == 0:
            day_factor = rng.lognormal(0, 0.06)                     # some days are busier
            weekend = pd.Timestamp(ts[t]).dayofweek >= 5
            prof = demand_profile(mod, weekend)
            rain = rain_day[d]
        seg_noise = 0.85 * seg_noise + rng.normal(0, 0.05, S)        # AR(1) local fluctuations
        demand = base * prof[m] * day_factor * (1.04 if rain else 1.0) * np.exp(seg_noise)  # veh/h

        cap = cap0 * inc_factor[t] * (0.85 if rain else 1.0)
        spill = np.clip((Q - storage) / storage, 0, 1)               # downstream queue overflow
        for s in np.nonzero(spill > 0)[0]:
            cap[feeders[s]] *= 1 - 0.4 * spill[s]
        v_free = vf * (0.88 if rain else 1.0)

        # route diversion: drivers avoid a segment whose queue is long (navigation apps, V2X)
        arrivals = demand / 60 / (1 + 0.6 * Q / storage)
        served = np.minimum(arrivals + Q, cap / 60)
        Q = Q + arrivals - served

        # moving traffic: Greenshields uncongested branch for the served flow (per lane)
        q_lane = np.minimum(served * 60 / lanes, lane_q * 0.999)
        k = JAM_DENSITY / 2 * (1 - np.sqrt(1 - q_lane / lane_q))
        v_run = np.maximum(v_free * (1 - k / JAM_DENSITY), 5)
        x = np.minimum(served * 60 / np.maximum(cap, 1), 0.95)
        d_signal = 0.5 * CYCLE_S * (1 - g) ** 2 / (1 - x * g)          # Webster uniform delay (s)
        d_queue = Q / np.maximum(cap / 3600, 1e-3)                     # s to clear the queue ahead
        travel_s = L / 1000 / v_run * 3600 + d_signal + d_queue
        speed = L / 1000 / (travel_s / 3600)

        k_total = np.minimum(k + Q / (L / 1000 * lanes), JAM_DENSITY)
        out_count[t] = rng.poisson(served)
        out_occ[t] = np.clip(k_total * 7.5 / 1000 * 100, 0, 100)    # % time a detector is occupied
        out_speed[t] = np.maximum(speed + rng.normal(0, 1.5, S), 2)
        out_queue[t] = Q

    loops = pd.DataFrame({
        "ts": np.repeat(ts.values, S),
        "segment_id": np.tile(net.segment_id.to_numpy(), T),
        "count": out_count.ravel(), "occupancy": out_occ.ravel(), "speed_kmh": out_speed.ravel(),
        "queue_veh": out_queue.ravel(),
    })
    loops = _inject_sensor_faults(loops, net, cfg, rng)
    inc = inc.drop(columns=["segment_idx"])
    return loops, inc, weather


def _inject_sensor_faults(loops: pd.DataFrame, net: pd.DataFrame, cfg: SimConfig, rng) -> pd.DataFrame:
    """Real detectors fail: random gaps, and 'stuck' sensors that repeat their last value."""
    loops["fault"] = "ok"
    miss = rng.random(len(loops)) < cfg.missing_rate
    loops.loc[miss, ["count", "occupancy", "speed_kmh"]] = np.nan
    loops.loc[miss, "fault"] = "missing"
    S = len(net)
    n_stuck = rng.poisson(cfg.stuck_per_day * cfg.days)
    for _ in range(n_stuck):
        s = rng.integers(0, S)
        start = rng.integers(0, cfg.days * 1440 - 400)
        dur = rng.integers(120, 360)
        idx = np.arange(start, start + dur) * S + s
        first = idx[0]
        for col in ["count", "occupancy", "speed_kmh"]:
            loops.loc[idx, col] = loops.at[first, col]
        loops.loc[idx, "fault"] = "stuck"
    return loops
