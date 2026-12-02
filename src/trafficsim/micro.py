"""Vehicle-scale (microscopic) simulation on a single-lane ring road.

Car following uses the Intelligent Driver Model (IDM, Treiber et al. 2000). Human drivers have
reaction noise and one of three styles (aggressive, normal, cautious); autonomous vehicles (AV)
have no noise and use an adaptive cruise control that also looks at the vehicle two ahead
(cooperative ACC via V2V), which damps stop-and-go waves ("phantom jams", Sugiyama et al. 2008).
Every vehicle publishes onboard-sensor telemetry: speed, acceleration, radar gap, time-to-collision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STYLES = {
    #           v0 (m/s)  T (s)  a (m/s2) b (m/s2) s0 (m)  noise
    "aggressive": (17.0, 0.9, 1.4, 2.8, 1.5, 0.80),
    "normal":     (15.0, 1.3, 0.8, 2.0, 2.0, 0.55),
    "cautious":   (13.5, 1.9, 0.6, 1.5, 3.0, 0.40),
    "av":         (15.0, 1.2, 1.2, 1.8, 2.0, 0.00),
}
VEH_LEN = 4.5


@dataclass
class RingConfig:
    length_m: float = 1500.0
    n_vehicles: int = 60
    av_share: float = 0.0
    duration_s: int = 1200
    dt: float = 0.25
    seed: int = 7
    log_every_s: float = 1.0
    style_probs: tuple = (0.25, 0.5, 0.25)    # aggressive, normal, cautious among humans


def _idm_acc(v, dv, gap, p):
    v0, T, a, b, s0 = p
    s_star = s0 + np.maximum(0, v * T + v * dv / (2 * np.sqrt(a * b)))
    return a * (1 - (v / v0) ** 4 - (s_star / np.maximum(gap, 0.1)) ** 2)


def simulate_ring(cfg: RingConfig = RingConfig()):
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_vehicles
    n_av = int(round(cfg.av_share * n))
    styles = np.array(["av"] * n_av + list(rng.choice(["aggressive", "normal", "cautious"], n - n_av,
                                                       p=cfg.style_probs)))
    rng.shuffle(styles)
    P = np.array([STYLES[s] for s in styles])                       # (n, 6)
    x = np.linspace(0, cfg.length_m, n, endpoint=False) + rng.normal(0, 0.5, n)
    v = np.full(n, 8.0)
    noise = np.zeros(n)
    rows = []
    steps = int(cfg.duration_s / cfg.dt)
    log_k = int(cfg.log_every_s / cfg.dt)
    is_av = styles == "av"
    for k in range(steps):
        lead = (np.arange(n) + 1) % n                                 # order is kept on a ring
        lead2 = (np.arange(n) + 2) % n
        gap = (x[lead] - x) % cfg.length_m - VEH_LEN
        dv = v - v[lead]
        acc = _idm_acc(v, dv, gap, P[:, :5].T)
        # cooperative ACC: AVs also anticipate the vehicle two ahead (V2V), smoothing reactions
        gap2 = (x[lead2] - x) % cfg.length_m - 2 * VEH_LEN
        acc2 = _idm_acc(v, v - v[lead2], gap2 / 2, P[:, :5].T)
        acc = np.where(is_av, 0.5 * acc + 0.5 * np.minimum(acc, acc2), acc)
        # human reaction noise (Ornstein-Uhlenbeck), plus one hard-braking perturbation at t = 60 s
        noise = noise + (-noise / 2.0) * cfg.dt + P[:, 5] * np.sqrt(cfg.dt) * rng.normal(size=n)
        acc = acc + np.where(is_av, 0, noise)
        if abs(k * cfg.dt - 60) < cfg.dt / 2:
            acc[0] = -5.0 if not is_av[0] else acc[0]
        acc = np.clip(acc, -8, 3)
        v = np.maximum(v + acc * cfg.dt, 0)
        x = (x + v * cfg.dt) % cfg.length_m
        if k % log_k == 0:
            ttc = np.where(dv > 0.1, gap / np.maximum(dv, 1e-6), np.inf)
            t = k * cfg.dt
            rows.append(np.column_stack([np.full(n, t), np.arange(n), x, v, acc, gap, ttc]))
    tel = pd.DataFrame(np.vstack(rows), columns=["t_s", "vehicle", "pos_m", "speed_ms", "acc_ms2", "gap_m", "ttc_s"])
    tel["vehicle"] = tel.vehicle.astype(int)
    tel["style"] = styles[tel.vehicle]
    return tel


def ring_kpis(tel: pd.DataFrame, warmup_s: float = 120) -> dict:
    """Traffic-flow and safety indicators after a warm-up period."""
    d = tel[tel.t_s >= warmup_s]
    per_t = d.groupby("t_s").speed_ms
    return {
        "mean_speed_kmh": float(d.speed_ms.mean() * 3.6),
        "speed_std_kmh": float(per_t.std().mean() * 3.6),            # spread between vehicles = wave intensity
        "stopped_share": float((d.speed_ms < 1).mean()),
        "harsh_brakes_per_veh_h": float((d.acc_ms2 < -3).sum() / d.vehicle.nunique() / ((d.t_s.max() - warmup_s) / 3600)),
        "ttc_below_2s_share": float((d.ttc_s < 2).mean()),
        "flow_veh_h": float(d.speed_ms.mean() * d.vehicle.nunique() / (d.pos_m.max() + 1) * 3600),
    }


def driver_features(tel: pd.DataFrame, warmup_s: float = 120) -> pd.DataFrame:
    """Per-vehicle behaviour features for clustering (computed from telemetry only)."""
    d = tel[(tel.t_s >= warmup_s) & (tel["style"] != "av")]
    g = d.groupby("vehicle")
    f = pd.DataFrame({
        "mean_speed": g.speed_ms.mean(),
        "speed_p90": g.speed_ms.quantile(0.9),
        "acc_std": g.acc_ms2.std(),
        "max_acc": g.acc_ms2.quantile(0.98),
        "harsh_brake_rate": g.acc_ms2.apply(lambda a: (a < -2.5).mean()),
        "median_headway_s": (d.gap_m / d.speed_ms.clip(lower=0.5)).groupby(d.vehicle).median(),
        "min_ttc": g.ttc_s.min().clip(upper=30),
    })
    f["style"] = g["style"].first()
    return f
