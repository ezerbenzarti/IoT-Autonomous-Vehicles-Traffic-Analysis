"""Road network: a grid of signalised intersections linked by directed road segments."""
from __future__ import annotations

import numpy as np
import pandas as pd

JAM_DENSITY = 140.0   # veh/km/lane at standstill
CYCLE_S = 90.0        # traffic-light cycle length (s)


def build_grid(n: int = 5, seed: int = 42) -> pd.DataFrame:
    """n x n intersections; every pair of neighbours is linked in both directions.
    The middle row and column are arterials (more lanes, higher speed, longer green)."""
    rng = np.random.default_rng(seed)
    mid = n // 2
    rows = []
    for i in range(n):
        for j in range(n):
            for di, dj in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                ni, nj = i + di, j + dj
                if not (0 <= ni < n and 0 <= nj < n):
                    continue
                arterial = (di == 0 and i == mid) or (dj == 0 and j == mid)
                rows.append({
                    "segment_id": f"S{i}{j}-{ni}{nj}",
                    "from_node": f"N{i}{j}", "to_node": f"N{ni}{nj}",
                    "x0": j, "y0": i, "x1": nj, "y1": ni,
                    "arterial": arterial,
                    "length_m": float(rng.uniform(450, 750) if arterial else rng.uniform(300, 600)),
                    "lanes": 3 if arterial else int(rng.choice([1, 2], p=[0.4, 0.6])),
                    "vfree_kmh": 60.0 if arterial else float(rng.choice([40.0, 50.0])),
                    "green_ratio": 0.55 if arterial else 0.45,
                })
    net = pd.DataFrame(rows)
    # Greenshields: lane capacity = vfree * kj / 4 (veh/h/lane); signal limits it to the green share
    net["lane_capacity_vph"] = net.vfree_kmh * JAM_DENSITY / 4
    net["capacity_vph"] = net.lane_capacity_vph * net.lanes * net.green_ratio
    net["storage_veh"] = net.length_m / 1000 * net.lanes * JAM_DENSITY
    net["demand_ratio"] = np.where(net.arterial, rng.uniform(0.80, 0.97, len(net)), rng.uniform(0.40, 0.85, len(net)))
    return net


def upstream_index(net: pd.DataFrame) -> list[np.ndarray]:
    """For each segment, the segments that feed into it (excluding the U-turn)."""
    out = []
    for r in net.itertuples():
        feeders = net.index[(net.to_node == r.from_node) & (net.from_node != r.to_node)].to_numpy()
        out.append(feeders)
    return out
