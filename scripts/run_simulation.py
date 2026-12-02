"""Generate all simulated IoT data, passing it through the MQTT-style pipeline.

    python scripts/run_simulation.py            # 28 days of city traffic + vehicle scenarios
Outputs go to data/ (Parquet/CSV) and results/simulation.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trafficsim.broker import Broker, EdgeGateway  # noqa: E402
from trafficsim.macro import SimConfig, simulate  # noqa: E402
from trafficsim.micro import RingConfig, driver_features, ring_kpis, simulate_ring  # noqa: E402
from trafficsim.network import build_grid  # noqa: E402
from trafficsim.signals import arrival_rates, run  # noqa: E402

DATA, RES = ROOT / "data", ROOT / "results"
DATA.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
summary = {}

# 1. City traffic: loop detectors -> broker -> ingestion service ----------------------------------
t0 = time.perf_counter()
net = build_grid()
loops, incidents, weather = simulate(net, SimConfig(days=28))
summary["macro_sim_seconds"] = round(time.perf_counter() - t0, 1)

broker = Broker()
ingested = []
broker.subscribe("city/loop/+/measure", lambda topic, m: ingested.append(m))
t0 = time.perf_counter()
for row in loops.itertuples(index=False):
    broker.publish(f"city/loop/{row.segment_id}/measure", {
        "ts": str(row.ts), "segment_id": row.segment_id,
        "count": None if np.isnan(row.count) else int(row.count),
        "occupancy": None if np.isnan(row.occupancy) else round(float(row.occupancy), 2),
        "speed_kmh": None if np.isnan(row.speed_kmh) else round(float(row.speed_kmh), 1)})
summary["loop_messages"] = len(ingested)
summary["loop_ingest_seconds"] = round(time.perf_counter() - t0, 1)
loops_in = pd.DataFrame(ingested)
loops_in["ts"] = pd.to_datetime(loops_in.ts)
# ground truth kept separately (not sent by the sensors): true queue and injected sensor faults
loops_in = loops_in.merge(loops[["ts", "segment_id", "queue_veh", "fault"]], on=["ts", "segment_id"], how="left")
loops_in.to_parquet(DATA / "loops.parquet", index=False)
net.to_csv(DATA / "network.csv", index=False)
incidents.to_csv(DATA / "incidents.csv", index=False)
weather.to_csv(DATA / "weather.csv", index=False)
summary["n_segments"] = len(net)
summary["n_incidents"] = len(incidents)
summary["rain_days"] = int(weather.rain.sum())
summary["fault_counts"] = loops.fault.value_counts().to_dict()

# 2. Connected / autonomous vehicles on a ring road at several AV penetration rates ---------------
kpis = []
for share in [0, 0.1, 0.25, 0.5, 0.75, 1.0]:
    for seed in range(3):
        tel = simulate_ring(RingConfig(n_vehicles=80, av_share=share, seed=seed))
        k = ring_kpis(tel)
        kpis.append({"av_share": share, "seed": seed, **k})
        if seed == 0 and share in (0, 0.25, 1.0):
            tel.to_parquet(DATA / f"ring_av{int(share * 100):03d}.parquet", index=False)
pd.DataFrame(kpis).to_csv(RES / "ring_kpis.csv", index=False)

# driver-style dataset: several human-only runs for clustering
feats = pd.concat([driver_features(simulate_ring(RingConfig(n_vehicles=80, av_share=0, seed=100 + s)))
                   .assign(run=s) for s in range(6)], ignore_index=True)
feats.to_csv(DATA / "driver_features.csv", index=False)

# Telemetry of the 25 % AV scenario through the broker and the edge gateway
broker_v = Broker()
gw = EdgeGateway(broker_v)
alert_bytes = []   # alerts are forwarded upstream too, so they count in the edge traffic
broker_v.subscribe("city/av/+/alert", lambda t, m: alert_bytes.append(len(json.dumps(m, separators=(",", ":")).encode()) + len(t)))
tel = pd.read_parquet(DATA / "ring_av025.parquet")
for r in tel.itertuples(index=False):
    broker_v.publish(f"city/av/V{r.vehicle:03d}/telemetry", {
        "t_s": r.t_s, "speed_ms": round(r.speed_ms, 2), "acc_ms2": round(r.acc_ms2, 2),
        "gap_m": round(r.gap_m, 1), "ttc_s": None if not np.isfinite(r.ttc_s) else round(r.ttc_s, 2)})
edge = gw.flush()
raw_b = broker_v.stats["city/av"]["bytes"] - sum(alert_bytes)
up_b = broker_v.stats["city/edge"]["bytes"] + sum(alert_bytes)
summary["edge"] = {
    "telemetry_messages": int(len(tel)), "alerts": gw.alerts, "summaries": len(edge),
    "raw_bytes": raw_b, "edge_summary_bytes": broker_v.stats["city/edge"]["bytes"],
    "alert_bytes": sum(alert_bytes), "upstream_bytes": up_b,
    "bandwidth_reduction": round(raw_b / max(1, up_b), 1),
}

# 3. Traffic lights: fixed-time vs actuated ---------------------------------------------------------
rates = arrival_rates(np.arange(3 * 3600)).mean(0)
webster = round(float(rates[0] / rates.sum()), 2)
sig = []
for name, kw in [("Fixe 50/50", dict(controller="fixed", split=0.5)),
                 ("Fixe optimisé (Webster)", dict(controller="fixed", split=webster)),
                 ("Adaptatif (capteurs)", dict(controller="actuated"))]:
    for s in range(10):
        r = run(seed=s, **kw)
        if s == 0:
            np.save(DATA / f"signal_queue_{kw['controller']}_{kw.get('split', 'a')}.npy", r["queue_series"])
        sig.append({"controller": name, "seed": s, "avg_delay_s": r["avg_delay_s"],
                    "max_queue_ns": r["max_queue_ns"], "max_queue_ew": r["max_queue_ew"]})
pd.DataFrame(sig).to_csv(RES / "signals.csv", index=False)
summary["webster_split_ns"] = webster

(RES / "simulation.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
