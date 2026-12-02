"""Traffic monitoring dashboard: `streamlit run dashboard.py` (after scripts/run_simulation.py)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

DATA, RES = Path("data"), Path("results")
st.set_page_config(page_title="Centre de supervision du trafic", page_icon=":material/traffic:", layout="wide")


@st.cache_data
def load():
    loops = pd.read_parquet(DATA / "loops.parquet", columns=["ts", "segment_id", "count", "occupancy", "speed_kmh"])
    net = pd.read_csv(DATA / "network.csv")
    inc = pd.read_csv(DATA / "incidents.csv", parse_dates=["start", "end"])
    return loops, net, inc


loops, net, inc = load()
st.title("Centre de supervision du trafic", anchor=False)
st.caption("Données simulées : 80 tronçons équipés de boucles de comptage, une mesure par minute, 28 jours.")

tab_live, tab_seg, tab_av = st.tabs(["Réseau", "Tronçon", "Véhicules autonomes et feux"])

with tab_live:
    days = sorted(loops.ts.dt.date.unique())
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    day = c1.selectbox("Jour", days, index=3, format_func=lambda d: d.strftime("%a %d %b"))
    minute = c2.slider("Heure", 0, 1439, 17 * 60 + 30, step=5, format="%d min")
    t = pd.Timestamp(day) + pd.Timedelta(minutes=minute)
    snap = loops[(loops.ts > t - pd.Timedelta("5min")) & (loops.ts <= t)].groupby("segment_id").mean(numeric_only=True)
    active = inc[(inc.start <= t) & (inc.end >= t)]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Heure", t.strftime("%H:%M"), border=True)
    k2.metric("Vitesse moyenne", f"{snap.speed_kmh.mean():.1f} km/h", border=True)
    k3.metric("Tronçons < 15 km/h", int((snap.speed_kmh < 15).sum()), border=True)
    k4.metric("Incidents en cours", len(active), border=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = plt.get_cmap("RdYlGn")
    for r in net.itertuples():
        off = 0.06 if (r.x1 - r.x0 + r.y1 - r.y0) > 0 else -0.06
        dx, dy = (0, off) if r.y0 == r.y1 else (off, 0)
        v = snap.speed_kmh.get(r.segment_id, np.nan)
        ax.plot([r.x0 + dx, r.x1 + dx], [r.y0 + dy, r.y1 + dy], color=cmap((v - 5) / 40) if v == v else "grey",
                lw=1.5 + r.lanes * 1.3)
    for r in active.merge(net, on="segment_id").itertuples():
        ax.scatter((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, marker="X", s=180, color="black", zorder=4)
    ax.scatter(net.x0, net.y0, color="k", s=20, zorder=3)
    ax.set(xticks=[], yticks=[])
    ax.set_aspect("equal")
    plt.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(5, 45)), ax=ax, fraction=0.046, label="km/h")
    left, right = st.columns([3, 2])
    left.pyplot(fig, alt="Carte du réseau colorée selon la vitesse mesurée", width="stretch")
    with right:
        st.subheader("Incidents en cours", anchor=False)
        if active.empty:
            st.caption("Aucun incident à cet instant.")
        else:
            st.dataframe(active[["segment_id", "start", "duration_min", "capacity_factor"]], hide_index=True,
                         alt="Incidents en cours", column_config={"capacity_factor": st.column_config.ProgressColumn(
                             "Capacité restante", min_value=0, max_value=1)})

with tab_seg:
    seg = st.selectbox("Tronçon", sorted(net.segment_id), index=sorted(net.segment_id).index("S22-32"))
    d0, d1 = st.select_slider("Période", options=days, value=(days[0], days[6]), format_func=lambda d: d.strftime("%d %b"))
    s = loops[(loops.segment_id == seg) & (loops.ts.dt.date >= d0) & (loops.ts.dt.date <= d1)].set_index("ts")
    s = s.resample("5min").mean(numeric_only=True)
    st.line_chart(s[["speed_kmh"]], y_label="Vitesse (km/h)", alt="Vitesse du tronçon sur la période")
    st.line_chart(s[["occupancy"]], y_label="Occupation (%)", color="#e8a33b", alt="Occupation du tronçon")
    seg_inc = inc[(inc.segment_id == seg) & (inc.start.dt.date >= d0) & (inc.start.dt.date <= d1)]
    st.caption(f"{len(seg_inc)} incident(s) sur ce tronçon pendant la période.")
    if len(seg_inc):
        st.dataframe(seg_inc[["start", "end", "capacity_factor"]], hide_index=True, alt="Incidents du tronçon")

with tab_av:
    rk = pd.read_csv(RES / "ring_kpis.csv").groupby("av_share").mean().drop(columns="seed")
    rk.index = (rk.index * 100).astype(int).astype(str) + " %"
    c1, c2 = st.columns(2)
    c1.subheader("Effet des véhicules autonomes (anneau routier)", anchor=False)
    c1.bar_chart(rk[["mean_speed_kmh"]], y_label="Vitesse moyenne (km/h)", x_label="Part de véhicules autonomes",
                 alt="Vitesse moyenne selon la part de véhicules autonomes")
    c1.bar_chart(rk[["stopped_share"]], y_label="Part du temps à l'arrêt", x_label="Part de véhicules autonomes",
                 color="#c0504d", alt="Part du temps à l'arrêt selon la part de véhicules autonomes")
    sg = pd.read_csv(RES / "signals.csv").groupby("controller").avg_delay_s.mean()
    c2.subheader("Feux tricolores : retard moyen par véhicule", anchor=False)
    c2.bar_chart(sg, y_label="secondes", x_label="", alt="Retard moyen selon le contrôleur de feux", sort="-avg_delay_s")
