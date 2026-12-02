# %% [markdown]
# # Véhicules autonomes et analyse de trafic : analyse des données IoT
#
# Données produites par `scripts/run_simulation.py` : 28 jours de mesures de boucles de comptage
# (80 tronçons, une mesure par minute), 100 incidents injectés, la télémétrie de véhicules connectés
# et autonomes sur un anneau routier, et une expérience de feux tricolores.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import adjusted_rand_score, mean_absolute_error, silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA, FIG, RES = Path("data"), Path("figures"), Path("results")
FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.95)
out = {}   # résultats exportés pour le rapport

net = pd.read_csv(DATA / "network.csv")
loops = pd.read_parquet(DATA / "loops.parquet")
inc = pd.read_csv(DATA / "incidents.csv", parse_dates=["start", "end"])
weather = pd.read_csv(DATA / "weather.csv", parse_dates=["date"])
sim = json.loads((RES / "simulation.json").read_text())
loops["date"] = loops.ts.dt.normalize()
loops["hour"] = loops.ts.dt.hour
loops["minute_of_day"] = loops.ts.dt.hour * 60 + loops.ts.dt.minute
loops["weekend"] = loops.ts.dt.day_of_week >= 5
loops = loops.merge(weather.rename(columns={"date": "date"}), on="date", how="left")
print(f"{len(loops):,} mesures, {loops.segment_id.nunique()} tronçons, {len(inc)} incidents, "
      f"{weather.rain.sum()} jours de pluie")

# %% [markdown]
# ## 1. Qualité des données capteurs
# Deux défauts sont présents comme sur un vrai réseau : des **valeurs manquantes** (perte de
# paquets) et des **capteurs bloqués** qui répètent la même valeur pendant des heures. Le second est
# plus dangereux car il passe inaperçu. Règle de détection : un capteur est déclaré bloqué si sa
# vitesse et son comptage sont strictement constants sur 15 minutes consécutives.

# %%
loops = loops.sort_values(["segment_id", "ts"]).reset_index(drop=True)
g = loops.groupby("segment_id")
same = (g.speed_kmh.diff() == 0) & (g["count"].diff() == 0)
run_id = (~same).groupby(loops.segment_id).cumsum()
run_len = same.groupby([loops.segment_id, run_id]).transform("sum")
loops["stuck_detected"] = same & (run_len >= 15)
truth = loops.fault == "stuck"
tp = (loops.stuck_detected & truth).sum()
prec = tp / max(1, loops.stuck_detected.sum())
rec = tp / truth.sum()
out["quality"] = {"missing_share": float(loops.speed_kmh.isna().mean()), "stuck_share": float(truth.mean()),
                  "stuck_precision": float(prec), "stuck_recall": float(rec)}
print(f"Manquants : {loops.speed_kmh.isna().mean():.2%} | bloqués : {truth.mean():.2%} | "
      f"détection des capteurs bloqués : précision {prec:.2f}, rappel {rec:.2f}")

# Nettoyage : les mesures suspectes sont retirées puis interpolées dans le temps (au plus 10 min)
for col in ["count", "occupancy", "speed_kmh"]:
    loops.loc[loops.stuck_detected, col] = np.nan
    loops[col + "_clean"] = g[col].transform(lambda s: s.interpolate(limit=10, limit_direction="both"))
print("Valeurs encore manquantes après interpolation :", f"{loops.speed_kmh_clean.isna().mean():.3%}")

# %% [markdown]
# ## 2. Analyse exploratoire du trafic

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
prof = loops.groupby(["weekend", "rain", "hour"]).speed_kmh_clean.mean().reset_index()
prof["jour"] = np.where(prof.weekend, "week-end", "semaine") + np.where(prof.rain, " (pluie)", "")
sns.lineplot(data=prof, x="hour", y="speed_kmh_clean", hue="jour", ax=axes[0])
axes[0].set(title="Vitesse moyenne du réseau par heure", xlabel="Heure", ylabel="km/h")
sample = loops.sample(60000, random_state=SEED)
axes[1].scatter(sample.occupancy_clean, sample.count_clean * 60, s=2, alpha=0.25)
axes[1].set(title="Diagramme fondamental (débit / taux d'occupation)", xlabel="Occupation (%)", ylabel="Débit (véh/h)")
heat = loops[~loops.weekend].pivot_table(index="segment_id", columns="hour", values="speed_kmh_clean")
heat = heat.loc[heat[17].sort_values().index[:20]]
sns.heatmap(heat, cmap="RdYlGn", ax=axes[2], cbar_kws={"label": "km/h"})
axes[2].set(title="Les 20 tronçons les plus lents à 17 h (semaine)", xlabel="Heure", ylabel="")
axes[2].tick_params(axis="y", labelsize=6)
plt.tight_layout()
plt.savefig(FIG / "eda.png", dpi=150)
plt.show()

# carte du réseau : vitesse moyenne à l'heure de pointe du soir
peak = loops[(~loops.weekend) & (loops.hour == 17)].groupby("segment_id").speed_kmh_clean.mean()
fig, ax = plt.subplots(figsize=(6, 6))
cmap = plt.get_cmap("RdYlGn")
for r in net.itertuples():
    off = 0.06 if (r.x1 - r.x0 + r.y1 - r.y0) > 0 else -0.06
    dx, dy = (0, off) if r.y0 == r.y1 else (off, 0)
    v = peak[r.segment_id]
    ax.plot([r.x0 + dx, r.x1 + dx], [r.y0 + dy, r.y1 + dy], color=cmap((v - 10) / 30), lw=1.5 + r.lanes * 1.3)
ax.scatter(net.x0, net.y0, color="k", s=25, zorder=3)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(10, 40))
plt.colorbar(sm, ax=ax, fraction=0.046, label="Vitesse moyenne à 17 h (km/h)")
ax.set(title="Réseau simulé (5 × 5 carrefours) à l'heure de pointe", xticks=[], yticks=[])
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(FIG / "network.png", dpi=150)
plt.show()
rain_effect = loops[(~loops.weekend) & loops.hour.isin([8, 17])].groupby("rain").speed_kmh_clean.mean()
out["eda"] = {"peak_speed_dry": float(rain_effect.get(False, np.nan)), "peak_speed_rain": float(rain_effect.get(True, np.nan)),
              "night_speed": float(loops[loops.hour.isin([2, 3, 4])].speed_kmh_clean.mean()),
              "pm_peak_speed": float(loops[(~loops.weekend) & (loops.hour == 17)].speed_kmh_clean.mean())}
out["eda"]

# %% [markdown]
# ## 3. Prévision de la vitesse à 15 minutes
# But : anticiper la congestion pour informer les véhicules (V2X) et ajuster les feux. Pour chaque
# tronçon, on prédit la vitesse moyenne des 5 minutes situées 15 minutes plus tard. Découpage
# **temporel** : jours 1 à 20 pour l'apprentissage, 21 à 24 pour la validation, 25 à 28 pour le test.
# Modèles comparés : persistance (« la vitesse ne change pas »), profil historique (moyenne par
# tronçon, type de jour et quart d'heure) et gradient boosting sur des variables retardées.

# %%
agg = (loops.set_index("ts").groupby("segment_id").resample("5min")
       .agg({"speed_kmh_clean": "mean", "occupancy_clean": "mean", "count_clean": "sum", "queue_veh": "max"}).reset_index())
agg = agg.rename(columns={"speed_kmh_clean": "speed", "occupancy_clean": "occ", "count_clean": "count"})
agg["day"] = (agg.ts.dt.normalize() - agg.ts.dt.normalize().min()).dt.days
agg["tod"] = agg.ts.dt.hour * 12 + agg.ts.dt.minute // 5
agg["weekend"] = (agg.ts.dt.day_of_week >= 5).astype(int)
agg = agg.merge(weather.assign(date=weather.date.dt.normalize()), left_on=agg.ts.dt.normalize(), right_on="date", how="left").drop(columns=["key_0", "date"], errors="ignore")
agg["rain"] = agg.rain.astype(int)
agg = agg.sort_values(["segment_id", "ts"]).reset_index(drop=True)
gs = agg.groupby("segment_id")
H = 3                                                       # 3 pas de 5 min = 15 min
agg["target"] = gs.speed.shift(-H)
for lag in [0, 1, 2, 3, 6, 12]:
    agg[f"speed_l{lag}"] = gs.speed.shift(lag)
agg["occ_l0"] = agg.occ
agg["count_l0"] = agg["count"]
agg["trend"] = agg.speed_l0 - agg.speed_l3
# vitesse moyenne des tronçons en aval (où se propage la congestion)
down = net.groupby("from_node").segment_id.apply(list).to_dict()
seg_to = net.set_index("segment_id").to_node.to_dict()
wide = agg.pivot(index="ts", columns="segment_id", values="speed")
dmean = pd.DataFrame({s: wide[[d for d in down.get(seg_to[s], []) if d in wide]].mean(axis=1) for s in wide.columns})
agg = agg.merge(dmean.stack().rename("down_speed").reset_index().rename(columns={"level_1": "segment_id"}), on=["ts", "segment_id"], how="left")
agg["seg_code"] = agg.segment_id.astype("category").cat.codes
train, val, test = agg.day < 20, (agg.day >= 20) & (agg.day < 24), agg.day >= 24
hist = agg[train].groupby(["segment_id", "weekend", "tod"]).speed.mean().rename("hist_speed")
agg = agg.join(hist, on=["segment_id", "weekend", "tod"])
# le profil historique est aussi celui de l'instant cible (tod + 3)
agg["hist_target"] = agg.groupby("segment_id")["hist_speed"].shift(-H)
FEATS = ["speed_l0", "speed_l1", "speed_l2", "speed_l3", "speed_l6", "speed_l12", "occ_l0", "count_l0", "trend",
         "down_speed", "hist_target", "tod", "weekend", "rain", "seg_code"]
ok = agg[FEATS + ["target"]].notna().all(axis=1)
m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, random_state=SEED)
m.fit(agg.loc[train & ok, FEATS], agg.loc[train & ok, "target"])
agg.loc[ok, "pred_gbm"] = m.predict(agg.loc[ok, FEATS])


def scores(mask):
    d = agg[mask & ok]
    res = {}
    for name, col in [("Persistance", "speed_l0"), ("Profil historique", "hist_target"), ("Gradient boosting", "pred_gbm")]:
        e = d[col] - d.target
        res[name] = {"MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
                     "MAPE": float((e.abs() / d.target.clip(lower=1)).mean() * 100)}
    return res


inc5 = set()
for r in inc.itertuples():
    for t in pd.date_range(r.start.floor("5min"), r.end + pd.Timedelta("30min"), freq="5min"):
        inc5.add((r.segment_id, t))
agg["during_incident"] = [(s, t) in inc5 for s, t in zip(agg.segment_id, agg.ts + pd.Timedelta(minutes=15))]
peak_mask = agg.ts.dt.hour.isin([7, 8, 16, 17, 18]) & (agg.weekend == 0)
fc = {"Test (tout)": scores(test), "Test, heures de pointe": scores(test & peak_mask),
      "Test, pendant un incident": scores(test & agg.during_incident), "Validation": scores(val)}
out["forecast"] = fc
fc_df = pd.DataFrame({(k, mdl): v for k, d in fc.items() for mdl, v in d.items()}).T
print(fc_df.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
seg = agg.loc[test & ok].groupby("segment_id").speed.std().idxmax()
d = agg[(agg.segment_id == seg) & test & ok].iloc[:288 * 2]
axes[0].plot(d.ts + pd.Timedelta("15min"), d.target, label="réel", lw=1.6, color="k")
axes[0].plot(d.ts + pd.Timedelta("15min"), d.pred_gbm, label="gradient boosting", lw=1.2)
axes[0].plot(d.ts + pd.Timedelta("15min"), d.hist_target, label="profil historique", lw=1, ls="--")
axes[0].set(title=f"Prévision à 15 min sur le tronçon {seg} (2 jours de test)", ylabel="km/h")
axes[0].legend(fontsize=8)
mae = fc_df.xs("MAE", axis=1).unstack()
mae.loc[["Test (tout)", "Test, heures de pointe", "Test, pendant un incident"]].plot.bar(ax=axes[1], rot=0)
axes[1].set(title="Erreur absolue moyenne (MAE, km/h) sur le test", ylabel="km/h", xlabel="")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "forecast.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4. Détection automatique d'incidents
# Un incident réduit brutalement la capacité d'un tronçon : la vitesse chute et l'occupation monte
# par rapport au comportement habituel à la même heure. Deux détecteurs sont comparés contre les
# incidents injectés (vérité terrain) :
# - **règle sur résidus** : alarme si, pendant 2 pas de 5 minutes consécutifs, la vitesse est
#   inférieure au profil habituel de plus de *k* écarts-types **et** l'occupation est supérieure à
#   l'habitude ;
# - **Isolation Forest** sur (résidu de vitesse, résidu d'occupation, tendance), avec la même
#   exigence de 2 pas consécutifs.
#
# Le profil habituel (moyenne et écart type) est calculé sur les jours d'apprentissage et **lissé
# sur ± 10 minutes** (sinon il ne repose que sur ~14 valeurs et sous-estime la variabilité réelle).
# Les seuils sont réglés sur la **validation** puis évalués sur le **test** (la différenciation spatiale ayant été ajoutée après une première évaluation sur ces jours, le résultat est optimiste).
#
# Un incident survenant la nuit sur une route vide ne crée aucun ralentissement : il est
# physiquement invisible pour des capteurs de trafic. On distingue donc les incidents
# **impactants**, ceux qui ont réellement formé une file (≥ 5 véhicules d'après le simulateur).

# %%
base = agg[train].groupby(["segment_id", "weekend", "tod"]).agg(m=("speed", "mean"), s=("speed", "std"), o=("occ", "mean")).reset_index()
base = base.sort_values(["segment_id", "weekend", "tod"])
roll = base.groupby(["segment_id", "weekend"])[["m", "s", "o"]].transform(lambda c: c.rolling(5, center=True, min_periods=1).mean())
base[["prof_speed", "prof_sd", "prof_occ"]] = roll.to_numpy()
agg = agg.merge(base[["segment_id", "weekend", "tod", "prof_speed", "prof_sd", "prof_occ"]], on=["segment_id", "weekend", "tod"], how="left")
agg["z_raw"] = (agg.speed - agg.prof_speed) / agg.prof_sd.clip(lower=2.0)
agg["occ_res_raw"] = agg.occ - agg.prof_occ
# Différenciation spatiale : la pluie (ou un événement) ralentit TOUT le réseau, un incident est
# local. On retire l'écart médian du réseau au même instant pour ne garder que l'écart propre au tronçon.
agg["z"] = agg.z_raw - agg.groupby("ts").z_raw.transform("median")
agg["occ_res"] = agg.occ_res_raw - agg.groupby("ts").occ_res_raw.transform("median")
train, val, test = agg.day < 20, (agg.day >= 20) & (agg.day < 24), agg.day >= 24   # index après fusion

# incidents impactants : une file d'au moins 5 véhicules s'est formée pendant l'incident (vérité terrain)
q_max = []
for r in inc.itertuples():
    w = agg[(agg.segment_id == r.segment_id) & (agg.ts >= r.start) & (agg.ts <= r.end)]
    q_max.append(float(w.queue_veh.max()) if len(w) else 0.0)
inc["max_queue"] = q_max
inc["impactful"] = inc.max_queue >= 5
inc["day"] = (inc.start - agg.ts.min()).dt.days
print(f"Incidents impactants : {inc.impactful.sum()} sur {len(inc)}")


def persist2(flag):
    """Alarme confirmée seulement si le signal dure 2 pas de 5 min consécutifs."""
    return flag & flag.groupby(agg.segment_id).shift(1, fill_value=False)


def evaluate_alarms(alarm, mask):
    """Un incident est détecté si une alarme survient sur son tronçon entre son début et 30 min
    après sa fin. Fausse alarme : début d'épisode d'alarme sans incident en cours sur le tronçon."""
    d = agg[mask].assign(alarm=alarm[mask].to_numpy())
    days = set(d.day.unique())
    incs = inc[inc.day.isin(days)]
    res = {}
    for label, sub in [("tous", incs), ("impactants", incs[incs.impactful])]:
        det, delays = 0, []
        for r in sub.itertuples():
            w = d[(d.segment_id == r.segment_id) & (d.ts >= r.start) & (d.ts <= r.end + pd.Timedelta("30min")) & d.alarm]
            if len(w):
                det += 1
                delays.append((w.ts.min() - r.start).total_seconds() / 60)
        res[f"détectés_{label}"] = f"{det}/{len(sub)}"
        res[f"taux_{label}"] = det / max(1, len(sub))
        if label == "impactants":
            res["délai_médian_min"] = float(np.median(delays)) if delays else None
    starts = d.alarm & ~d.groupby("segment_id").alarm.shift(1, fill_value=False)
    st = d[starts]
    near = [any((r.segment_id == x.segment_id) and (x.start - pd.Timedelta("10min") <= r.ts <= x.end + pd.Timedelta("45min"))
                for x in incs.itertuples()) for r in st.itertuples()]
    res["fausses_alarmes_par_jour"] = (len(st) - sum(near)) / max(1, len(days))
    return res


X = agg[["z", "occ_res", "trend"]].fillna(0)
iso = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED).fit(X[train].sample(200000, random_state=SEED))
agg["iso"] = -iso.score_samples(X)
candidates = {}
for k in [2.5, 3.0, 3.5, 4.0, 4.5]:
    candidates[("Règle résidus", k)] = persist2((agg.z < -k) & (agg.occ_res > 0))
for qq in [0.995, 0.998, 0.999, 0.9995]:
    thr = agg.loc[train, "iso"].quantile(qq)
    candidates[("Isolation Forest", qq)] = persist2((agg.iso > thr) & (agg.z < 0))
rows = [{"détecteur": n, "paramètre": p, **evaluate_alarms(a, val)} for (n, p), a in candidates.items()]
tune = pd.DataFrame(rows)
print("Réglage sur la validation :")
print(tune.round(3))
# critère : maximiser la détection des incidents impactants avec au plus 2 fausses alarmes par jour
best = {}
for name in ["Règle résidus", "Isolation Forest"]:
    t = tune[(tune["détecteur"] == name) & (tune.fausses_alarmes_par_jour <= 2)]
    t = t if len(t) else tune[tune["détecteur"] == name].sort_values("fausses_alarmes_par_jour").head(1)
    best[name] = t.sort_values(["taux_impactants", "fausses_alarmes_par_jour"], ascending=[False, True]).iloc[0]["paramètre"]
det_test = {f"{n} ({'k' if n.startswith('Règle') else 'q'} = {p})": evaluate_alarms(candidates[(n, p)], test) for n, p in best.items()}
alarm_rule = candidates[("Règle résidus", best["Règle résidus"])]
out["incident_detection"] = {"n_incidents": int(len(inc)), "n_impactful": int(inc.impactful.sum()),
                             "tuning_val": tune.to_dict(orient="records"), "test": det_test}
pd.DataFrame(det_test).T

# %%
r = inc[(inc.day >= 24) & inc.impactful].sort_values("max_queue", ascending=False).iloc[0]
d = agg[(agg.segment_id == r.segment_id) & (agg.ts >= r.start - pd.Timedelta("90min")) & (agg.ts <= r.end + pd.Timedelta("90min"))]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(d.ts, d.speed, "k-", label="vitesse mesurée")
ax.plot(d.ts, d.prof_speed, "--", label="profil habituel")
ax.axvspan(r.start, r.end, color="orange", alpha=0.25, label="incident (vérité terrain)")
al = d[alarm_rule.loc[d.index]]
ax.scatter(al.ts, al.speed, color="red", zorder=3, label="alarme")
ax.set(title=f"Exemple d'incident détecté : tronçon {r.segment_id}, capacité réduite à {r.capacity_factor:.0%}", ylabel="km/h")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "incident.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Impact des véhicules autonomes sur les ondes de congestion
# Sur l'anneau routier (80 véhicules sur 1,5 km), les conducteurs humains créent des « bouchons
# fantômes » : de petites fluctuations s'amplifient en ondes stop-and-go. On fait varier la part de
# véhicules autonomes (régulateur de distance coopératif) de 0 à 100 %, 3 graines par scénario.

# %%
rk = pd.read_csv(RES / "ring_kpis.csv")
rk_mean = rk.groupby("av_share").agg(["mean", "std"])
out["av"] = rk.groupby("av_share").mean().drop(columns="seed").reset_index().to_dict(orient="records")
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
for ax, (col, lab) in zip(axes, [("mean_speed_kmh", "Vitesse moyenne (km/h)"), ("stopped_share", "Part du temps à l'arrêt"),
                                 ("harsh_brakes_per_veh_h", "Freinages brusques / véh / h"), ("flow_veh_h", "Débit (véh/h)")]):
    ax.errorbar(rk_mean.index * 100, rk_mean[(col, "mean")], yerr=rk_mean[(col, "std")], marker="o", capsize=3)
    ax.set(xlabel="Part de véhicules autonomes (%)", title=lab)
plt.tight_layout()
plt.savefig(FIG / "av_kpis.png", dpi=150)
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
for ax, share in zip(axes, [0, 25, 100]):
    t = pd.read_parquet(DATA / f"ring_av{share:03d}.parquet")
    t = t[(t.t_s >= 300) & (t.t_s <= 900)]
    sc = ax.scatter(t.t_s, t.pos_m, c=t.speed_ms * 3.6, s=0.4, cmap="RdYlGn", vmin=0, vmax=45)
    ax.set(title=f"{share} % de véhicules autonomes", xlabel="Temps (s)")
axes[0].set_ylabel("Position sur l'anneau (m)")
fig.colorbar(sc, ax=axes, label="Vitesse (km/h)", fraction=0.02)
fig.suptitle("Diagrammes espace-temps : les bandes rouges sont des ondes stop-and-go qui remontent le trafic", y=1.02)
plt.savefig(FIG / "av_timespace.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Profils de conduite (clustering)
# À partir de la seule télémétrie (vitesse, accélération, distance radar, temps à collision), on
# calcule 7 indicateurs par conducteur humain et on les regroupe par **K-means** (k = 3). Le
# simulateur connaissant le vrai style de chaque conducteur, on peut vérifier les groupes trouvés.

# %%
df = pd.read_csv(DATA / "driver_features.csv")
F = ["mean_speed", "speed_p90", "acc_std", "max_acc", "harsh_brake_rate", "median_headway_s", "min_ttc"]
Xs = StandardScaler().fit_transform(df[F])
sil = {k_: silhouette_score(Xs, KMeans(k_, n_init=10, random_state=SEED).fit_predict(Xs)) for k_ in range(2, 7)}
km = KMeans(3, n_init=10, random_state=SEED).fit(Xs)
df["cluster"] = km.labels_
ari = adjusted_rand_score(df["style"], df.cluster)
ct = pd.crosstab(df.cluster, df["style"])
prof_c = df.groupby("cluster")[F].mean()
out["clustering"] = {"silhouette": {int(a): float(b) for a, b in sil.items()}, "ari": float(ari),
                     "crosstab": ct.to_dict(), "profiles": prof_c.round(3).to_dict(), "n_drivers": int(len(df))}
print(f"ARI (accord avec le vrai style) : {ari:.2f}")
display(ct)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(sil), list(sil.values()), "o-")
axes[0].set(title="Score de silhouette selon k", xlabel="k", ylabel="silhouette")
sns.scatterplot(data=df, x="median_headway_s", y="acc_std", hue="cluster", style="style", palette="deep", ax=axes[1], s=35)
axes[1].set(title="Groupes trouvés (couleur) et vrai style (forme)", xlabel="Temps inter-véhiculaire médian (s)", ylabel="Écart type de l'accélération")
plt.tight_layout()
plt.savefig(FIG / "clustering.png", dpi=150)
plt.show()

# %% [markdown]
# ## 7. Feux adaptatifs contre feux à temps fixe
# Un carrefour, deux flux en conflit, 3 heures de pointe du matin, 10 graines aléatoires par
# contrôleur. Le contrôleur adaptatif utilise les boucles de détection pour prolonger le vert tant
# qu'il est utile et donner la priorité à la file la plus longue.

# %%
sg = pd.read_csv(RES / "signals.csv")
sg_sum = sg.groupby("controller").agg(delay=("avg_delay_s", "mean"), delay_sd=("avg_delay_s", "std"),
                                      q_ns=("max_queue_ns", "mean"), q_ew=("max_queue_ew", "mean"))
out["signals"] = sg_sum.reset_index().to_dict(orient="records")
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
order = ["Fixe 50/50", "Fixe optimisé (Webster)", "Adaptatif (capteurs)"]
sns.barplot(data=sg, x="controller", y="avg_delay_s", order=order, ax=axes[0], errorbar="sd")
axes[0].set(title="Retard moyen par véhicule (10 simulations)", xlabel="", ylabel="secondes")
for f, lab in [("signal_queue_fixed_0.5.npy", "Fixe 50/50"), (f"signal_queue_fixed_{sim['webster_split_ns']}.npy", "Fixe optimisé"),
               ("signal_queue_actuated_a.npy", "Adaptatif")]:
    q = np.load(DATA / f).sum(axis=1)
    axes[1].plot(np.arange(len(q)) / 60, pd.Series(q).rolling(60).mean(), label=lab)
axes[1].set(title="Nombre total de véhicules en attente", xlabel="Minutes", ylabel="véhicules")
axes[1].legend()
plt.tight_layout()
plt.savefig(FIG / "signals.png", dpi=150)
plt.show()
sg_sum.round(1)

# %%
out["sim"] = sim
(RES / "analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print("Résultats enregistrés dans results/analysis.json")
