"""Build the IoT project report (French) from results/*.json|csv, then print it to PDF.

    python report/build_report.py --author "Prénom Nom"
"""
import argparse
import html
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
CSS = """
@page { size: A4; margin: 20mm 19mm; }
:root { --ink:#1c2433; --muted:#5a6475; --accent:#2f62ae; --line:#d9dee7; --soft:#f3f5f9; }
html { font-size: 10.5pt; } body { font-family: Cambria, Georgia, serif; color: var(--ink); line-height: 1.5; margin: 0; }
h1,h2,h3,th,.caption,.kpi,.cover { font-family: "Segoe UI", Calibri, Arial, sans-serif; }
h2 { font-size: 14pt; color: var(--accent); margin: 18pt 0 6pt; border-bottom: 1px solid var(--line); padding-bottom: 3pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; text-align: justify; } ul,ol { margin: 0 0 8pt 16pt; padding: 0; } li { margin-bottom: 3pt; }
code { font-family: Consolas, monospace; font-size: 9pt; background: var(--soft); padding: 0 2pt; border-radius: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 6pt; font-size: 9.3pt; break-inside: avoid; }
th { background: var(--soft); text-align: left; font-weight: 600; } th,td { border: 1px solid var(--line); padding: 3.5pt 6pt; vertical-align: top; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; } tr.best td { font-weight: 700; }
figure { margin: 6pt 0 10pt; break-inside: avoid; text-align: center; } figure img, figure svg { max-width: 100%; }
.caption { font-size: 8.5pt; color: var(--muted); margin-top: 3pt; text-align: center; }
.cover { height: 245mm; display: flex; flex-direction: column; justify-content: center; break-after: page; }
.cover .kicker { font-size: 10pt; letter-spacing: 1.5pt; color: var(--accent); font-weight: 600; text-transform: uppercase; }
.cover h1 { font-size: 28pt; line-height: 1.15; margin: 10pt 0; } .cover .sub { font-size: 13pt; color: var(--muted); margin-bottom: 30pt; }
.cover table { width: auto; } .cover td { border: none; padding: 2pt 14pt 2pt 0; } .cover td:first-child { color: var(--muted); }
.kpis { display: flex; gap: 8pt; margin: 6pt 0 10pt; break-inside: avoid; }
.kpi { flex: 1; border: 1px solid var(--line); border-radius: 5pt; padding: 7pt 9pt; }
.kpi b { display: block; font-size: 16pt; color: var(--accent); } .kpi span { font-size: 8.5pt; color: var(--muted); }
.note { border-left: 3pt solid var(--accent); background: var(--soft); padding: 6pt 9pt; margin: 6pt 0 9pt; font-size: 9.5pt; break-inside: avoid; }
.toc ol { list-style: none; margin-left: 0; } .toc li { border-bottom: 1px dotted var(--line); padding: 2pt 0; }
.pb { break-before: page; }
"""


def f(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=0):
    return f"{100 * x:.{d}f} %".replace(".", ",")


def n(x):
    return f"{int(x):,}".replace(",", " ")


def table(head, rows, cap, num=(), best=None):
    h = "".join(f"<th class='n'>{c}</th>" if i in num else f"<th>{c}</th>" for i, c in enumerate(head))
    b = "".join(f"<tr{' class=best' if k == best else ''}>" + "".join(
        f"<td class='n'>{v}</td>" if i in num else f"<td>{v}</td>" for i, v in enumerate(r)) + "</tr>" for k, r in enumerate(rows))
    return f"<table><tr>{h}</tr>{b}</table><div class='caption'>{cap}</div>"


def fig(name, cap, w=100):
    return f"<figure><img src='../figures/{name}' style='width:{w}%'><div class='caption'>{cap}</div></figure>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="[Nom de l'étudiant]")
    a = ap.parse_args()
    r = json.loads((ROOT / "results/analysis.json").read_text(encoding="utf-8"))
    sim = r["sim"]
    q, e, fc, det, cl = r["quality"], r["eda"], r["forecast"], r["incident_detection"], r["clustering"]
    av = pd.DataFrame(r["av"]).set_index("av_share")
    sg = pd.DataFrame(r["signals"]).set_index("controller")
    edge = sim["edge"]
    d = date.today()
    T = fc["Test (tout)"]
    P = fc["Test, heures de pointe"]
    I = fc["Test, pendant un incident"]
    rule_name = next(k for k in det["test"] if k.startswith("Règle"))
    iso_name = next(k for k in det["test"] if k.startswith("Isolation"))
    dr, di = det["test"][rule_name], det["test"][iso_name]
    best_fixed = sg.loc["Fixe optimisé (Webster)", "delay"]
    adapt = sg.loc["Adaptatif (capteurs)", "delay"]

    sensors = table(
        ["Capteur", "Emplacement", "Mesure", "Fréquence", "Usage dans le projet", "Limites"],
        [["LiDAR", "véhicule", "nuage de points 3D, distance aux obstacles", "10–20 Hz", "perception, distance au véhicule précédent", "coût, pluie et brouillard"],
         ["Radar", "véhicule", "distance et vitesse relative", "20 Hz", "temps à collision (TTC), régulateur adaptatif", "faible résolution latérale"],
         ["Caméra", "véhicule / carrefour", "images", "30 Hz", "lecture des feux, comptage, files", "éclairage, vie privée"],
         ["GPS + IMU", "véhicule", "position, vitesse, accélération", "1–100 Hz", "télémétrie, freinages brusques", "précision GPS en ville (≈ 3–5 m)"],
         ["Bus CAN", "véhicule", "vitesse roue, freinage, direction", "10–100 Hz", "style de conduite", "accès constructeur"],
         ["Boucle inductive", "chaussée", "comptage, occupation, vitesse", "1 / min", "état du réseau, prévision, incidents", "pannes, valeurs figées"],
         ["Unité de bord de route (RSU)", "carrefour", "phase des feux, messages V2X", "événementiel", "feux adaptatifs, alertes", "couverture"],
         ["Station météo", "réseau", "pluie, visibilité", "1 / 10 min", "contexte des analyses", "localisation"]],
        "Tableau 1. Capteurs du système. Sont simulés dans ce projet : les boucles, le GPS/IMU, le radar (distance et TTC), les feux et la météo.")

    fc_rows = []
    for k, lab in [("Test (tout)", "Toutes périodes"), ("Test, heures de pointe", "Heures de pointe"), ("Test, pendant un incident", "Pendant un incident")]:
        for m in ["Persistance", "Profil historique", "Gradient boosting"]:
            x = fc[k][m]
            fc_rows.append([lab if m == "Persistance" else "", m, f(x["MAE"], 2), f(x["RMSE"], 2), f(x["MAPE"], 1) + " %"])
    fc_table = table(["Période (test)", "Modèle", "MAE (km/h)", "RMSE (km/h)", "MAPE"], fc_rows,
                     "Tableau 3. Prévision de la vitesse à 15 minutes sur les 4 jours de test.", (2, 3, 4))

    tune = pd.DataFrame(det["tuning_val"])
    tune_rows = [[t["détecteur"], t["paramètre"], t["détectés_impactants"], t["détectés_tous"], f(t["fausses_alarmes_par_jour"], 2)] for t in tune.to_dict("records")]
    tune_table = table(["Détecteur", "Seuil", "Incidents impactants détectés", "Tous incidents détectés", "Fausses alarmes / jour"],
                       tune_rows, "Tableau 4. Réglage des détecteurs sur les 4 jours de validation.", (2, 3, 4))
    det_table = table(["Détecteur (seuil retenu)", "Impactants détectés", "Tous détectés", "Délai médian", "Fausses alarmes / jour"],
                      [[k, v["détectés_impactants"], v["détectés_tous"], f"{f(v['délai_médian_min'], 1)} min" if v["délai_médian_min"] else "–",
                        f(v["fausses_alarmes_par_jour"], 2)] for k, v in det["test"].items()],
                      "Tableau 5. Détection d'incidents sur les 4 jours de test. Les seuils viennent de la validation, mais la différenciation spatiale a été ajoutée après examen des fausses alarmes de ces mêmes jours : ces résultats sont donc optimistes.", (1, 2, 3, 4))

    av_rows = [[pct(s), f(x.mean_speed_kmh), pct(x.stopped_share), f(x.harsh_brakes_per_veh_h, 2), pct(x.ttc_below_2s_share, 2), n(x.flow_veh_h)]
               for s, x in av.iterrows()]
    av_table = table(["Véhicules autonomes", "Vitesse moyenne (km/h)", "Temps à l'arrêt", "Freinages brusques / véh / h", "TTC < 2 s", "Débit (véh/h)"],
                     av_rows, "Tableau 6. Indicateurs sur l'anneau routier (moyenne de 3 simulations par scénario, 80 véhicules sur 1,5 km).", (1, 2, 3, 4, 5))
    sg_rows = [[c, f(x.delay), f(x.delay_sd), n(x.q_ns), n(x.q_ew)] for c, x in sg.loc[["Fixe 50/50", "Fixe optimisé (Webster)", "Adaptatif (capteurs)"]].iterrows()]
    sg_table = table(["Contrôleur", "Retard moyen (s/véh)", "Écart type", "File max. nord-sud", "File max. est-ouest"], sg_rows,
                     "Tableau 7. Feux tricolores : 3 heures de pointe, 10 simulations par contrôleur.", (1, 2, 3, 4), 2)
    ct = pd.DataFrame(cl["crosstab"])
    ct_table = table(["Groupe trouvé"] + list(ct.columns), [[f"Groupe {i}"] + [int(v) for v in row] for i, row in ct.iterrows()],
                     f"Tableau 8. Groupes K-means (k = 3) contre le vrai style des {cl['n_drivers']} conducteurs humains.", tuple(range(1, len(ct.columns) + 1)))

    body = f"""
<section class="cover">
  <div class="kicker">Master DSSD · Internet des objets</div>
  <h1>Véhicules autonomes et analyse de trafic</h1>
  <div class="sub">Capteurs, simulation du trafic, chaîne de données IoT et analyses : prévision, détection d'incidents, impact des véhicules autonomes</div>
  <table><tr><td>Étudiant</td><td>{html.escape(a.author)}</td></tr><tr><td>Projet</td><td>n° 5 de la liste des projets IoT</td></tr>
  <tr><td>Établissement</td><td>ESEN, Université de la Manouba</td></tr><tr><td>Date</td><td>{d.day} {MOIS[d.month - 1]} {d.year}</td></tr></table>
</section>

<section class="toc"><h2>Sommaire</h2><ol>
<li>1. Contexte et objectifs</li><li>2. Capteurs et cas d'usage</li><li>3. Architecture IoT</li><li>4. Simulation du trafic</li>
<li>5. Qualité des données capteurs</li><li>6. Analyse exploratoire</li><li>7. Prévision de la vitesse à 15 minutes</li>
<li>8. Détection automatique d'incidents</li><li>9. Impact des véhicules autonomes</li><li>10. Profils de conduite</li>
<li>11. Feux adaptatifs</li><li>12. Applicabilité : impact, passage à l'échelle, potentiel</li><li>13. Limites et perspectives</li><li>Annexe : organisation du code</li></ol></section>

<h2>1. Contexte et objectifs</h2>
<p>Les véhicules autonomes et connectés transforment la circulation urbaine en capteurs mobiles : chacun mesure en permanence sa vitesse, son accélération et la distance aux autres véhicules. Couplées aux capteurs fixes de la ville (boucles de comptage, caméras, feux connectés), ces données permettent de suivre le trafic en temps réel, d'anticiper la congestion, de détecter les accidents et d'adapter les feux.</p>
<p>Le projet construit une chaîne complète, des capteurs aux décisions : un simulateur de trafic qui produit des données de capteurs réalistes, une architecture IoT inspirée de MQTT avec traitement en périphérie (<i>edge</i>), puis cinq analyses : qualité des données, prévision de la vitesse, détection d'incidents, impact des véhicules autonomes sur les ondes de congestion, profils de conduite et commande adaptative des feux. Faute de données réelles accessibles, toutes les données sont simulées ; l'avantage est de connaître la <b>vérité terrain</b> (incidents, pannes de capteurs, style de chaque conducteur), ce qui permet d'évaluer objectivement chaque méthode.</p>
<div class="kpis">
<div class="kpi"><b>{n(sim['loop_messages'])}</b><span>messages de boucles de comptage (28 jours, 80 tronçons)</span></div>
<div class="kpi"><b>{sim['n_incidents']}</b><span>incidents injectés (vérité terrain)</span></div>
<div class="kpi"><b>{n(edge['telemetry_messages'])}</b><span>messages de télémétrie véhicule (1 Hz)</span></div>
<div class="kpi"><b>× {n(edge['bandwidth_reduction'])}</b><span>réduction de bande passante par l'edge</span></div>
</div>

<h2>2. Capteurs et cas d'usage</h2>
<p>Un véhicule autonome combine des capteurs de perception (LiDAR, radar, caméras), de localisation (GPS, centrale inertielle) et l'état interne du véhicule (bus CAN). L'infrastructure ajoute des capteurs fixes et des unités de bord de route qui communiquent avec les véhicules (V2I). Le tableau 1 résume leur rôle dans le projet.</p>
{sensors}
<p><b>Cas d'usage retenus :</b></p>
<ul>
<li><b>Supervision du réseau</b> en temps réel (vitesse, occupation, files) pour un centre de gestion du trafic.</li>
<li><b>Prévision de la congestion à 15 minutes</b> pour informer les conducteurs et les véhicules autonomes (guidage, choix d'itinéraire).</li>
<li><b>Détection automatique d'incidents</b> pour déclencher plus vite les secours et l'information des usagers.</li>
<li><b>Sécurité</b> : alertes embarquées quand le temps à collision passe sous 2 secondes, analyse des freinages brusques et des styles de conduite (assurance, flottes).</li>
<li><b>Fluidification</b> : mesure de l'effet des véhicules autonomes sur les « bouchons fantômes » et commande adaptative des feux.</li>
</ul>

<h2>3. Architecture IoT</h2>
<figure>{(REPORT / 'architecture.svg').read_text(encoding='utf-8')}<div class="caption">Figure 1. Architecture en cinq couches, des capteurs aux services. Les traitements urgents (alertes de sécurité) restent en périphérie ; seuls des résumés remontent vers la plateforme.</div></figure>
<p>Les objets publient leurs mesures sur un <b>broker MQTT</b>, protocole léger de publication/abonnement standard de l'IoT. Les sujets (<i>topics</i>) sont hiérarchiques : <code>city/loop/&lt;tronçon&gt;/measure</code>, <code>city/av/&lt;véhicule&gt;/telemetry</code>, <code>city/av/&lt;véhicule&gt;/alert</code>, <code>city/edge/&lt;passerelle&gt;/summary</code>. Les consommateurs s'abonnent avec des jokers (<code>+</code> pour un niveau, <code>#</code> pour tous les suivants). Le projet implémente un broker en mémoire qui respecte ces règles de correspondance et mesure le volume échangé ; un déploiement réel utiliserait Mosquitto ou EMQX sans changer les sujets.</p>
<p>La <b>passerelle edge</b> du véhicule reçoit la télémétrie à 1 Hz, déclenche localement les alertes de sécurité (temps à collision &lt; 2 s ou décélération &lt; −3 m/s²) et n'envoie à la plateforme qu'un résumé par minute. Sur le scénario avec 25 % de véhicules autonomes, {n(edge['telemetry_messages'])} messages bruts ({f(edge['raw_bytes'] / 1e6, 1)} Mo) deviennent {edge['summaries']} résumés ({n(edge['edge_summary_bytes'])} octets) et {edge['alerts']} alertes ({n(edge['alert_bytes'])} octets), soit, alertes comprises, une réduction d'un facteur {n(edge['bandwidth_reduction'])}, tandis que les alertes sont levées localement, sans aller-retour vers le cloud : c'est ce qui rend la télémétrie de milliers de véhicules supportable en bande passante et en latence.</p>

<h2>4. Simulation du trafic</h2>
<h3>4.1 Échelle de la ville (macroscopique)</h3>
<p>Le réseau est une grille de 5 × 5 carrefours à feux reliés par 80 tronçons orientés (300 à 750 m). La ligne et la colonne centrales sont des artères (3 voies, 60 km/h, 55 % de vert) ; les autres rues ont 1 ou 2 voies à 40–50 km/h. Pour chaque tronçon et chaque minute pendant 28 jours :</p>
<ul>
<li><b>Demande</b> : profil journalier à deux pointes (8 h et 17 h 30) en semaine, une bosse l'après-midi le week-end, variabilité journalière et fluctuations locales autorégressives.</li>
<li><b>Capacité</b> : diagramme fondamental de Greenshields (capacité par voie = vitesse libre × densité de blocage / 4), réduite par la part de vert du feu, la pluie (−15 %), les incidents (il reste 25 à 60 % de la capacité) et le débordement des files en aval (<i>spillback</i>).</li>
<li><b>Files et vitesses</b> : chaque tronçon est une file d'attente ; la vitesse combine le temps de parcours (Greenshields), le retard au feu (formule de Webster) et l'attente dans la file. Les conducteurs évitent les tronçons très chargés (report d'itinéraire).</li>
<li><b>Capteurs</b> : une boucle par tronçon mesure le comptage (loi de Poisson), le taux d'occupation et la vitesse (bruit de mesure). Comme sur un vrai réseau, {pct(q['missing_share'], 1)} des mesures manquent et des capteurs se <b>bloquent</b> pendant 2 à 6 heures ({pct(q['stuck_share'], 2)} des mesures).</li>
<li><b>Scénario</b> : {sim['rain_days']} jours de pluie et {sim['n_incidents']} incidents, plus fréquents aux heures chargées, d'une durée de 10 à 150 minutes.</li>
</ul>
<p>Les 28 jours sont simulés en {f(sim['macro_sim_seconds'], 0)} secondes, puis les {n(sim['loop_messages'])} mesures transitent par le broker vers le service d'ingestion ({f(sim['loop_ingest_seconds'], 0)} s).</p>
<h3>4.2 Échelle du véhicule (microscopique)</h3>
<p>Un anneau routier de 1,5 km à une voie accueille 80 véhicules, un dispositif inspiré de l'expérience de Sugiyama et al. (2008), menée avec 22 voitures sur un anneau de 230 m, qui a montré que des embouteillages apparaissent sans aucun obstacle. Chaque véhicule suit le précédent selon l'<b>Intelligent Driver Model</b> (IDM, Treiber et al., 2000). Les conducteurs humains ont un temps de réaction bruité et un style agressif, normal ou prudent (temps inter-véhiculaire, accélération et freinage différents). Les véhicules autonomes n'ont pas de bruit et utilisent un <b>régulateur de distance coopératif</b> qui tient aussi compte du véhicule situé deux places devant (communication V2V). Chaque véhicule publie sa télémétrie à 1 Hz : position, vitesse, accélération, distance radar et temps à collision. Les paramètres des conducteurs humains et la densité ont été <b>ajustés jusqu'à l'apparition d'ondes stop-and-go</b> ; avec les premiers réglages, plus doux, il ne s'en formait presque pas. L'ampleur des gains de la section 9 dépend donc de ces choix.</p>
<h3>4.3 Carrefour à feux</h3>
<p>Un carrefour isolé reçoit deux flux en conflit pendant 3 heures de pointe du matin (le flux nord-sud domine la pointe). Trois contrôleurs sont comparés : temps fixe 50/50, temps fixe optimisé (répartition du vert proportionnelle à la demande moyenne, méthode de Webster : {pct(sim['webster_split_ns'])} pour le nord-sud) et contrôle <b>adaptatif</b> alimenté par les boucles : le vert est prolongé tant qu'il est utile et donné à la file la plus longue (vert minimal 10 s, maximal 60 s, 4 s de jaune).</p>

<h2>5. Qualité des données capteurs</h2>
<p>Une valeur manquante se voit ; un capteur <b>bloqué</b>, qui répète sa dernière valeur, ne se voit pas et fausse silencieusement toutes les analyses. Règle de détection : vitesse et comptage strictement constants pendant au moins 15 minutes consécutives (sur des données réelles, une vitesse mesurée ne reste jamais identique au dixième près). Résultat contre la vérité terrain : <b>précision {f(q['stuck_precision'], 2)}, rappel {f(q['stuck_recall'], 2)}</b>. Les quelques minutes manquées sont le début de chaque panne (les 15 premières minutes, nécessaires pour confirmer). Les valeurs suspectes sont retirées puis interpolées dans le temps (10 minutes au plus).</p>

<h2>6. Analyse exploratoire</h2>
{fig('eda.png', 'Figure 2. Vitesse moyenne par heure (semaine, week-end, pluie), diagramme fondamental mesuré par les boucles et carte de chaleur des 20 tronçons les plus lents à 17 h.')}
<p>Le réseau circule à {f(e['night_speed'])} km/h la nuit et descend à {f(e['pm_peak_speed'])} km/h en moyenne à 17 h en semaine ; les artères centrales saturent aux pointes. La pluie réduit la vitesse de pointe de {f(e['peak_speed_dry'])} à {f(e['peak_speed_rain'])} km/h. Le nuage débit/occupation reproduit la forme classique du diagramme fondamental : le débit croît avec l'occupation puis s'effondre en congestion.</p>
{fig('network.png', 'Figure 3. Vitesse moyenne à 17 h en semaine sur chaque tronçon (épaisseur = nombre de voies).', 52)}

<h2>7. Prévision de la vitesse à 15 minutes</h2>
<p>Pour chaque tronçon, on prédit la vitesse moyenne 15 minutes plus tard à partir des 5 minutes courantes. Le découpage est <b>temporel</b> (jours 1–20 apprentissage, 21–24 validation, 25–28 test) pour ne jamais utiliser le futur. Trois méthodes : la <b>persistance</b> (la vitesse ne change pas), le <b>profil historique</b> (moyenne habituelle du tronçon à cette heure) et un <b>gradient boosting</b> (<code>HistGradientBoostingRegressor</code>) qui combine les vitesses passées (5 à 60 min), l'occupation, le comptage, la tendance, la vitesse des tronçons en aval, le profil historique, l'heure, le type de jour et la pluie.</p>
{fc_table}
{fig('forecast.png', 'Figure 4. Prévision sur un tronçon pendant deux jours de test, et erreur moyenne selon la période.')}
<p>Le gradient boosting est le meilleur en général ({f(T['Gradient boosting']['MAE'], 2)} km/h d'erreur moyenne contre {f(T['Persistance']['MAE'], 2)} pour la persistance) et surtout aux heures de pointe ({f(P['Gradient boosting']['MAE'], 2)} contre {f(P['Persistance']['MAE'], 2)}), là où la prévision est utile : il anticipe la formation et la résorption des files. Le profil historique seul est le moins bon, car il ignore la situation du jour (pluie, incidents). Pendant un incident, en revanche, aucun modèle n'est bon et le gradient boosting fait même légèrement moins bien que la persistance ({f(I['Gradient boosting']['MAE'], 2)} contre {f(I['Persistance']['MAE'], 2)} km/h) : un accident est imprévisible par nature. C'est pourquoi la prévision doit être couplée à la détection d'incidents.</p>

<h2>8. Détection automatique d'incidents</h2>
<p>Un incident réduit la capacité d'un tronçon : la vitesse chute et l'occupation monte par rapport à l'habitude. Deux détecteurs sont comparés : une <b>règle sur résidus</b> (vitesse inférieure au profil habituel de plus de <i>k</i> écarts-types et occupation supérieure à l'habitude, pendant 2 pas de 5 minutes) et un <b>Isolation Forest</b> (détection d'anomalies non supervisée) sur les mêmes résidus. Trois choix de conception se sont révélés décisifs :</p>
<ul>
<li><b>Un profil lissé.</b> Le profil habituel calculé case par case ne repose que sur une quinzaine de valeurs et sous-estime la variabilité réelle : il est lissé sur ± 10 minutes.</li>
<li><b>La différenciation spatiale.</b> Une première version déclenchait {f(38.5, 1)} fausses alarmes par jour sur le test, contre 0,25 en validation : deux des quatre jours de test étaient pluvieux, et la pluie ralentit tout le réseau. Un incident est au contraire local. En retirant à chaque instant l'écart médian de l'ensemble du réseau, on ne garde que ce qui est propre au tronçon, et les fausses alarmes disparaissent presque.</li>
<li><b>Les incidents impactants.</b> Sur {det['n_incidents']} incidents, seuls {det['n_impactful']} ont réellement formé une file : un incident de nuit sur une route vide n'a aucun effet mesurable et ne peut pas être vu par des capteurs de trafic. Les deux taux sont rapportés.</li>
</ul>
{tune_table}
{det_table}
{fig('incident.png', "Figure 5. Exemple d'incident détecté sur le jeu de test : la vitesse s'effondre à l'intérieur de la période d'incident, les alarmes se déclenchent en quelques minutes.", 80)}
<p>Sur le test, la règle sur résidus détecte <b>{dr['détectés_impactants']} incidents impactants</b>, avec un délai médian de {f(dr['délai_médian_min'], 0)} minutes et {f(dr['fausses_alarmes_par_jour'], 1)} fausse alarme par jour pour tout le réseau. L'Isolation Forest est un peu moins sensible ({di['détectés_impactants']}) avec {f(di['fausses_alarmes_par_jour'], 1)} fausse alarme par jour. Ces chiffres reposent sur peu d'incidents de test et restent indicatifs ; la tendance est cependant nette et cohérente entre validation et test.</p>

<h2>9. Impact des véhicules autonomes</h2>
{av_table}
{fig('av_timespace.png', 'Figure 6. Diagrammes espace-temps sur l’anneau : chaque point est un véhicule ; les bandes rouges sont des ondes stop-and-go qui remontent le trafic.')}
{fig('av_kpis.png', 'Figure 7. Indicateurs selon la part de véhicules autonomes (moyenne et écart type sur 3 simulations).')}
<p>Avec des conducteurs humains seuls, de petites hésitations s'amplifient en ondes stop-and-go : les véhicules sont à l'arrêt {pct(av.loc[0.0, 'stopped_share'])} du temps et roulent en moyenne à {f(av.loc[0.0, 'mean_speed_kmh'])} km/h. Les freinages brusques diminuent dès 10 % de véhicules autonomes, mais l'effet sur les arrêts reste faible et variable jusqu'à 25 % (entre {pct(av.loc[0.25, 'stopped_share'])} et {pct(av.loc[0.0, 'stopped_share'])} du temps à l'arrêt) : quelques véhicules isolés ne suffisent pas à casser une onde déjà formée. L'effet devient net au-delà : à 50 %, le temps à l'arrêt tombe à {pct(av.loc[0.5, 'stopped_share'])}, les freinages brusques sont divisés par {f(av.loc[0.0, 'harsh_brakes_per_veh_h'] / max(av.loc[0.5, 'harsh_brakes_per_veh_h'], 1e-9), 0)} et le débit passe de {n(av.loc[0.0, 'flow_veh_h'])} à {n(av.loc[0.5, 'flow_veh_h'])} véh/h ; à 100 %, les ondes disparaissent et le débit atteint {n(av.loc[1.0, 'flow_veh_h'])} véh/h. Ce résultat rejoint l'expérience réelle de Stern et al. (2018), où un seul véhicule autonome bien réglé a suffi à dissiper les ondes d'un anneau de 22 voitures. La sécurité s'améliore en même temps : les situations où le temps à collision passe sous 2 secondes deviennent rares.</p>

<h2>10. Profils de conduite</h2>
<p>À partir de la seule télémétrie, sept indicateurs sont calculés pour chaque conducteur humain (vitesse moyenne et 90<sup>e</sup> centile, variabilité et pics d'accélération, taux de freinages brusques, temps inter-véhiculaire médian, temps à collision minimal), puis regroupés par K-means. Le score de silhouette est comparable pour 2 et 3 groupes ({f(cl['silhouette']['2'], 2)} et {f(cl['silhouette']['3'], 2)}) ; k = 3 est retenu car il correspond aux trois styles du simulateur.</p>
{ct_table}
{fig('clustering.png', 'Figure 8. Choix du nombre de groupes et groupes trouvés dans le plan temps inter-véhiculaire / variabilité de l’accélération.', 90)}
<p>Les groupes retrouvent presque parfaitement les vrais styles (indice de Rand ajusté = {f(cl['ari'], 2)}). Le temps inter-véhiculaire est l'indicateur le plus discriminant. Sur des données réelles, les styles sont moins tranchés et l'accord serait plus faible, mais la méthode montre qu'une flotte peut identifier les conduites à risque sans capteur supplémentaire (assurance au kilométrage, formation des chauffeurs).</p>

<h2>11. Feux adaptatifs</h2>
{sg_table}
{fig('signals.png', 'Figure 9. Retard moyen par contrôleur et nombre de véhicules en attente pendant la pointe.')}
<p>Le plan fixe 50/50 est saturé à la pointe : la file nord-sud dépasse 200 véhicules. Un plan fixe bien réglé fait nettement mieux, et c'est la comparaison honnête. Le contrôleur adaptatif réduit encore le retard moyen de {f(best_fixed, 1)} à {f(adapt, 1)} secondes par véhicule, soit <b>{pct(1 - adapt / best_fixed)} de moins</b>, et la file maximale nord-sud de moitié, sans infrastructure lourde : il suffit des boucles déjà en place et d'une logique simple dans la passerelle du carrefour.</p>

<h2>12. Applicabilité : impact, passage à l'échelle, potentiel</h2>
<ul>
<li><b>Impact réel.</b> Détecter un incident en 5 à 10 minutes plutôt qu'à l'appel d'un témoin accélère les secours et l'information des usagers ; moins de stop-and-go signifie moins d'accidents par l'arrière, de consommation et d'émissions ; des feux adaptatifs réduisent les temps perdus aux carrefours.</li>
<li><b>Passage à l'échelle.</b> Le traitement en périphérie divise le volume transmis par plus de {n(edge['bandwidth_reduction'] // 100 * 100)} ; MQTT et ses sujets hiérarchiques se répartissent naturellement entre plusieurs brokers ; les analyses par tronçon se parallélisent ; 28 jours de mesures de 80 tronçons tiennent dans {f((ROOT / 'data/loops.parquet').stat().st_size / 1e6, 0)} Mo en Parquet.</li>
<li><b>Potentiel commercial.</b> Plateformes de gestion du trafic pour les villes, services de données pour les constructeurs et les applications de navigation, assurance basée sur le comportement, optimisation de flottes (taxis, livraisons, navettes autonomes).</li>
</ul>

<h2>13. Limites et perspectives</h2>
<ul>
<li><b>Données simulées.</b> Les modèles reproduisent les phénomènes connus (diagramme fondamental, files, ondes stop-and-go) mais pas toute la complexité réelle ; les performances seraient plus faibles sur des données de terrain. Étape suivante : valider sur des données ouvertes (PeMS en Californie, highD/NGSIM pour les trajectoires).</li>
<li><b>Simplifications.</b> Réseau en grille, un seul anneau pour la microsimulation, un carrefour isolé ; pas de changement de voie ni de piétons. Un simulateur comme SUMO permettrait de lever ces limites.</li>
<li><b>Test non totalement indépendant.</b> La différenciation spatiale a été conçue après avoir vu les erreurs des jours de test. Une évaluation sur un nouveau scénario simulé (autre graine), détecteur figé, reste à faire.</li>
<li><b>Peu d'incidents de test.</b> Les taux de détection reposent sur quelques incidents ; une campagne plus longue réduirait l'incertitude.</li>
<li><b>Sécurité et vie privée.</b> La télémétrie des véhicules est une donnée personnelle (RGPD) : agrégation en périphérie, pseudonymisation et chiffrement TLS des échanges MQTT sont indispensables.</li>
<li><b>Perspectives.</b> Prévision spatio-temporelle par réseaux de graphes, apprentissage par renforcement pour coordonner plusieurs carrefours, fusion caméra/LiDAR pour la détection d'incidents, et déploiement réel du broker (Mosquitto) avec des capteurs physiques.</li>
</ul>

<h2 class="pb">Annexe : organisation du code</h2>
<table><tr><th>Fichier</th><th>Rôle</th></tr>
<tr><td><code>src/trafficsim/network.py</code></td><td>Réseau en grille, capacités (Greenshields), feux</td></tr>
<tr><td><code>src/trafficsim/macro.py</code></td><td>Simulation de la ville à la minute, incidents, météo, modèle de boucle et pannes de capteurs</td></tr>
<tr><td><code>src/trafficsim/micro.py</code></td><td>Anneau routier, modèle IDM, régulateur coopératif des véhicules autonomes, télémétrie, indicateurs</td></tr>
<tr><td><code>src/trafficsim/broker.py</code></td><td>Broker de type MQTT (sujets, jokers), passerelle edge (alertes, résumés)</td></tr>
<tr><td><code>src/trafficsim/signals.py</code></td><td>Carrefour : contrôleurs à temps fixe et adaptatif</td></tr>
<tr><td><code>scripts/run_simulation.py</code></td><td>Génère toutes les données et les fait transiter par le broker</td></tr>
<tr><td><code>analyse_trafic.ipynb</code></td><td>Toutes les analyses de ce rapport (exécuté, avec sorties)</td></tr>
<tr><td><code>dashboard.py</code></td><td>Tableau de bord Streamlit de supervision</td></tr></table>
<p>Exécution : <code>python scripts/run_simulation.py</code> (≈ 4 min), puis exécution du notebook, puis <code>streamlit run dashboard.py</code>. Toutes les simulations utilisent des graines fixes et se reproduisent à l'identique.</p>
"""
    out = REPORT / "rapport.html"
    out.write_text(f"<!doctype html><html lang='fr'><head><meta charset='utf-8'><title>Véhicules autonomes et analyse de trafic</title><style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    browser = next(b for b in [shutil.which("chrome"), r"C:\Program Files\Google\Chrome\Application\chrome.exe"] if b and Path(b).exists())
    pdf = REPORT / "rapport.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", out.as_uri()], check=True, capture_output=True)
    print("PDF:", pdf)


if __name__ == "__main__":
    main()
