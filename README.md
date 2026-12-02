# Autonomous vehicles and traffic analysis (IoT)

IoT project 5 (Master DSSD): sensors, traffic simulation, MQTT-style data pipeline and analytics.
**All data is simulated**; no real traffic data is used. Report (French): `report/rapport.pdf`.

## Contents

| Path | Role |
|---|---|
| `src/trafficsim/` | Road network, city traffic simulator, car-following model, MQTT-style broker and edge gateway, traffic lights |
| `scripts/run_simulation.py` | Generates all data and sends it through the broker |
| `analyse_trafic.ipynb` | Sensor quality, 15-minute speed forecast, incident detection, impact of autonomous vehicles, driver clustering, adaptive lights |
| `dashboard.py` | Streamlit monitoring dashboard |
| `notebook_src.py`, `build_notebook.py` | Notebook source and converter |
| `results/`, `figures/`, `report/` | Outputs and report |

## Run (Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scriptsctivate
pip install -r requirements.txt
python scripts/run_simulation.py          # about 4 minutes; creates the Parquet files in data/
jupyter nbconvert --to notebook --execute --inplace analyse_trafic.ipynb
streamlit run dashboard.py
python report/build_report.py --author "Name"   # needs Chrome
```

## Main limitations

- Driver parameters were tuned until stop-and-go waves appeared, so the size of the gains from autonomous vehicles depends on them.
- The incident detector was improved after a first look at the test days, so its test scores are optimistic. They also rest on 8 incidents.
