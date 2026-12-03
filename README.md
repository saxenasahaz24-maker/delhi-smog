# Delhi Smog Atlas: Stubble Burning vs Delhi AQI

Data-science project: forecast Delhi AQI 2 days ahead from stubble-fire counts (NASA FIRMS), weather (Open-Meteo) and AQI (CPCB), then explain it with SHAP.

## Outputs (open in a browser, internet needed for three.js / Chart.js CDN)
- `dashboard/site.html`   scroll-driven cinematic story "The Smoke Road"
- `dashboard/index.html`  interactive dashboard (black/white smoke theme)

## Quick start (Windows PowerShell)
    .\run_demo.ps1
or manually:
    python -m venv venv
    venv\Scripts\python.exe -m pip install -r requirements.txt
    venv\Scripts\python.exe build.py --demo
    start dashboard\site.html

`--demo` uses SYNTHETIC data (a red DEMO DATA badge is shown). Do not report its numbers.

## Real data
1. Kaggle "Air Quality Data in India (2015 - 2020)": put `city_day.csv` in `data/raw/`.
2. Request a free NASA FIRMS MAP_KEY.
3. Run: `venv\Scripts\python.exe build.py --firms-key YOUR_KEY`
   (weather is downloaded automatically from Open-Meteo)

## Files
- `build.py`                  data + model (XGBoost, SHAP, counterfactual, ablation) -> JSON -> HTML
- `site_template.html`        story website template
- `dashboard_template.html`   dashboard template
- `requirements.txt`, `requirements-dev.txt`
- `Dockerfile`, `docker-compose.yml`, `.github/workflows/` (ci.yml, cd.yml), `tests/`, `scripts/check_metrics.py`, `MLOPS.md`

## MLOps (Docker, MLflow, tests, GitHub Actions CI/CD)
See **MLOPS.md** for the architecture, run commands and viva Q&A.

    docker compose up --build      # train + dashboard (localhost:8080) + MLflow UI (localhost:5000)
    pytest -v                      # tests
    python scripts/check_metrics.py   # quality gate

## Limitations
SHAP and the "what if fires stopped" simulator describe the MODEL, not proven causation. Delhi AQI also depends on vehicles, dust, industry and weather.
