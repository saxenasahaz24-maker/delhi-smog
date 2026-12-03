# MLOps Layer: Delhi Smog Atlas

Data science project (AQI forecast, 2 days ahead) ke upar MLOps add kiya gaya hai: **experiment tracking, model versioning, automated tests, quality gate, Docker, CI/CD**.

## Architecture

```
git push / PR / weekly cron
        |
        v
 GitHub Actions  CI  (.github/workflows/ci.yml)
   1. test    : ruff lint + pytest (unit + end-to-end)
   2. train   : python build.py --demo  -> MLflow logs + models/model.joblib + metrics.json
                python scripts/check_metrics.py   <- QUALITY GATE (fail = red build)
   3. docker  : build image + smoke test (container trains successfully)
        |  (only if CI is green, on main)
        v
 GitHub Actions  CD  (.github/workflows/cd.yml)
   - push image to GitHub Container Registry (ghcr.io/<user>/<repo>:latest + :sha)
   - deploy dashboard/ to GitHub Pages
```

## What was added (file by file)

| File | Purpose |
|---|---|
| `build.py` (modified) | Now saves `models/model.joblib` + `models/metrics.json` and logs params/metrics/artifacts to **MLflow**. New flags: `--no-mlflow`, `--out-dir`, `--model-dir`. Old commands still work. |
| `scripts/check_metrics.py` | **Quality gate**: fails if MAE too high, R2 too low, or model does not beat the persistence baseline. |
| `tests/test_pipeline.py` | 4 tests: data validity, no target leakage, end-to-end pipeline, quality-gate logic. |
| `Dockerfile`, `.dockerignore` | Reproducible environment (python 3.11-slim + libgomp1 for xgboost). |
| `docker-compose.yml` | 3 services: `train`, `dashboard` (nginx, port 8080), `mlflow` UI (port 5000). |
| `.github/workflows/ci.yml` | Continuous Integration + weekly Continuous Training (cron). |
| `.github/workflows/cd.yml` | Continuous Delivery: Docker image to GHCR + dashboard to GitHub Pages. |
| `requirements.txt` / `requirements-dev.txt` | Runtime deps (+ joblib, mlflow) / dev deps (pytest, ruff). |
| `pytest.ini`, `.gitignore` | Config. |

## How to run

**Locally (Windows PowerShell)**
```
venv\Scripts\python.exe -m pip install -r requirements-dev.txt
venv\Scripts\python.exe -m pytest -v
venv\Scripts\python.exe build.py --demo
venv\Scripts\python.exe scripts\check_metrics.py
venv\Scripts\python.exe -m mlflow ui          # open http://localhost:5000
```

**Docker**
```
docker build -t delhi-smog .
docker run --rm delhi-smog                     # trains on demo data
docker compose up --build                      # train + dashboard :8080 + MLflow :5000
```

**GitHub (first-time setup)**
```
git init
git add .
git commit -m "Add MLOps: Docker, MLflow, tests, GitHub Actions CI/CD"
git branch -M main
git remote add origin https://github.com/<your-username>/delhi-smog.git
git push -u origin main
```
Phir repo mein: **Settings > Pages > Source = "GitHub Actions"** (dashboard deploy ke liye). Actions tab mein CI aur CD chalte dikhenge.

## Viva Q&A (short answers)

**1. MLOps kya hai?** ML models ko DevOps practices (automation, versioning, testing, monitoring) ke saath build, deploy aur maintain karna, taaki model notebook se production tak reliable tarike se jaye.

**2. Is project mein MLOps kahan hai?** Training reproducible hai (Docker), har run MLflow mein track hota hai, model + metrics versioned artifacts hain, har push par tests + quality gate chalte hain, aur CI/CD image aur dashboard ko automatically publish karta hai.

**3. CI aur CD mein difference?** CI = har change par automatically build + test (code aur model dono). CD = CI pass hone ke baad automatically deliver/deploy (Docker image GHCR par, dashboard GitHub Pages par).

**4. GitHub Actions kya hai?** GitHub ka built-in automation tool. Workflow YAML file (`.github/workflows/`) mein define hota hai: trigger (`on`), jobs, steps. Runner (ubuntu VM) par chalta hai.

**5. Docker kyun?** "Mere laptop pe chal raha tha" problem khatam: same Python, same libraries, same OS har jagah (laptop, CI, server). `Dockerfile` mein dependencies layer pehle copy hoti hai taaki cache ho.

**6. Docker image vs container?** Image = read-only blueprint (Dockerfile se bana). Container = us image ka running instance.

**7. docker-compose kyun?** Multiple containers (train, dashboard, mlflow) ek command (`docker compose up`) se chalane ke liye.

**8. MLflow kya karta hai?** Experiment tracking: har run ke parameters (n_estimators, learning_rate...), metrics (MAE, R2) aur artifacts (model, metrics.json) save karta hai, UI mein runs compare kar sakte hain. Yahan local `mlruns/` folder use hota hai.

**9. Quality gate kya hai?** Automatic check jo bad model ko aage jaane se rokta hai. `check_metrics.py` fail kare to CI red ho jata hai aur CD chalta hi nahi. Teen conditions: MAE <= 35, R2 >= 0.4, model persistence baseline (kal ka AQI = parso ka AQI) ko beat kare.

**10. Continuous Training?** `ci.yml` mein `schedule: cron` har Monday model ko automatically retrain karta hai aur gate se pass karata hai.

**11. Model versioning kaise?** Har run ka `git_sha` + timestamp `metrics.json` aur MLflow tags mein save hota hai; Docker image `:sha` tag ke saath push hoti hai. Isse pata chalta hai kaunsa model kis code se bana.

**12. Tests mein kya check hota hai?** Data valid hai, **target leakage nahi** (y = AQI 2 din aage, features sirf past se), poora pipeline end-to-end artifacts banata hai, aur quality gate bad model reject karta hai.

**13. Data drift / monitoring?** Abhi implement nahi hai; future work: naye AQI data ka distribution training data se compare karna (Evidently AI) aur drift par retraining trigger karna.

## Honest notes (viva mein bol sakte ho)
- Dashboard static HTML hai, isliye "deployment" = GitHub Pages par publish + Docker image registry par. Live prediction API (FastAPI) future work hai.
- CI mein quality gate **synthetic demo data** par chalta hai (kyunki real Kaggle/FIRMS data repo mein nahi hai). Real data par locally `build.py --firms-key KEY` chalao.
- SHAP / simulator model ko explain karte hain, causation prove nahi karte (README mein bhi likha hai).
