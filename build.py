"""Usage:
  python build.py --demo                      (synthetic data, instant preview)
  python build.py --firms-key YOUR_MAP_KEY    (real data; needs data/raw/city_day.csv)
Output: dashboard/index.html  (double-click to open)

MLOps additions:
  models/model.joblib    trained model artifact
  models/metrics.json    metrics used by the CI quality gate (scripts/check_metrics.py)
  mlruns/                MLflow experiment tracking (params, metrics, artifacts) - skipped if mlflow missing
  --no-mlflow            disable MLflow logging;  --out-dir / --model-dir change output folders
"""
import argparse, json, os, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("data/raw"); OUT = Path("dashboard")
RAW.mkdir(parents=True, exist_ok=True)
EXPERIMENT = "delhi-smog-aqi-forecast"
BBOX = (73.8, 28.4, 77.6, 32.5)  # W,S,E,N = Punjab + Haryana
FIRE = ["fire", "fire_l1", "fire_l2", "fire_l3", "fire_x_nw"]
WX = ["nw", "wind_speed_10m_max", "temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum"]
FEATS = FIRE + WX + ["aqi", "doy"]
GROUPS = {"Stubble fires": FIRE, "Weather & wind": WX, "Yesterday's AQI (persistence)": ["aqi"], "Seasonality": ["doy"]}

def fetch_firms(key):
    for y in range(2016, 2021):
        f = RAW / f"firms_{y}.csv"
        if f.exists(): continue
        parts = []
        for d in pd.date_range(f"{y}-10-01", f"{y}-11-30", freq="10D"):
            u = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_SNPP_SP/{','.join(map(str, BBOX))}/10/{d:%Y-%m-%d}"
            parts.append(pd.read_csv(u)); time.sleep(.5)
        pd.concat(parts).drop_duplicates().to_csv(f, index=False); print("saved", f)

def weather():
    import requests
    f = RAW / "weather.csv"
    if not f.exists():
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=90, params=dict(
            latitude=28.61, longitude=77.21, start_date="2016-01-01", end_date="2020-12-31", timezone="Asia/Kolkata",
            daily="temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_max,wind_direction_10m_dominant,precipitation_sum"))
        pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"}).to_csv(f, index=False)
    return pd.read_csv(f, parse_dates=["date"])

def real():
    a = pd.read_csv(RAW / "city_day.csv", parse_dates=["Date"])
    a = a[a.City == "Delhi"][["Date", "AQI"]].rename(columns={"Date": "date", "AQI": "aqi"})
    fr = pd.concat([pd.read_csv(p) for p in RAW.glob("firms_*.csv")])
    fr["date"] = pd.to_datetime(fr.acq_date)
    return a, fr[["date", "latitude", "longitude"]]

def demo():
    rng = np.random.default_rng(1); d = pd.date_range("2016-01-01", "2020-12-31"); n = len(d); doy = d.dayofyear.values
    cnt = (np.exp(-((doy - 312) / 18) ** 2) * rng.uniform(300, 1500, n) * rng.uniform(.3, 1, n) + rng.integers(0, 8, n)).astype(int)
    fr = pd.DataFrame({"date": d.repeat(cnt)}); m = len(fr)
    fr["latitude"] = rng.uniform(29.4, 32.2, m); fr["longitude"] = rng.uniform(74, 77.2, m)
    w = pd.DataFrame({"date": d, "temperature_2m_mean": 25 - 12 * np.cos((doy - 20) / 365 * 2 * np.pi) + rng.normal(0, 2, n),
        "relative_humidity_2m_mean": rng.uniform(35, 90, n), "wind_speed_10m_max": rng.uniform(6, 28, n),
        "wind_direction_10m_dominant": rng.uniform(200, 360, n), "precipitation_sum": rng.exponential(1, n) * (rng.random(n) < .12)})
    fc = pd.Series(cnt, index=d); eff = (fc.shift(1).fillna(0) * .6 + fc.shift(2).fillna(0) * .4).values
    nw = np.clip(np.cos(np.radians(w.wind_direction_10m_dominant.values - 315)), 0, 1)
    aqi = 90 + (1 - np.cos((doy - 20) / 365 * 2 * np.pi)) * 45 + eff * (.08 + .1 * nw) * (1 - w.wind_speed_10m_max.values / 45) + rng.normal(0, 18, n)
    return pd.DataFrame({"date": d, "aqi": np.clip(aqi, 30, 500)}), fr, w

def features(aqi, fr, w):
    fc = fr.groupby("date").size().rename("fire")
    df = aqi.merge(w, on="date").merge(fc, on="date", how="left").fillna({"fire": 0}).sort_values("date").set_index("date")
    df["aqi"] = df.aqi.interpolate(limit=3)
    for k in (1, 2, 3): df[f"fire_l{k}"] = df.fire.shift(k)
    df["nw"] = np.clip(np.cos(np.radians(df.wind_direction_10m_dominant - 315)), 0, 1)  # wind blowing from NW toward Delhi
    df["fire_x_nw"] = df.fire_l1 * df.nw
    df["doy"] = df.index.dayofyear
    df["y"] = df.aqi.shift(-2)  # target: AQI two days ahead
    return df

def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return os.getenv("GITHUB_SHA", "unknown")[:7]

def save_artifacts(model, metrics, model_dir):
    """Persist model + metrics so CI/CD can version, gate and ship them."""
    import joblib
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

def log_mlflow(params, metrics, model_dir):
    """Experiment tracking. Never breaks the pipeline if mlflow is absent."""
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed -> skipping experiment tracking"); return
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{'demo' if metrics['synthetic'] else 'real'}-{metrics['git_sha']}"):
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        mlflow.set_tags({"git_sha": metrics["git_sha"], "synthetic": str(metrics["synthetic"]), "model_type": metrics["model_type"]})
        mlflow.log_artifact(str(model_dir / "metrics.json")); mlflow.log_artifact(str(model_dir / "model.joblib"))
        print("MLflow run logged ->", mlflow.get_tracking_uri())

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); ap.add_argument("--firms-key")
    ap.add_argument("--no-mlflow", action="store_true"); ap.add_argument("--out-dir", default="dashboard"); ap.add_argument("--model-dir", default="models")
    a = ap.parse_args(argv); OUT = Path(a.out_dir); OUT.mkdir(parents=True, exist_ok=True)
    if a.demo: aqi, fr, w = demo()
    else:
        if a.firms_key: fetch_firms(a.firms_key)
        aqi, fr = real(); w = weather()
    df = features(aqi, fr, w)
    d = df.dropna(subset=FEATS + ["y"]); tr, te = d[d.index.year != 2019], d[d.index.year == 2019]
    try:
        import xgboost as xgb, shap
        model = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=.04, subsample=.8, colsample_bytree=.8)
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        shap = None; model = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=.05)
    model.fit(tr[FEATS], tr.y); p = model.predict(te[FEATS])
    mae = float(np.abs(p - te.y).mean()); r2 = float(1 - ((p - te.y) ** 2).sum() / ((te.y - te.y.mean()) ** 2).sum())
    from sklearn.base import clone
    nf = [f for f in FEATS if f not in FIRE]; m2 = clone(model).fit(tr[nf], tr.y)
    mae_nf = float(np.abs(m2.predict(te[nf]) - te.y).mean()); mae_pers = float(np.abs(te.aqi - te.y).mean())
    msk = df.index.month.isin([10, 11])
    lagc = [round(float(df.fire.shift(k)[msk].corr(df.aqi[msk])), 2) for k in range(8)]
    df["pred"] = pd.Series(model.predict(d[FEATS]), index=d.index).shift(2, freq="D").reindex(df.index)
    ss = d[((d.index.month == 10) & (d.index.day >= 15)) | (d.index.month == 11)]
    if shap: sv = np.abs(shap.TreeExplainer(model).shap_values(ss[FEATS])).mean(0)
    else:
        from sklearn.inspection import permutation_importance
        sv = np.clip(permutation_importance(model, ss[FEATS], ss.y, n_repeats=5, random_state=0).importances_mean, 0, None)
    imp = dict(zip(FEATS, map(float, sv))); tot = sum(imp.values()) or 1
    grp = {g: round(sum(imp[f] for f in fs) / tot * 100, 1) for g, fs in GROUPS.items()}
    cf = []
    for r in (0, .25, .5, .75, 1):
        X = ss[FEATS].copy(); X[FIRE] = X[FIRE] * (1 - r); cf.append([r, round(float(model.predict(X).mean()), 1)])
    s = df[df.index.month.isin([9, 10, 11, 12])]; n = lambda v: None if pd.isna(v) else round(float(v), 1)
    series = [[t.strftime("%Y-%m-%d"), n(r.aqi), int(r.fire), n(r.pred), n(r.wind_speed_10m_max) or 0, int(r.wind_direction_10m_dominant) if not pd.isna(r.wind_direction_10m_dominant) else 0] for t, r in s.iterrows()]
    pts = {}
    for t, g in fr[fr.date.isin(s.index)].groupby("date"):
        pts[t.strftime("%Y-%m-%d")] = g.sample(min(len(g), 80), random_state=0)[["latitude", "longitude"]].round(2).values.tolist()
    sc = ss.sample(min(len(ss), 350), random_state=0)
    data = dict(synthetic=a.demo, series=series, points=pts, mae=round(mae, 1), r2=round(r2, 2), groups=grp,
                importance={k: round(v / tot * 100, 1) for k, v in sorted(imp.items(), key=lambda x: -x[1])},
                cf=cf, mae_nf=round(mae_nf, 1), mae_pers=round(mae_pers, 1), lagc=lagc, scatter=[[float(x), float(y)] for x, y in zip(sc.fire_l1, sc.y)])
    html = Path("dashboard_template.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(data))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    if Path("site_template.html").exists(): (OUT / "site.html").write_text(Path("site_template.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(data)), encoding="utf-8")
    print(f"MAE={mae:.1f} R2={r2:.2f} fire-share={grp['Stubble fires']}% -> {OUT}/index.html")

    # ---- MLOps: version the model + metrics, then track the run ----
    metrics = dict(mae=round(mae, 2), r2=round(r2, 3), mae_no_fire=round(mae_nf, 2), mae_persistence=round(mae_pers, 2),
                   fire_share_pct=grp["Stubble fires"], n_train=int(len(tr)), n_test=int(len(te)),
                   synthetic=bool(a.demo), model_type=type(model).__name__, git_sha=git_sha(),
                   trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    model_dir = Path(a.model_dir); save_artifacts(model, metrics, model_dir)
    print(f"model + metrics saved -> {model_dir}/")
    if not a.no_mlflow:
        log_mlflow(dict(model.get_params(), features=",".join(FEATS), test_year=2019, horizon_days=2), metrics, model_dir)
    return data, metrics, model

if __name__ == "__main__":
    main()
