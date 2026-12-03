"""Unit + integration tests, run by CI on every push / pull request.  Run locally: pytest"""
import json
from pathlib import Path

import joblib
import numpy as np

import build
from scripts.check_metrics import check


def test_demo_data_is_valid():
    aqi, fr, w = build.demo()
    assert len(aqi) == len(w) == 1827                      # 2016-01-01 .. 2020-12-31
    assert aqi.aqi.between(30, 500).all()                  # AQI clipped to a sane range
    assert {"date", "latitude", "longitude"} <= set(fr.columns)


def test_features_have_no_target_leakage():
    df = build.features(*build.demo())
    assert set(build.FEATS) <= set(df.columns)
    # target is AQI two days AHEAD; lag features look only at the past
    assert df.y.iloc[:-2].equals(df.aqi.shift(-2).iloc[:-2])
    assert df.fire_l1.iloc[5] == df.fire.iloc[4]
    assert df.nw.between(0, 1).all()


def test_pipeline_end_to_end(tmp_path):
    """Runs the real build.py (demo data) and checks every artifact it must produce."""
    data, metrics, model = build.main(["--demo", "--no-mlflow", "--out-dir", str(tmp_path / "dash"), "--model-dir", str(tmp_path / "models")])
    for f in ("index.html", "site.html"):
        html = (tmp_path / "dash" / f).read_text(encoding="utf-8")
        assert "__DATA__" not in html                      # template placeholder was replaced
    saved = json.loads((tmp_path / "models" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["synthetic"] is True and saved["n_test"] > 300
    reloaded = joblib.load(tmp_path / "models" / "model.joblib")
    X = build.features(*build.demo()).dropna(subset=build.FEATS)[build.FEATS].tail(5)
    assert reloaded.predict(X).shape == (5,)
    assert check(saved) == []                              # demo model must pass the quality gate


def test_quality_gate_rejects_bad_model():
    bad = dict(mae=60.0, r2=0.1, mae_persistence=40.0)
    assert len(check(bad)) == 3                            # too high MAE, low R2, worse than baseline
    assert check(dict(mae=15.0, r2=0.7, mae_persistence=22.0)) == []
