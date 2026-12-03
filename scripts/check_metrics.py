"""CI quality gate: fail the pipeline if the freshly trained model is not good enough.

Usage: python scripts/check_metrics.py [--metrics models/metrics.json] [--max-mae 35] [--min-r2 0.4]
Exit code 0 = model accepted, 1 = model rejected (the GitHub Actions job turns red).
"""
import argparse, json, sys
from pathlib import Path


def check(metrics, max_mae=35.0, min_r2=0.4):
    """Return a list of failure messages (empty list = model passes the gate)."""
    fails = []
    if metrics["mae"] > max_mae:
        fails.append(f"MAE {metrics['mae']} > allowed {max_mae}")
    if metrics["r2"] < min_r2:
        fails.append(f"R2 {metrics['r2']} < required {min_r2}")
    if metrics["mae"] >= metrics["mae_persistence"]:
        fails.append(f"model (MAE {metrics['mae']}) does not beat the persistence baseline (MAE {metrics['mae_persistence']})")
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="models/metrics.json")
    ap.add_argument("--max-mae", type=float, default=35.0)
    ap.add_argument("--min-r2", type=float, default=0.4)
    a = ap.parse_args(argv)
    m = json.loads(Path(a.metrics).read_text(encoding="utf-8"))
    fails = check(m, a.max_mae, a.min_r2)
    print(f"MAE={m['mae']}  R2={m['r2']}  persistence MAE={m['mae_persistence']}  (synthetic={m['synthetic']})")
    if fails:
        print("QUALITY GATE FAILED:"); [print(" -", f) for f in fails]; return 1
    print("QUALITY GATE PASSED"); return 0


if __name__ == "__main__":
    sys.exit(main())
