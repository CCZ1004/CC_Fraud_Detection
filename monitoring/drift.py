"""
monitoring/drift.py
-------------------
Runs Evidently data drift detection on a rolling window of incoming
predictions vs the reference training data.

Runs every N seconds in the background, saves an HTML report, and
optionally pushes drift score back to Prometheus as a custom metric.

Usage:
  python monitoring/drift.py
"""

import os
import time
import json
import requests
import pandas as pd
from datetime import datetime
from evidently import Report
from evidently.presets import DataDriftPreset
from prometheus_client import Gauge, start_http_server

# ── Config ─────────────────────────────────────────────────────────────────────
REFERENCE_PATH    = "data/reference.csv"
PREDICTIONS_PATH  = "data/current.csv"       # traffic.py writes here (see below)
REPORTS_DIR       = "data/drift_reports"
API_URL           = "http://localhost:8000/predict"

CHECK_INTERVAL    = 60       # run drift check every 60 seconds
MIN_ROWS_REQUIRED = 100      # need at least this many predictions before checking
DRIFT_PORT        = 8001     # Prometheus port for drift metrics

FEATURE_COLS = [
    "amt", "hour", "dayofweek", "month", "age", "distance",
    "city_pop", "unix_time", "lat", "long", "merch_lat", "merch_long",
    "category_enc", "gender_enc", "state_enc",
]

os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Prometheus drift metrics ───────────────────────────────────────────────────
DRIFT_SCORE = Gauge(
    "data_drift_score",
    "Overall data drift score from Evidently (0=no drift, 1=full drift)"
)

DRIFTED_FEATURES = Gauge(
    "drifted_features_count",
    "Number of features detected as drifted"
)

DRIFT_DETECTED = Gauge(
    "drift_detected",
    "1 if drift is detected, 0 otherwise"
)


def load_reference():
    print(f"Loading reference data from {REFERENCE_PATH}...")
    df = pd.read_csv(REFERENCE_PATH)
    # Keep only feature columns
    cols = [c for c in FEATURE_COLS if c in df.columns]
    return df[cols]


def load_current():
    """Load the rolling window of recent predictions."""
    if not os.path.exists(PREDICTIONS_PATH):
        return pd.DataFrame(columns=FEATURE_COLS)
    return pd.read_csv(PREDICTIONS_PATH)


def run_drift_report(reference_df, current_df):
    """Run Evidently drift report and return results dict."""
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df, current_data=current_df)

    # Save HTML report
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(REPORTS_DIR, f"drift_{ts}.html")
    report.save_html(report_path)
    print(f"  Report saved → {report_path}")

    # Extract metrics from JSON
    report_dict = report.as_dict()
    metrics = report_dict.get("metrics", [])

    drift_detected    = False
    drift_score       = 0.0
    n_drifted         = 0
    n_features        = 0
    per_feature_drift = {}

    for m in metrics:
        result = m.get("result", {})

        # Dataset-level drift
        if "dataset_drift" in result:
            drift_detected = result["dataset_drift"]
            n_drifted      = result.get("number_of_drifted_columns", 0)
            n_features     = result.get("number_of_columns", len(FEATURE_COLS))
            drift_score    = n_drifted / n_features if n_features > 0 else 0.0

        # Per-feature drift
        if "drift_by_columns" in result:
            for feat, info in result["drift_by_columns"].items():
                per_feature_drift[feat] = {
                    "drifted":     info.get("drift_detected", False),
                    "drift_score": info.get("drift_score", 0.0),
                    "stattest":    info.get("stattest_name", ""),
                }

    return {
        "drift_detected":     drift_detected,
        "drift_score":        drift_score,
        "n_drifted_features": n_drifted,
        "n_features":         n_features,
        "per_feature":        per_feature_drift,
        "report_path":        report_path,
    }


def print_summary(result):
    print(f"\n  Drift Detected:    {'YES ⚠️' if result['drift_detected'] else 'NO ✅'}")
    print(f"  Drift Score:       {result['drift_score']:.4f}")
    print(f"  Drifted Features:  {result['n_drifted_features']} / {result['n_features']}")

    if result["per_feature"]:
        print("\n  Per-feature breakdown:")
        for feat, info in result["per_feature"].items():
            status = "DRIFT" if info["drifted"] else "ok   "
            print(f"    {feat:20s}  {status}  score={info['drift_score']:.4f}  ({info['stattest']})")


def update_prometheus(result):
    DRIFT_SCORE.set(result["drift_score"])
    DRIFTED_FEATURES.set(result["n_drifted_features"])
    DRIFT_DETECTED.set(1 if result["drift_detected"] else 0)


def main():
    print("Starting Evidently drift monitor...")
    print(f"  Check interval:  {CHECK_INTERVAL}s")
    print(f"  Min rows needed: {MIN_ROWS_REQUIRED}")
    print(f"  Drift metrics exposed on port {DRIFT_PORT}\n")

    # Start Prometheus server for drift metrics
    start_http_server(DRIFT_PORT)
    print(f"Drift metrics available at http://localhost:{DRIFT_PORT}/metrics\n")

    reference_df = load_reference()
    print(f"Reference data loaded: {len(reference_df):,} rows\n")

    while True:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Running drift check...")

        current_df = load_current()

        if len(current_df) < MIN_ROWS_REQUIRED:
            print(f"  Not enough data yet ({len(current_df)}/{MIN_ROWS_REQUIRED} rows). Waiting...\n")
            time.sleep(CHECK_INTERVAL)
            continue

        # Align columns
        ref_cols = [c for c in FEATURE_COLS if c in reference_df.columns]
        cur_cols = [c for c in FEATURE_COLS if c in current_df.columns]
        common   = [c for c in ref_cols if c in cur_cols]

        try:
            result = run_drift_report(reference_df[common], current_df[common])
            print_summary(result)
            update_prometheus(result)
        except Exception as e:
            print(f"  ERROR during drift check: {e}")

        print()
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()