"""
monitor/drift_check.py
----------------------
Data drift monitoring for the Cancer Protein classifier using Evidently AI.

Usage:
    python monitor/drift_check.py \
        --reference data/reference_features.csv \
        --current   data/new_batch.csv \
        --output    reports/drift_report.html

What it does:
    1. Loads reference (training) data and a new prediction batch
    2. Runs Evidently DataDriftPreset + DataQualityPreset
    3. Saves an HTML drift report
    4. Prints a JSON summary to stdout
    5. Exits with code 1 if drift is detected (for CI/alerting integration)

Drift threshold: if >30% of features drift → flag as significant drift.
"""

import argparse
import json
import os
import sys
from datetime import datetime

import pandas as pd

try:
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently.metrics import (ColumnDriftMetric, DatasetDriftMetric,
                                   DatasetMissingValuesSummaryMetric)
    from evidently.report import Report
except ImportError:
    print("Evidently not installed. Run: pip install evidently")
    sys.exit(1)

FEATURES = [
    "degree",
    "betweenness",
    "closeness",
    "eigenvector",
    "clustering_coef",
    "cancer_neighbour_ratio",
    "protein_length",
]

DRIFT_THRESHOLD = 0.30  # fraction of features drifting → alert


def load_data(path: str) -> pd.DataFrame:
    """Load CSV or Parquet, keep only feature columns."""
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    return df[FEATURES]


def run_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_path: str,
) -> dict:
    """
    Run Evidently drift analysis and return a JSON-serialisable summary dict.
    Saves an HTML report to output_path.
    """
    report = Report(
        metrics=[
            DatasetDriftMetric(),
            DatasetMissingValuesSummaryMetric(),
            DataDriftPreset(),
            DataQualityPreset(),
        ]
        + [ColumnDriftMetric(column_name=f) for f in FEATURES],
    )

    report.run(reference_data=reference, current_data=current)

    # Save HTML report
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    report.save_html(output_path)
    print(f"📊  Drift report saved → {output_path}")

    # Extract summary from Evidently's result dict
    result = report.as_dict()
    metrics_list = result.get("metrics", [])

    summary = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "reference_rows": len(reference),
        "current_rows": len(current),
        "features_checked": FEATURES,
        "per_feature": {},
        "dataset_drift_detected": False,
        "drifted_feature_count": 0,
        "drift_fraction": 0.0,
        "alert": False,
    }

    for m in metrics_list:
        metric_id = m.get("metric", "")

        # Dataset-level drift
        if "DatasetDriftMetric" in metric_id:
            res = m.get("result", {})
            summary["dataset_drift_detected"] = res.get("dataset_drift", False)
            summary["drifted_feature_count"] = res.get("number_of_drifted_columns", 0)
            summary["drift_fraction"] = res.get("share_of_drifted_columns", 0.0)

        # Per-feature drift
        if "ColumnDriftMetric" in metric_id:
            col = m.get("result", {}).get("column_name", "?")
            drift = m.get("result", {}).get("drift_detected", False)
            score = m.get("result", {}).get("drift_score", None)
            summary["per_feature"][col] = {
                "drift_detected": drift,
                "drift_score": round(score, 4) if score is not None else None,
            }

    summary["alert"] = summary["drift_fraction"] > DRIFT_THRESHOLD

    return summary


def print_summary(summary: dict):
    """Pretty-print drift summary to stdout."""
    print("\n" + "=" * 60)
    print("CANCER PROTEIN CLASSIFIER — DATA DRIFT REPORT")
    print("=" * 60)
    print(f"Timestamp     : {summary['timestamp']}")
    print(f"Reference rows: {summary['reference_rows']:,}")
    print(f"Current rows  : {summary['current_rows']:,}")
    print(
        f"Dataset drift : {'⚠️  YES' if summary['dataset_drift_detected'] else '✅  NO'}"
    )
    print(
        f"Drifted feats : {summary['drifted_feature_count']} / "
        f"{len(summary['features_checked'])} "
        f"({summary['drift_fraction']:.0%})"
    )
    print()
    print("Per-feature results:")
    for feat, info in summary["per_feature"].items():
        icon = "⚠️ " if info["drift_detected"] else "  "
        score = (
            f"{info['drift_score']:.4f}" if info["drift_score"] is not None else "N/A"
        )
        print(f"  {icon} {feat:<30} drift_score={score}")
    print()
    if summary["alert"]:
        print(
            f"🚨  ALERT: drift fraction {summary['drift_fraction']:.0%} exceeds "
            f"threshold {DRIFT_THRESHOLD:.0%}. Consider retraining."
        )
    else:
        print(f"✅  No significant drift detected (threshold: {DRIFT_THRESHOLD:.0%}).")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evidently drift monitoring for Cancer Protein classifier"
    )
    parser.add_argument(
        "--reference",
        required=True,
        help="Path to reference (training) feature CSV/Parquet",
    )
    parser.add_argument(
        "--current", required=True, help="Path to new prediction batch CSV/Parquet"
    )
    parser.add_argument(
        "--output",
        default="reports/drift_report.html",
        help="Where to save the HTML report (default: reports/drift_report.html)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional: also save summary as JSON to this path",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 1 if significant drift detected (useful in CI)",
    )
    args = parser.parse_args()

    print(f"Loading reference data from: {args.reference}")
    reference = load_data(args.reference)

    print(f"Loading current batch from:  {args.current}")
    current = load_data(args.current)

    summary = run_drift_report(reference, current, args.output)
    print_summary(summary)

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"📄  JSON summary saved → {args.json_out}")

    if args.fail_on_drift and summary["alert"]:
        print("Exiting with code 1 (drift alert + --fail-on-drift set)")
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
