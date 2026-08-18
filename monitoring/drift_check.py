"""
Data drift monitoring.

Why this matters (this is the part most candidates skip, and interviewers
love asking about it): a model's accuracy on the day you deploy it tells
you nothing about its accuracy 3 months later if the input distribution
shifts (e.g. a pricing change alters `monthly_charges`, or a new customer
segment changes `tenure_months` patterns). This script compares the
statistical distribution of live prediction inputs against the training
distribution using the Population Stability Index (PSI), a standard
industry metric for drift detection.

PSI interpretation (industry rule of thumb):
  < 0.1  -> no significant drift
  0.1-0.25 -> moderate drift, worth investigating
  > 0.25 -> significant drift, consider retraining
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "support_calls", "payment_delay_days"]


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between a reference (training) distribution
    and a comparison (live) distribution for a single numeric feature."""
    breakpoints = np.linspace(0, 100, bins + 1)
    bucket_edges = np.percentile(expected, breakpoints)
    bucket_edges[0], bucket_edges[-1] = -np.inf, np.inf
    bucket_edges = np.unique(bucket_edges)

    expected_pct = np.histogram(expected, bins=bucket_edges)[0] / len(expected)
    actual_pct = np.histogram(actual, bins=bucket_edges)[0] / len(actual)

    # avoid div-by-zero / log(0)
    expected_pct = np.where(expected_pct == 0, 1e-4, expected_pct)
    actual_pct = np.where(actual_pct == 0, 1e-4, actual_pct)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return round(float(psi), 4)


def load_live_predictions(log_path: Path) -> pd.DataFrame:
    if not log_path.exists() or log_path.stat().st_size == 0:
        raise FileNotFoundError(f"No prediction log at {log_path}. Send some requests to the API first.")
    records = [json.loads(line) for line in open(log_path)]
    df = pd.json_normalize(records)
    df.columns = [c.replace("features.", "") for c in df.columns]
    return df


def run_drift_report(training_data_path: Path = None, prediction_log_path: Path = None) -> dict:
    training_data_path = training_data_path or ROOT / "data" / "raw_churn_data.csv"
    prediction_log_path = prediction_log_path or ROOT / "models" / "prediction_log.jsonl"

    train_df = pd.read_csv(training_data_path)
    live_df = load_live_predictions(prediction_log_path)

    report = {}
    for feature in NUMERIC_FEATURES:
        psi = calculate_psi(train_df[feature].values, live_df[feature].values)
        status = "OK" if psi < 0.1 else ("WARN" if psi < 0.25 else "ALERT")
        report[feature] = {"psi": psi, "status": status}
        logger.info(f"{feature}: PSI={psi} [{status}]")

    max_psi = max(v["psi"] for v in report.values())
    overall_status = "OK" if max_psi < 0.1 else ("WARN" if max_psi < 0.25 else "ALERT")
    report["_overall"] = {"max_psi": max_psi, "status": overall_status}

    if overall_status == "ALERT":
        logger.warning("SIGNIFICANT DRIFT DETECTED — consider retraining the model")

    return report


if __name__ == "__main__":
    report = run_drift_report()
    print(json.dumps(report, indent=2))
