"""
Training pipeline with experiment tracking.

This is the piece that differentiates a "notebook project" from a
production ML project:
  1. Every run is tracked (params, metrics, artifacts) — no more
     "which notebook cell produced the model that's in prod?"
  2. The model AND the preprocessor are versioned together, because a
     model is useless without the exact transform it was trained on.
  3. Metrics are checked against a threshold before the model is
     promoted — bad models don't get deployed silently.
"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from data_ingestion import load_raw_data
from feature_engineering import fit_transform, save_preprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
MIN_ACCEPTABLE_F1 = 0.60  # gate: models below this are not promoted

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("mlflow not installed — falling back to local JSON run logging. "
                    "Run `pip install mlflow` for full experiment tracking.")


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }


def log_run_locally(params: dict, metrics: dict, run_id: str) -> None:
    """Fallback tracking when MLflow isn't available — still versioned, still auditable."""
    log_path = MODELS_DIR / "run_history.jsonl"
    entry = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "metrics": metrics,
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def train(n_estimators: int = 200, max_depth: int = 10, test_size: float = 0.2, random_state: int = 42):
    MODELS_DIR.mkdir(exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # 1. Ingest
    df = load_raw_data(ROOT / "data" / "raw_churn_data.csv")

    # 2. Split BEFORE feature engineering to avoid leakage
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df["churned"])

    # 3. Feature engineering — fit only on train
    X_train, y_train, preprocessor = fit_transform(train_df)
    X_test, y_test, _ = fit_transform(test_df, preprocessor)

    params = {"n_estimators": n_estimators, "max_depth": max_depth, "random_state": random_state}

    if MLFLOW_AVAILABLE:
        mlflow.set_experiment("churn_prediction")
        with mlflow.start_run(run_name=run_id):
            model = RandomForestClassifier(**params)
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, "model")
            logger.info(f"Logged run to MLflow: {metrics}")
    else:
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        log_run_locally(params, metrics, run_id)

    logger.info(f"Run {run_id} metrics: {metrics}")

    # 4. Promotion gate — don't ship a model that regressed
    if metrics["f1"] < MIN_ACCEPTABLE_F1:
        logger.error(f"F1 {metrics['f1']} below threshold {MIN_ACCEPTABLE_F1} — NOT promoting to production")
        return model, preprocessor, metrics, run_id, False

    # 5. Version and save — model + preprocessor as a matched pair
    version_dir = MODELS_DIR / run_id
    version_dir.mkdir(exist_ok=True)
    joblib.dump(model, version_dir / "model.joblib")
    save_preprocessor(preprocessor, version_dir / "preprocessor.joblib")
    with open(version_dir / "metrics.json", "w") as f:
        json.dump({"params": params, "metrics": metrics}, f, indent=2)

    # 6. Promote: update the "production" symlink-equivalent (a pointer file)
    joblib.dump(model, MODELS_DIR / "model_production.joblib")
    save_preprocessor(preprocessor, MODELS_DIR / "preprocessor_production.joblib")
    with open(MODELS_DIR / "production_metadata.json", "w") as f:
        json.dump({"run_id": run_id, "params": params, "metrics": metrics}, f, indent=2)

    logger.info(f"Model promoted to production: {version_dir}")
    return model, preprocessor, metrics, run_id, True


if __name__ == "__main__":
    train()
