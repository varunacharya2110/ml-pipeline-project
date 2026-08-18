"""
Model serving API.

Design notes for the interview:
  - Loads the model+preprocessor ONCE at startup, not per-request (latency).
  - Uses Pydantic for request validation — bad input never reaches the model.
  - /health and /metadata exist because in real deployments, orchestrators
    (k8s, load balancers) poll /health, and on-call engineers need /metadata
    to know exactly which model version is live during an incident.
  - Logs every prediction's input distribution — this is what feeds the
    drift monitor in monitoring/drift_check.py.
"""
import sys
import json
import logging
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).parent.parent / "src"))
sys.path.append(str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
PREDICTION_LOG = MODELS_DIR / "prediction_log.jsonl"

app = FastAPI(title="Churn Prediction API", version="1.0.0")

STATIC_DIR = ROOT / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    raise HTTPException(status_code=404, detail="Dashboard not built yet")

# --- Load model artifacts once at startup ---
model = None
preprocessor = None
metadata = {}


@app.on_event("startup")
def load_model():
    global model, preprocessor, metadata
    model_path = MODELS_DIR / "model_production.joblib"
    preprocessor_path = MODELS_DIR / "preprocessor_production.joblib"
    metadata_path = MODELS_DIR / "production_metadata.json"

    if not model_path.exists():
        raise RuntimeError("No production model found. Run `python src/train.py` first.")

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    logger.info(f"Loaded model version: {metadata.get('run_id', 'unknown')}")


class CustomerFeatures(BaseModel):
    tenure_months: int = Field(..., ge=0, le=200)
    monthly_charges: float = Field(..., ge=0, le=1000)
    contract_type: str = Field(..., pattern="^(month-to-month|one-year|two-year)$")
    support_calls: int = Field(..., ge=0, le=100)
    tech_support: int = Field(..., ge=0, le=1)
    payment_delay_days: float = Field(..., ge=0, le=365)

    class Config:
        json_schema_extra = {
            "example": {
                "tenure_months": 12,
                "monthly_charges": 85.5,
                "contract_type": "month-to-month",
                "support_calls": 4,
                "tech_support": 0,
                "payment_delay_days": 5.0,
            }
        }


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: bool
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/metadata")
def get_metadata():
    if not metadata:
        raise HTTPException(status_code=503, detail="Model metadata not loaded")
    return metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([features.model_dump()])
    X = preprocessor.transform(df)
    proba = float(model.predict_proba(X)[0, 1])
    prediction = proba >= 0.5

    _log_prediction(features.model_dump(), proba, prediction)

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_prediction=prediction,
        model_version=metadata.get("run_id", "unknown"),
    )


@app.get("/predictions/recent")
def recent_predictions(limit: int = 10):
    """Last N predictions served, most recent first — powers the dashboard's live feed."""
    if not PREDICTION_LOG.exists():
        return {"predictions": []}
    lines = PREDICTION_LOG.read_text().strip().splitlines()
    records = [json.loads(line) for line in lines[-limit:]]
    records.reverse()
    return {"predictions": records}


@app.get("/drift")
def drift_report():
    """On-demand drift check comparing live prediction inputs to training data.
    Reuses the exact same PSI logic as monitoring/drift_check.py — no duplicated code."""
    try:
        from monitoring.drift_check import run_drift_report
        report = run_drift_report()
        return report
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


def _log_prediction(features: dict, proba: float, prediction: bool) -> None:
    """Every prediction's inputs get logged — this feed is what the drift
    monitor reads to compare live traffic against training data."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": features,
        "churn_probability": proba,
        "prediction": prediction,
    }
    with open(PREDICTION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
