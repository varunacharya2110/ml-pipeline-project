"""
Tests for the serving API and core pipeline logic.
Run with: pytest tests/ -v
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent.parent / "src"))

from api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metadata_returns_model_version():
    response = client.get("/metadata")
    assert response.status_code == 200
    assert "run_id" in response.json()


def test_predict_valid_input():
    payload = {
        "tenure_months": 12,
        "monthly_charges": 85.5,
        "contract_type": "month-to-month",
        "support_calls": 4,
        "tech_support": 0,
        "payment_delay_days": 5.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn_prediction"], bool)
    assert "model_version" in body


def test_predict_rejects_invalid_contract_type():
    payload = {
        "tenure_months": 12,
        "monthly_charges": 85.5,
        "contract_type": "not-a-real-contract",  # invalid
        "support_calls": 4,
        "tech_support": 0,
        "payment_delay_days": 5.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # Pydantic validation error


def test_predict_rejects_negative_tenure():
    payload = {
        "tenure_months": -5,  # invalid: below ge=0
        "monthly_charges": 85.5,
        "contract_type": "one-year",
        "support_calls": 4,
        "tech_support": 0,
        "payment_delay_days": 5.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_high_risk_customer_scores_higher_than_low_risk():
    """Sanity check the model's directionality, not just that it runs."""
    high_risk = {
        "tenure_months": 1, "monthly_charges": 140, "contract_type": "month-to-month",
        "support_calls": 9, "tech_support": 0, "payment_delay_days": 30,
    }
    low_risk = {
        "tenure_months": 60, "monthly_charges": 40, "contract_type": "two-year",
        "support_calls": 0, "tech_support": 1, "payment_delay_days": 0,
    }
    high_resp = client.post("/predict", json=high_risk).json()
    low_resp = client.post("/predict", json=low_risk).json()
    assert high_resp["churn_probability"] > low_resp["churn_probability"]
