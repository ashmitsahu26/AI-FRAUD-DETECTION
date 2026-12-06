"""
Automated unit and integration test suite for the AI Financial Fraud Detection System FastAPI application.
Uses pytest and FastAPI TestClient.
"""

import sys
import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Ensure project root is on sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.main import app, determine_risk_level

# Initialize TestClient within lifespan context
client = TestClient(app)


# -----------------------------------------------------------------------------
# Test Fixtures & Synthetic Payloads (Non-sensitive synthetic data)
# -----------------------------------------------------------------------------
@pytest.fixture
def valid_legitimate_payload():
    """Synthetic baseline transaction representing typical legitimate behavior."""
    payload = {"Time": 5000.0, "Amount": 45.50}
    for i in range(1, 29):
        payload[f"V{i}"] = 0.0
    return payload


@pytest.fixture
def valid_fraud_payload():
    """Synthetic high-risk transaction profile with anomalous PCA deviations."""
    payload = {"Time": 12000.0, "Amount": 2.50}
    for i in range(1, 29):
        payload[f"V{i}"] = 0.0
    # Inject strong fraud signals identified in Phase 5 SHAP analysis
    payload["V14"] = -5.0
    payload["V4"] = 4.5
    payload["V12"] = -3.5
    payload["V10"] = -3.0
    payload["V11"] = 3.5
    return payload


# -----------------------------------------------------------------------------
# 1. Root Endpoint Tests
# -----------------------------------------------------------------------------
def test_root_endpoint():
    """Verify that GET / returns the correct service identification payload."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["application"] == "AI Financial Fraud Detection System"
    assert data["status"] == "running"
    assert data["version"] == "1.0"


# -----------------------------------------------------------------------------
# 2. Health Endpoint Tests
# -----------------------------------------------------------------------------
def test_health_endpoint():
    """Verify that GET /health confirms model, preprocessor, and SHAP readiness."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["preprocessor_loaded"] is True
    assert data["shap_available"] is True


# -----------------------------------------------------------------------------
# 3. Prediction Endpoint - Valid Input Tests
# -----------------------------------------------------------------------------
def test_predict_valid_legitimate(valid_legitimate_payload):
    """Verify inference and SHAP explainability on a valid baseline transaction."""
    response = client.post("/predict", json=valid_legitimate_payload)
    assert response.status_code == 200
    data = response.json()

    # Core response structure
    assert "prediction" in data
    assert "fraud_probability" in data
    assert "threshold" in data
    assert "risk_level" in data
    assert "explanation" in data

    # Value constraints
    assert data["prediction"] in ["Fraud", "Legitimate"]
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["threshold"] == 0.85
    assert data["risk_level"] in ["Low", "Medium", "High"]

    # Explainability payload
    exp = data["explanation"]
    assert "top_risk_factors" in exp
    assert "top_protective_factors" in exp
    assert isinstance(exp["top_risk_factors"], list)
    assert isinstance(exp["top_protective_factors"], list)

    # Factor attributes
    for factor in exp["top_risk_factors"]:
        assert "feature" in factor
        assert "shap_value" in factor
        assert factor["direction"] == "increases_risk"

    for factor in exp["top_protective_factors"]:
        assert "feature" in factor
        assert "shap_value" in factor
        assert factor["direction"] == "decreases_risk"


def test_predict_valid_fraud(valid_fraud_payload):
    """Verify inference and SHAP explainability on a synthetic high-risk transaction."""
    response = client.post("/predict", json=valid_fraud_payload)
    assert response.status_code == 200
    data = response.json()

    assert data["prediction"] == "Fraud"
    assert data["fraud_probability"] >= 0.85
    assert data["risk_level"] == "High"
    assert data["threshold"] == 0.85

    # V14 should appear as a prominent risk factor
    risk_features = [f["feature"] for f in data["explanation"]["top_risk_factors"]]
    assert "V14" in risk_features


# -----------------------------------------------------------------------------
# 4. Prediction Endpoint - Schema Validation & Error Handling Tests
# -----------------------------------------------------------------------------
def test_predict_negative_amount(valid_legitimate_payload):
    """Verify that negative transaction amounts trigger a 422 validation error."""
    invalid_payload = valid_legitimate_payload.copy()
    invalid_payload["Amount"] = -25.0
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_missing_required_fields(valid_legitimate_payload):
    """Verify that omitting required features triggers a 422 error."""
    invalid_payload = valid_legitimate_payload.copy()
    del invalid_payload["V14"]
    del invalid_payload["Time"]
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_incorrect_data_types(valid_legitimate_payload):
    """Verify that non-numeric data types trigger a 422 validation error."""
    invalid_payload = valid_legitimate_payload.copy()
    invalid_payload["Amount"] = "twenty_five_dollars"
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_unexpected_extra_fields(valid_legitimate_payload):
    """Verify that unrecognized extra fields trigger a 422 error under extra='forbid'."""
    invalid_payload = valid_legitimate_payload.copy()
    invalid_payload["user_account_id"] = "ACC-998811"
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


# -----------------------------------------------------------------------------
# 5. Risk Stratification Logic Unit Tests
# -----------------------------------------------------------------------------
def test_determine_risk_level():
    """Verify operational risk tier assignment rules."""
    assert determine_risk_level(0.0) == "Low"
    assert determine_risk_level(0.299) == "Low"
    assert determine_risk_level(0.30) == "Medium"
    assert determine_risk_level(0.50) == "Medium"
    assert determine_risk_level(0.8499) == "Medium"
    assert determine_risk_level(0.85) == "High"
    assert determine_risk_level(0.999) == "High"


# -----------------------------------------------------------------------------
# 6. Edge Case & Stress Tests
# -----------------------------------------------------------------------------
def test_predict_zero_amount(valid_legitimate_payload):
    """Verify that zero transaction amount ($0.00) is accepted by schema."""
    payload = valid_legitimate_payload.copy()
    payload["Amount"] = 0.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_predict_small_and_large_amounts(valid_legitimate_payload):
    """Verify that extreme but valid monetary amounts are handled safely."""
    # Small micro-transaction ($0.01)
    payload_small = valid_legitimate_payload.copy()
    payload_small["Amount"] = 0.01
    resp_small = client.post("/predict", json=payload_small)
    assert resp_small.status_code == 200

    # Large transaction ($150,000.00)
    payload_large = valid_legitimate_payload.copy()
    payload_large["Amount"] = 150000.0
    resp_large = client.post("/predict", json=payload_large)
    assert resp_large.status_code == 200


def test_predict_time_boundary_values(valid_legitimate_payload):
    """Verify boundary timestamps: Time = 0.0s (start) and Time = 172800.0s (48 hours)."""
    payload_t0 = valid_legitimate_payload.copy()
    payload_t0["Time"] = 0.0
    resp_t0 = client.post("/predict", json=payload_t0)
    assert resp_t0.status_code == 200

    payload_tmax = valid_legitimate_payload.copy()
    payload_tmax["Time"] = 172800.0
    resp_tmax = client.post("/predict", json=payload_tmax)
    assert resp_tmax.status_code == 200


def test_predict_extreme_pca_values(valid_legitimate_payload):
    """Verify that extreme numeric PCA values do not crash preprocessing or model."""
    payload_extreme = valid_legitimate_payload.copy()
    payload_extreme["V14"] = -25.0
    payload_extreme["V4"] = 25.0
    response = client.post("/predict", json=payload_extreme)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in ["Fraud", "Legitimate"]
    assert 0.0 <= data["fraud_probability"] <= 1.0


def test_predict_null_field_value(valid_legitimate_payload):
    """Verify that explicit null values for required fields fail validation with 422."""
    payload_null = valid_legitimate_payload.copy()
    payload_null["Amount"] = None
    response = client.post("/predict", json=payload_null)
    assert response.status_code == 422
