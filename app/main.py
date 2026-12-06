"""
AI Financial Fraud Detection System - FastAPI Main Application
Exposes REST endpoints for health diagnostics, fraud classification,
probability scoring, operational risk stratification, and SHAP explainability.
"""

import os
import sys
import time
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.schemas import (
    TransactionInput,
    PredictionResponse,
    ExplanationResponse,
    RiskFactor,
    RootResponse,
    HealthResponse,
)
from src.explain import get_explainer, get_processed_feature_names, explain_transaction

# -----------------------------------------------------------------------------
# Logging Configuration (Strictly avoid logging sensitive transaction attributes)
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("fraud_api")

# -----------------------------------------------------------------------------
# Global State for Serialized Artifacts
# -----------------------------------------------------------------------------
artifacts: Dict[str, Any] = {
    "pipeline": None,
    "preprocessor": None,
    "classifier": None,
    "explainer": None,
    "feature_names": [],
    "model_loaded": False,
    "preprocessor_loaded": False,
    "shap_available": False,
}

OPERATIONAL_THRESHOLD = 0.85
RAW_FEATURE_ORDER = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_ml_artifacts():
    """Loads model pipeline and initializes the SHAP TreeExplainer."""
    model_path = BASE_DIR / "models" / "final_model.pkl"
    logger.info("Initializing ML artifacts from %s...", model_path)

    if not model_path.exists():
        logger.error("Model artifact file not found at %s!", model_path)
        return

    try:
        pipeline = joblib.load(model_path)
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        feature_names = get_processed_feature_names(pipeline)
        explainer = get_explainer(pipeline)

        artifacts["pipeline"] = pipeline
        artifacts["preprocessor"] = preprocessor
        artifacts["classifier"] = classifier
        artifacts["feature_names"] = feature_names
        artifacts["explainer"] = explainer
        artifacts["model_loaded"] = True
        artifacts["preprocessor_loaded"] = True
        artifacts["shap_available"] = True

        logger.info(
            "ML artifacts loaded successfully. Ready for inference (threshold=%.2f, %d features).",
            OPERATIONAL_THRESHOLD,
            len(feature_names),
        )
    except Exception as exc:
        logger.exception("Failed to load ML artifacts: %s", exc)
        artifacts["model_loaded"] = False
        artifacts["preprocessor_loaded"] = False
        artifacts["shap_available"] = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager to load models on startup and perform cleanup."""
    logger.info("Starting AI Financial Fraud Detection System API...")
    if not artifacts["model_loaded"]:
        load_ml_artifacts()
    yield
    logger.info("Shutting down AI Financial Fraud Detection System API.")


# Pre-load artifacts on module import to guarantee availability across all runners
load_ml_artifacts()


# -----------------------------------------------------------------------------
# FastAPI Application Declaration
# -----------------------------------------------------------------------------
app = FastAPI(
    title="AI Financial Fraud Detection System API",
    description="""
Production-style REST API providing real-time financial fraud classification, 
risk scoring, operational stratification, and cooperative game-theoretic SHAP explainability.

### Operational Threshold
The decision threshold is calibrated to **0.85** to maximize operational F1-score (0.8503) 
while minimizing customer friction (only 1 False Positive across 56,746 test cases).

### Operational Risk Tiers
- **Low Risk** (< 0.30): Clean transaction, auto-approved.
- **Medium Risk** (0.30 - 0.85): Suspicious activity, routed to investigator manual review queue.
- **High Risk** (>= 0.85): High-confidence fraud alert, immediate block / intervention.
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# -----------------------------------------------------------------------------
# CORS Middleware Configuration
# -----------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------------
# Operational Risk Tier Helper
# -----------------------------------------------------------------------------
def determine_risk_level(prob: float) -> str:
    """
    Application-level risk stratification rule:
    - probability < 0.30: Low Risk
    - 0.30 <= probability < 0.85: Medium Risk (Suspicious, manual triage recommended)
    - probability >= 0.85: High Risk (Meets/exceeds operational classification threshold)

    NOTE: These bands are heuristic operational tiers for investigator workflow routing,
    not statistically calibrated posterior probabilities.
    """
    if prob >= OPERATIONAL_THRESHOLD:
        return "High"
    elif prob >= 0.30:
        return "Medium"
    else:
        return "Low"


# -----------------------------------------------------------------------------
# API Endpoints
# -----------------------------------------------------------------------------
@app.get("/", response_model=RootResponse, tags=["General"])
def root():
    """Returns basic service identification and system status."""
    return {
        "application": "AI Financial Fraud Detection System",
        "status": "running",
        "version": "1.0",
    }


@app.get("/health", response_model=HealthResponse, tags=["Diagnostics"])
def health():
    """
    Health check endpoint verifying the readiness of ML and explainability pipelines.
    Returns 200 OK when artifacts are loaded; otherwise returns degraded status.
    """
    is_ready = (
        artifacts["model_loaded"]
        and artifacts["preprocessor_loaded"]
        and artifacts["shap_available"]
    )
    status_str = "healthy" if is_ready else "unhealthy"

    return {
        "status": status_str,
        "model_loaded": artifacts["model_loaded"],
        "preprocessor_loaded": artifacts["preprocessor_loaded"],
        "shap_available": artifacts["shap_available"],
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Inference & Explainability"],
)
def predict(transaction: TransactionInput):
    """
    Executes end-to-end fraud scoring and local SHAP explainability for a single transaction.

    Workflow:
    1. Input Validation (30 raw features: Time, V1-V28, Amount)
    2. ColumnTransformer Preprocessing (cyclical encoding, log-scaling, standardization)
    3. Tuned XGBoost Probability Inference
    4. Decision Thresholding (0.85) & Operational Risk Tier Assignment
    5. SHAP TreeExplainer Local Attribution (Top Risk & Protective Factors)
    6. Formatted JSON Response
    """
    if not artifacts["model_loaded"] or not artifacts["shap_available"]:
        logger.error("Inference rejected: ML artifacts are not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML inference engine is currently unavailable. Check /health status.",
        )

    start_time = time.perf_counter()

    try:
        # Construct DataFrame in exact feature order expected by ColumnTransformer
        raw_dict = transaction.model_dump()
        raw_df = pd.DataFrame([[raw_dict[col] for col in RAW_FEATURE_ORDER]], columns=RAW_FEATURE_ORDER)

        # Preprocess transaction
        preprocessor = artifacts["preprocessor"]
        pipeline = artifacts["pipeline"]
        explainer = artifacts["explainer"]

        processed_arr = preprocessor.transform(raw_df)

        # Execute SHAP explanation and probability scoring
        shap_result = explain_transaction(
            processed_arr[0],
            pipeline,
            explainer,
            threshold=OPERATIONAL_THRESHOLD,
        )

        prob = shap_result["fraud_probability"]
        prediction = shap_result["prediction"]
        risk_level = determine_risk_level(prob)

        # Format top 5 risk factors and top 5 protective factors
        top_risk = [
            RiskFactor(
                feature=rf["feature"],
                shap_value=round(rf["shap_value"], 4),
                direction=rf["direction"],
            )
            for rf in shap_result["top_risk_factors"][:5]
        ]

        top_protective = [
            RiskFactor(
                feature=pf["feature"],
                shap_value=round(pf["shap_value"], 4),
                direction=pf["direction"],
            )
            for pf in shap_result["protective_factors"][:5]
        ]

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "Scored transaction: prob=%.4f, decision=%s, risk=%s in %.2f ms",
            prob,
            prediction,
            risk_level,
            duration_ms,
        )

        return PredictionResponse(
            prediction=prediction,
            fraud_probability=round(prob, 4),
            threshold=OPERATIONAL_THRESHOLD,
            risk_level=risk_level,
            explanation=ExplanationResponse(
                top_risk_factors=top_risk,
                top_protective_factors=top_protective,
            ),
        )

    except Exception as exc:
        logger.exception("Unexpected error during transaction prediction: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal prediction error occurred during model inference or SHAP computation.",
        )
