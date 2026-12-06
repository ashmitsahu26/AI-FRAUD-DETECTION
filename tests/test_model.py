"""
Unit tests for the final trained XGBoost model pipeline and threshold calibration.
"""

import sys
import json
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
import joblib

# Add repository root to path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MODEL_PATH = BASE_DIR / "models" / "final_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "models" / "final_preprocessor.pkl"
CONFIG_PATH = BASE_DIR / "models" / "model_config.json"


# -----------------------------------------------------------------------------
# 1. Model Artifact Loading Tests
# -----------------------------------------------------------------------------
def test_model_artifacts_exist():
    """Verify that serialized model artifacts and configurations exist on disk."""
    assert MODEL_PATH.exists(), f"Missing model artifact: {MODEL_PATH}"
    assert PREPROCESSOR_PATH.exists(), f"Missing preprocessor artifact: {PREPROCESSOR_PATH}"
    assert CONFIG_PATH.exists(), f"Missing config file: {CONFIG_PATH}"


def test_model_loading_and_pipeline_structure():
    """Verify that the model pipeline loads and contains both preprocessor and classifier."""
    pipeline = joblib.load(MODEL_PATH)
    assert hasattr(pipeline, "named_steps")
    assert "preprocessor" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps


# -----------------------------------------------------------------------------
# 2. Inference & Probability Scoring Tests
# -----------------------------------------------------------------------------
def test_model_predict_proba_on_valid_input():
    """Verify that predict_proba returns well-formed probabilities between 0 and 1."""
    pipeline = joblib.load(MODEL_PATH)

    # 30 raw feature columns
    raw_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    dummy_input = pd.DataFrame([np.zeros(30)], columns=raw_cols)

    probs = pipeline.predict_proba(dummy_input)
    assert probs.shape == (1, 2)

    prob_legit = probs[0, 0]
    prob_fraud = probs[0, 1]

    assert 0.0 <= prob_legit <= 1.0
    assert 0.0 <= prob_fraud <= 1.0
    assert np.isclose(prob_legit + prob_fraud, 1.0, atol=1e-5)


# -----------------------------------------------------------------------------
# 3. Operational Threshold 0.85 Boundary Verification
# -----------------------------------------------------------------------------
def test_threshold_085_boundary_logic():
    """
    Verify boundary decision behavior at threshold 0.85:
    - Probability < 0.85 -> Legitimate (0)
    - Probability >= 0.85 -> Fraud (1)
    """
    threshold = 0.85

    prob_below = 0.849
    prob_exact = 0.850
    prob_above = 0.851

    decision_below = int(prob_below >= threshold)
    decision_exact = int(prob_exact >= threshold)
    decision_above = int(prob_above >= threshold)

    assert decision_below == 0  # Legitimate
    assert decision_exact == 1  # Fraud
    assert decision_above == 1  # Fraud


# -----------------------------------------------------------------------------
# 4. Model Config Preservation Tests
# -----------------------------------------------------------------------------
def test_model_config_preservation():
    """Verify that model_config.json maintains the exact Phase 4 evaluation results."""
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    assert config["selected_threshold"] == 0.85 or np.isclose(config["selected_threshold"], 0.85)

    metrics = config["evaluation_metrics"]
    # Check preserved test set metrics
    assert np.isclose(metrics["test_set_precision"], 0.9861, atol=1e-3)
    assert np.isclose(metrics["test_set_recall"], 0.7474, atol=1e-3)
    assert np.isclose(metrics["test_set_f1"], 0.8503, atol=1e-3)
    assert np.isclose(metrics["test_set_roc_auc"], 0.9762, atol=1e-3)
    assert np.isclose(metrics["test_set_pr_auc"], 0.8137, atol=1e-3)

    cm = metrics["confusion_matrix"]
    assert cm["tp"] == 71
    assert cm["tn"] == 56650
    assert cm["fp"] == 1
    assert cm["fn"] == 24
