"""
Unit tests for SHAP explainability module and local transaction attribution.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import joblib
import shap

# Add repository root to path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.explain import get_explainer, get_processed_feature_names, explain_transaction

MODEL_PATH = BASE_DIR / "models" / "final_model.pkl"


@pytest.fixture(scope="module")
def model_pipeline():
    """Load the final trained pipeline once for explainability tests."""
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def tree_explainer(model_pipeline):
    """Initialize TreeExplainer once for explainability tests."""
    return get_explainer(model_pipeline)


# -----------------------------------------------------------------------------
# 1. SHAP Explainer & Feature Extraction Tests
# -----------------------------------------------------------------------------
def test_tree_explainer_initialization(tree_explainer):
    """Verify that TreeExplainer initializes successfully on the XGBoost classifier."""
    assert isinstance(tree_explainer, shap.TreeExplainer)
    assert tree_explainer.expected_value is not None


def test_processed_feature_names(model_pipeline):
    """Verify that get_processed_feature_names returns 31 cleaned feature names."""
    names = get_processed_feature_names(model_pipeline)
    assert len(names) == 31
    assert "Time_sin" in names
    assert "Time_cos" in names
    assert "Amount" in names
    for i in range(1, 29):
        assert f"V{i}" in names
    # Verify transformer prefixes (e.g. 'time_cyclical__') were stripped
    for name in names:
        assert "__" not in name


# -----------------------------------------------------------------------------
# 2. Local Transaction Explanation Tests
# -----------------------------------------------------------------------------
def test_explain_transaction_structure(model_pipeline, tree_explainer):
    """Verify that explain_transaction returns complete and valid diagnostic payloads."""
    # Synthetic processed transaction (31 features)
    processed_trans = np.zeros(31)

    result = explain_transaction(
        processed_trans,
        model_pipeline,
        tree_explainer,
        threshold=0.85,
    )

    # Core keys
    assert "fraud_probability" in result
    assert "prediction" in result
    assert "threshold" in result
    assert "top_risk_factors" in result
    assert "protective_factors" in result
    assert "shap_values" in result

    # Types and bounds
    assert isinstance(result["fraud_probability"], float)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["prediction"] in ["Fraud", "Legitimate"]
    assert result["threshold"] == 0.85

    # Factors structure
    for factor in result["top_risk_factors"]:
        assert "feature" in factor
        assert "shap_value" in factor
        assert "direction" in factor
        assert factor["direction"] == "increases_risk"
        assert factor["shap_value"] > 0

    for factor in result["protective_factors"]:
        assert "feature" in factor
        assert "shap_value" in factor
        assert "direction" in factor
        assert factor["direction"] == "decreases_risk"
        assert factor["shap_value"] < 0


def test_explain_transaction_unfabricated_values(model_pipeline, tree_explainer):
    """Verify that returned SHAP values strictly match direct TreeExplainer computation."""
    processed_trans = np.random.randn(31)

    result = explain_transaction(
        processed_trans,
        model_pipeline,
        tree_explainer,
        threshold=0.85,
    )

    # Directly compute SHAP values
    direct_shap = tree_explainer.shap_values(processed_trans.reshape(1, -1))[0]
    feature_names = get_processed_feature_names(model_pipeline)

    for feat, direct_val in zip(feature_names, direct_shap):
        reported_val = result["shap_values"][feat]
        assert np.isclose(reported_val, direct_val, atol=1e-5)
