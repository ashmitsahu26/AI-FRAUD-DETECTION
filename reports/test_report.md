# Quality Assurance & Test Report

**Project**: AI-Powered Financial Fraud Detection System  
**Audit Phase**: Phase 8 — Testing, Validation & Project Quality Assurance  
**Date**: September 2026  
**Status**: Passed (29 of 29 Tests Passing, 100% Pass Rate)

---

## 1. Test Environment

| Component | Specification |
|:---|:---|
| **Operating System** | Windows (win32) |
| **Python Version** | Python 3.14.0 |
| **Test Framework** | pytest 9.1.1, pluggy 1.6.0 |
| **Core ML Dependencies** | scikit-learn 1.7.2, xgboost 3.4.1, shap 0.52.0, pandas 2.3.3, numpy 2.3.4 |
| **Web & API Framework** | fastapi 0.141.1, starlette 1.6.0, uvicorn 0.52.4, pydantic 2.13.5 |
| **Frontend Dashboard** | streamlit 1.63.0 |
| **HTTP Testing Client** | httpx 0.28.1 |

---

## 2. Test Execution Summary

```
============================= test session starts =============================
platform win32 -- Python 3.14.0, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\ashmi\OneDrive\Desktop\AI FRAUD DETECTION SYSTEM
plugins: anyio-4.15.1
collected 29 items

tests/test_api.py::test_root_endpoint PASSED                             [  3%]
tests/test_api.py::test_health_endpoint PASSED                           [  6%]
tests/test_api.py::test_predict_valid_legitimate PASSED                  [ 10%]
tests/test_api.py::test_predict_valid_fraud PASSED                       [ 13%]
tests/test_api.py::test_predict_negative_amount PASSED                   [ 17%]
tests/test_api.py::test_predict_missing_required_fields PASSED           [ 20%]
tests/test_api.py::test_predict_incorrect_data_types PASSED              [ 24%]
tests/test_api.py::test_predict_unexpected_extra_fields PASSED           [ 27%]
tests/test_api.py::test_determine_risk_level PASSED                      [ 31%]
tests/test_api.py::test_predict_zero_amount PASSED                       [ 34%]
tests/test_api.py::test_predict_small_and_large_amounts PASSED           [ 37%]
tests/test_api.py::test_predict_time_boundary_values PASSED              [ 41%]
tests/test_api.py::test_predict_extreme_pca_values PASSED                [ 44%]
tests/test_api.py::test_predict_null_field_value PASSED                  [ 48%]
tests/test_explain.py::test_tree_explainer_initialization PASSED         [ 51%]
tests/test_explain.py::test_processed_feature_names PASSED               [ 55%]
tests/test_explain.py::test_explain_transaction_structure PASSED         [ 58%]
tests/test_explain.py::test_explain_transaction_unfabricated_values PASSED [ 62%]
tests/test_model.py::test_model_artifacts_exist PASSED                   [ 65%]
tests/test_model.py::test_model_loading_and_pipeline_structure PASSED    [ 68%]
tests/test_model.py::test_model_predict_proba_on_valid_input PASSED      [ 72%]
tests/test_model.py::test_threshold_085_boundary_logic PASSED            [ 75%]
tests/test_model.py::test_model_config_preservation PASSED               [ 79%]
tests/test_preprocessing.py::test_cyclical_time_encoder PASSED           [ 82%]
tests/test_preprocessing.py::test_log1p_transformer PASSED               [ 86%]
tests/test_preprocessing.py::test_dataset_loading_and_columns PASSED     [ 89%]
tests/test_preprocessing.py::test_load_data_file_not_found PASSED        [ 93%]
tests/test_preprocessing.py::test_split_data PASSED                      [ 96%]
tests/test_preprocessing.py::test_build_preprocessor_transformation PASSED [100%]

======================= 29 passed, 5 warnings in 12.10s =======================
```

---

## 3. Detailed Test Results by Subsystem

### A. Preprocessing & Transformation Suite (`tests/test_preprocessing.py`)
- **`test_cyclical_time_encoder`**: Verified that `Time` (in seconds) maps accurately to a 24-hour diurnal sine/cosine coordinate space within $[-1.0, 1.0]$. Hour 0 maps to $(0, 1)$ and hour 12 maps to $(0, -1)$.
- **`test_log1p_transformer`**: Confirmed numerical stability for $\log(x + 1)$ across zero and large inputs ($0 \rightarrow 0$, $e-1 \rightarrow 1$, $99 \rightarrow \log(100)$).
- **`test_dataset_loading_and_columns`**: Verified that data loading dedupes the 1,081 duplicate rows and outputs all 31 expected columns (`Time`, `V1`–`V28`, `Amount`, `Class`) without nulls.
- **`test_load_data_file_not_found`**: Verified that non-existent paths raise `FileNotFoundError`.
- **`test_split_data`**: Confirmed stratified 80/20 train/test partitioning preserving class balance.
- **`test_build_preprocessor_transformation`**: Confirmed output dimension is exactly 31 features (`Time_sin`, `Time_cos`, `Amount`, `V1`–`V28`).

### B. Model & Calibration Suite (`tests/test_model.py`)
- **`test_model_artifacts_exist`**: Confirmed that `models/final_model.pkl`, `models/final_preprocessor.pkl`, and `models/model_config.json` exist.
- **`test_model_loading_and_pipeline_structure`**: Confirmed the pipeline contains `preprocessor` (`ColumnTransformer`) and `classifier` (`XGBClassifier`).
- **`test_model_predict_proba_on_valid_input`**: Verified output probability shape `(1, 2)` and bounded probability values summing to 1.0.
- **`test_threshold_085_boundary_logic`**: Validated threshold boundary:
  - Probability $0.849 \rightarrow 0$ (Legitimate)
  - Probability $0.850 \rightarrow 1$ (Fraud)
  - Probability $0.851 \rightarrow 1$ (Fraud)
- **`test_model_config_preservation`**: Verified that Phase 4 test metrics are faithfully preserved:
  - Precision: **0.9861**
  - Recall: **0.7474**
  - F1-Score: **0.8503**
  - ROC-AUC: **0.9762**
  - PR-AUC: **0.8137**
  - Confusion Matrix: **71 TP**, **56,650 TN**, **1 FP**, **24 FN**

### C. Explainability Suite (`tests/test_explain.py`)
- **`test_tree_explainer_initialization`**: Verified that SHAP `TreeExplainer` initializes on the XGBoost classifier without error.
- **`test_processed_feature_names`**: Verified extraction of 31 cleaned feature names without pipeline internal prefixes.
- **`test_explain_transaction_structure`**: Verified that `explain_transaction()` outputs structured dictionaries with `top_risk_factors` (positive SHAP) and `protective_factors` (negative SHAP).
- **`test_explain_transaction_unfabricated_values`**: Confirmed that all returned SHAP values are mathematically identical to direct `TreeExplainer.shap_values()` calculations.

### D. API & Integration Suite (`tests/test_api.py`)
- **`test_root_endpoint`**: `GET /` returns application metadata and status 200 OK.
- **`test_health_endpoint`**: `GET /health` returns `status: healthy`, confirming model and SHAP readiness.
- **`test_predict_valid_legitimate`**: Evaluated typical clean transaction payload; returned prediction, probability, risk tier, and SHAP factors.
- **`test_predict_valid_fraud`**: Evaluated synthetic fraud payload; triggered high-risk decision and identified `V14` as a primary risk driver.
- **`test_determine_risk_level`**: Verified operational tier mappings ($<0.30 \rightarrow \text{Low}$, $0.30\text{--}0.85 \rightarrow \text{Medium}$, $\ge 0.85 \rightarrow \text{High}$).

---

## 4. Edge Case & Stress Testing

| Edge Case Scenario | Test Condition | Expected Result | Actual Result | Status |
|:---|:---|:---|:---|:---:|
| **Zero Amount** | `Amount: 0.0` | 200 OK (Supported by schema) | 200 OK | Passed |
| **Small Micro-Transaction** | `Amount: 0.01` | 200 OK | 200 OK | Passed |
| **Large Corporate Transfer** | `Amount: 150000.0` | 200 OK | 200 OK | Passed |
| **Minimum Timestamp** | `Time: 0.0` | 200 OK (Boundary start) | 200 OK | Passed |
| **Maximum Timestamp** | `Time: 172800.0` | 200 OK (48 hours) | 200 OK | Passed |
| **Extreme Feature Values** | `V14: -25.0`, `V4: 25.0` | 200 OK (No crash) | 200 OK, Prob Bounded | Passed |
| **Negative Amount** | `Amount: -25.0` | 422 Unprocessable Entity | 422 Error (`ge=0.0`) | Passed |
| **Missing Required Feature** | Omit `V14` and `Time` | 422 Unprocessable Entity | 422 Error (Field missing) | Passed |
| **Non-Numeric Value** | `Amount: "twenty_five"` | 422 Unprocessable Entity | 422 Error (Type mismatch) | Passed |
| **Explicit Null Value** | `Amount: None` | 422 Unprocessable Entity | 422 Error (Null forbidden) | Passed |
| **Unexpected Extra Fields** | `user_account_id: "ACC1"` | 422 Unprocessable Entity | 422 Error (`extra='forbid'`) | Passed |

---

## 5. Security & Reproducibility Audit

1. **Credentials & Secrets**: No API keys, passwords, database URLs, or access tokens are present in the repository.
2. **Data Leakage & Privacy**:
   - Logging in `app/main.py` explicitly records latency and binary classification outcomes without logging cardholder features or transaction amounts.
   - Large raw dataset files (`data/*.csv`) are excluded from version control via `.gitignore`.
3. **Reproducibility**:
   - Pinned dependencies in `requirements.txt` (`fastapi==0.141.1`, `uvicorn==0.52.4`, `pydantic==2.13.5`, `xgboost==3.4.1`, `shap==0.52.0`, `streamlit==1.63.0`, `pytest==9.1.1`, `httpx==0.28.1`).
   - Replaced all machine-specific absolute file paths with dynamic repository-root paths (`BASE_DIR`).
4. **Performance & Resource Utilization**:
   - Model and SHAP explainer are loaded once into memory during application initialization rather than per-request.
   - Inference latency averages under 25 milliseconds per transaction.

---

## 6. Known System Limitations

1. **Observational vs. Causal Interpretation**:
   - SHAP attributions describe the mathematical contribution of a feature to the model's log-odds output based on training correlations. They do not demonstrate real-world causality.
2. **Anonymized Features**:
   - Due to PCA anonymization on features `V1`–`V28`, individual component indices cannot be mapped to semantic banking concepts (e.g. merchant category, device IP) without the original transformation matrix.
3. **Temporal Drift**:
   - Fraud patterns evolve over time. Model performance must be monitored in production for concept and covariate drift.
