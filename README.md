# AI-Powered Financial Fraud Detection System

A production-grade, end-to-end Machine Learning and Explainable AI system designed to detect fraudulent credit card transactions in real-time with ultra-low false alarms.

---

## 1. System Architecture & Capabilities

```
Raw Transaction JSON (Time, V1-V28, Amount)
                     ↓
         Pydantic Schema Validation (Strict)
                     ↓
     Leakage-Safe Preprocessing Pipeline
  (Cyclical Time Encoding, Log1p Amount, Scaler)
                     ↓
         Tuned XGBoost Classifier
                     ↓
    Operational Decision Threshold (0.85)
                     ↓
         Operational Risk Stratification
            (Low, Medium, High)
                     ↓
       SHAP TreeExplainer Attribution
   (Top 5 Risk Factors, Top 5 Protective Factors)
                     ↓
   JSON Response (Prediction, Probability, Factors)
```

### Key Performance Metrics (Test Set Evaluation)
- **Dataset**: Kaggle Credit Card Fraud Detection (283,726 deduplicated transactions)
- **Test Set**: 56,746 untouched transactions (95 fraud cases, 56,651 legitimate cases)
- **Operational Classification Threshold**: **0.85** (calibrated via out-of-fold validation)
- **Precision**: **98.61%**
- **Recall**: **74.74%** (71 of 95 fraud cases detected)
- **F1-Score**: **85.03%**
- **ROC-AUC**: **0.9762**
- **PR-AUC**: **0.8137**
- **Confusion Matrix**: **71 TP**, **56,650 TN**, **only 1 FP**, **24 FN**

---

## 2. API Endpoints

| Method | Endpoint | Purpose | Description |
|:---:|:---:|:---:|:---|
| `GET` | `/` | Root Status | Returns service identification, status, and API version. |
| `GET` | `/health` | Diagnostics | Verifies that the model pipeline, preprocessor, and SHAP explainer are loaded and ready. |
| `POST` | `/predict` | Inference & XAI | Accepts a transaction payload (30 features), generates fraud probability, binary classification, operational risk tier, and local SHAP factor attribution. |
| `GET` | `/docs` | OpenAPI UI | Interactive Swagger UI documentation with schema definitions and live request sandbox. |
| `GET` | `/redoc` | OpenAPI UI | ReDoc alternative API documentation. |

---

## 3. Operational Risk Stratification Rules

The API assigns an operational triage tier to every scored transaction:

| Risk Level | Probability Range | Operational Action |
|:---:|:---:|:---|
| **Low Risk** | `< 0.30` | Auto-approved. Minimal deviation from standard user behavior. |
| **Medium Risk** | `0.30 – 0.85` | Flagged for manual review. Routed to the fraud investigator triage queue. |
| **High Risk** | `>= 0.85` | **Fraud Alert**. Meets operational threshold; triggers immediate authorization block. |

> **Note**: These risk ranges represent application-level heuristic operational tiers for investigator workflow routing, rather than statistically calibrated posterior probabilities.

---

## 4. Quickstart: Running the System

### Prerequisites
Install dependencies from `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Dataset Setup (Optional for Training / Notebooks)
The raw dataset is provided compressed at `data/creditcard.zip` (to stay under GitHub's 100 MB file limit). To run the notebooks or retrain models, extract it into `data/creditcard.csv`:
```bash
# PowerShell (Windows)
Expand-Archive -Path data/creditcard.zip -DestinationPath data/ -Force

# macOS / Linux
unzip data/creditcard.zip -d data/
```

> **IMPORTANT**: The FastAPI backend must be running before starting or using the Streamlit dashboard.

### Terminal 1: Start the FastAPI Backend
From the project root directory, launch the API server:
```bash
uvicorn app.main:app --reload
```
Once running, the backend is accessible at:
- **API Root**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Health Check**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Terminal 2: Start the Streamlit Dashboard
In a separate terminal window from the project root directory, launch the frontend:
```bash
streamlit run app/dashboard.py
```
Once running, the interactive dashboard is accessible in your web browser at:
- **Dashboard UI**: [http://localhost:8501](http://localhost:8501)

---

## 5. Example API Usage

### Example Request (`POST /predict`)
```json
{
  "Time": 406.0,
  "V1": -2.312227,
  "V2": 1.951992,
  "V3": -1.609851,
  "V4": 3.997906,
  "V5": -0.522188,
  "V6": -1.426545,
  "V7": -2.537387,
  "V8": 1.391657,
  "V9": -2.770089,
  "V10": -2.772272,
  "V11": 3.202033,
  "V12": -2.899907,
  "V13": -0.595222,
  "V14": -4.289254,
  "V15": 0.389724,
  "V16": -1.140747,
  "V17": -2.830056,
  "V18": -0.016822,
  "V19": 0.416956,
  "V20": 0.126911,
  "V21": 0.517232,
  "V22": -0.035049,
  "V23": -0.465211,
  "V24": 0.320198,
  "V25": 0.044519,
  "V26": 0.177840,
  "V27": 0.261145,
  "V28": -0.143276,
  "Amount": 0.0
}
```

### Example Response (`200 OK`)
```json
{
  "prediction": "Fraud",
  "fraud_probability": 0.9995,
  "threshold": 0.85,
  "risk_level": "High",
  "explanation": {
    "top_risk_factors": [
      {
        "feature": "V14",
        "shap_value": 3.9127,
        "direction": "increases_risk"
      },
      {
        "feature": "V10",
        "shap_value": 1.8875,
        "direction": "increases_risk"
      },
      {
        "feature": "V12",
        "shap_value": 1.846,
        "direction": "increases_risk"
      }
    ],
    "top_protective_factors": [
      {
        "feature": "V8",
        "shap_value": -1.2407,
        "direction": "decreases_risk"
      },
      {
        "feature": "V28",
        "shap_value": -0.8364,
        "direction": "decreases_risk"
      }
    ]
  }
}
```

---

## 6. Running Automated Tests

The repository includes a 29-test automated test suite spanning unit, integration, model validation, and edge-case scenarios across four dedicated test modules.

### Run All Tests with Pytest
```bash
pytest tests/ -v
```

### What is Tested
1. **Preprocessing Suite (`tests/test_preprocessing.py`)**:
   - `CyclicalTimeEncoder` mathematical mapping of timestamps into 24-hour sine/cosine coordinates ($[-1, 1]$).
   - `Log1pTransformer` logarithmic transformation of skewed transaction amounts.
   - Raw dataset loading, duplicate deduplication, and schema validation.
   - Stratified train/test splitting preserving minority fraud distribution.
   - ColumnTransformer feature output dimensionality (exactly 31 features).

2. **Model Suite (`tests/test_model.py`)**:
   - Model artifact persistence and pipeline step integrity (`preprocessor`, `classifier`).
   - Probability prediction bounds ($[0.0, 1.0]$) and probability sum verification ($= 1.0$).
   - Exact operational threshold boundary behavior ($0.849 \rightarrow \text{Legitimate}$, $0.850 \rightarrow \text{Fraud}$, $0.851 \rightarrow \text{Fraud}$).
   - Model configuration metadata preservation (Precision 0.9861, Recall 0.7474, F1 0.8503, PR-AUC 0.8137).

3. **Explainability Suite (`tests/test_explain.py`)**:
   - SHAP `TreeExplainer` initialization on the tuned XGBoost classifier.
   - Feature name cleaning and extraction (31 features without internal prefixes).
   - Local transaction decomposition into top risk factors and protective factors.
   - Mathematical fidelity check: verifies returned SHAP values are identical to direct tree calculations without fabrication.

4. **API & Edge Case Suite (`tests/test_api.py`)**:
   - Root (`GET /`) and Healthcheck (`GET /health`) diagnostics.
   - End-to-end prediction on valid legitimate and fraud synthetic transaction payloads.
   - Operational risk stratification logic (Low $<0.30$, Medium $0.30\text{--}0.85$, High $\ge 0.85$).
   - Edge cases: zero amounts ($0.00), micro-transactions ($0.01), large transfers ($150,000.00), boundary timestamps ($0.0s, $172800.0s), and extreme PCA vectors.
   - Error handling: rejection of negative amounts, missing fields, non-numeric values, null fields, and unexpected extra keys (`extra='forbid'`).

### Quality Assurance Reports
Detailed reports are available under the `reports/` directory:
- [reports/test_report.md](file:///c:/Users/ashmi/OneDrive/Desktop/AI%20FRAUD%20DETECTION%20SYSTEM/reports/test_report.md): Full test execution log, environment specifications, and edge-case matrix.
- [reports/project_quality_checklist.md](file:///c:/Users/ashmi/OneDrive/Desktop/AI%20FRAUD%20DETECTION%20SYSTEM/reports/project_quality_checklist.md): 14-point software engineering and ML quality checklist.
