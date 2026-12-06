"""
AI-Powered Financial Fraud Detection System - Streamlit Dashboard
Interactive frontend for real-time transaction risk scoring and SHAP explainability.
Communicates strictly via REST API with the FastAPI backend.
"""

import streamlit as st
import httpx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Financial Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished typography and metric cards
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.15rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .disclaimer-box {
        background-color: #FEF3C7;
        border-left: 4px solid #F59E0B;
        padding: 10px 14px;
        border-radius: 4px;
        font-size: 0.85rem;
        color: #92400E;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar: System Specifications, API Configuration & Health Status
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🛡️ Fraud System Control")
st.sidebar.markdown(
    "Enterprise-grade financial fraud detection leveraging a tuned XGBoost classifier "
    "calibrated at an operational **0.85 decision threshold** with cooperative game-theoretic "
    "SHAP explainability."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ System Specifications")
st.sidebar.markdown("- **Model Architecture**: Tuned XGBoost Classifier")
st.sidebar.markdown("- **Decision Threshold**: `0.85` (F1-optimized)")
st.sidebar.markdown("- **Primary Metric**: PR-AUC (`0.8137`)")
st.sidebar.markdown("- **Explainability**: Tree SHAP")

# Configurable API URL
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔌 API Integration")
api_url = st.sidebar.text_input(
    "FastAPI Backend URL",
    value="http://127.0.0.1:8000",
    help="Host URL where the FastAPI backend service is running.",
)

# Live API Health Check
api_connected = False
try:
    with httpx.Client(timeout=2.0) as client:
        health_resp = client.get(f"{api_url}/health")
        if health_resp.status_code == 200 and health_resp.json().get("status") == "healthy":
            api_connected = True
            st.sidebar.success("🟢 **API Status: Connected**")
        else:
            st.sidebar.warning("🟡 **API Status: Degraded**")
except Exception:
    st.sidebar.error("🔴 **API Status: Unavailable**")
    st.sidebar.caption("Run backend: `uvicorn app.main:app --reload`")

# Compliance Disclaimer
st.sidebar.markdown(
    """
    <div class="disclaimer-box">
    <strong>Regulatory Disclaimer:</strong><br>
    Predictions represent statistical model estimates and should not be treated as definitive proof of fraud.
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Application Header
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">AI-Powered Financial Fraud Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Machine Learning Based Transaction Risk Analysis</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Tab Navigation
# -----------------------------------------------------------------------------
tab_analysis, tab_performance, tab_insights = st.tabs(
    ["🔍 Transaction Risk Analysis", "📊 Model Performance", "ℹ️ System Insights"]
)

# =============================================================================
# TAB 1: TRANSACTION RISK ANALYSIS
# =============================================================================
with tab_analysis:
    st.markdown("### Transaction Payload Configuration")
    st.write("Configure transaction attributes or select a pre-configured scenario to evaluate fraud risk.")

    # Scenario Preset Selector
    preset_choice = st.selectbox(
        "Load Pre-configured Transaction Scenario:",
        [
            "Custom Manual Entry",
            "Template A: Typical Legitimate Transaction (Class 0 Baseline)",
            "Template B: High-Risk Coordinated Attack (Class 1 Fraud Signature)",
            "Template C: Low-Value Micro-Transaction Attack (Class 1)",
            "Template D: False Alarm Edge Case (Anomalous Legitimate)",
        ],
        index=0,
    )

    # Initialize default transaction values
    default_vals = {
        "Time": 45000.0,
        "Amount": 28.50,
        **{f"V{i}": 0.0 for i in range(1, 29)},
    }

    if "Template A" in preset_choice:
        # Normal baseline transaction
        default_vals["Time"] = 406.0
        default_vals["Amount"] = 14.50
        for i in range(1, 29):
            default_vals[f"V{i}"] = 0.0

    elif "Template B" in preset_choice:
        # High-risk attack signature (matching strong test fraud vectors)
        default_vals["Time"] = 12000.0
        default_vals["Amount"] = 0.0
        default_vals["V14"] = -5.12
        default_vals["V4"] = 4.35
        default_vals["V12"] = -3.80
        default_vals["V10"] = -3.20
        default_vals["V11"] = 3.45
        default_vals["V3"] = -2.90
        default_vals["V16"] = -1.50

    elif "Template C" in preset_choice:
        # Low-value fraud micro-transaction
        default_vals["Time"] = 85000.0
        default_vals["Amount"] = 1.00
        default_vals["V14"] = -4.20
        default_vals["V4"] = 3.80
        default_vals["V12"] = -2.90
        default_vals["V10"] = -2.50
        default_vals["V11"] = 2.80

    elif "Template D" in preset_choice:
        # Single test false positive profile
        default_vals["Time"] = 14500.0
        default_vals["Amount"] = 2.50
        default_vals["V14"] = -3.85
        default_vals["V12"] = -1.84
        default_vals["V10"] = -1.76

    # Form Layout: Logically grouped inputs
    with st.form("transaction_form"):
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            input_time = st.number_input(
                "Transaction Elapsed Time (Seconds):",
                value=float(default_vals["Time"]),
                min_value=0.0,
                step=100.0,
                help="Seconds elapsed since the initial dataset reference timestamp.",
            )
        with col_t2:
            input_amount = st.number_input(
                "Transaction Amount ($):",
                value=float(default_vals["Amount"]),
                min_value=0.0,
                step=1.0,
                format="%.2f",
                help="Transaction monetary value in currency units (must be >= 0).",
            )

        st.markdown("#### Primary Behavioral Features (Top Global SHAP Drivers)")
        st.caption("PCA components identified in Phase 5 as having the highest mathematical leverage on predictions.")
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            v14 = st.number_input("V14 (Primary Fraud Indicator):", value=float(default_vals["V14"]), format="%.4f")
            v4 = st.number_input("V4 (Risk Multiplier):", value=float(default_vals["V4"]), format="%.4f")
        with col_p2:
            v12 = st.number_input("V12 (Account Integrity):", value=float(default_vals["V12"]), format="%.4f")
            v10 = st.number_input("V10 (Authorization Anomaly):", value=float(default_vals["V10"]), format="%.4f")
        with col_p3:
            v11 = st.number_input("V11 (Pattern Shift):", value=float(default_vals["V11"]), format="%.4f")
            v3 = st.number_input("V3 (Transaction Profile):", value=float(default_vals["V3"]), format="%.4f")

        # Collapsible section for secondary PCA components
        with st.expander("Secondary Behavioral Features (Remaining PCA Vectors)", expanded=False):
            st.caption("Secondary anonymized principal components (V1-V28 excluding top drivers).")
            sec_cols = st.columns(4)
            secondary_features = [
                f"V{i}" for i in range(1, 29) if f"V{i}" not in ["V14", "V4", "V12", "V10", "V11", "V3"]
            ]
            sec_vals = {}
            for idx, feat in enumerate(secondary_features):
                col_idx = idx % 4
                with sec_cols[col_idx]:
                    sec_vals[feat] = st.number_input(
                        f"{feat}:",
                        value=float(default_vals[feat]),
                        format="%.4f",
                        key=f"input_{feat}",
                    )

        # Submit button
        submit_btn = st.form_submit_button("🔍 Analyze Transaction Risk", type="primary", use_container_width=True)

    # Prediction execution on submit
    if submit_btn:
        if not api_connected:
            st.error(
                "❌ **Cannot connect to the FastAPI backend!** Please ensure the server is running on "
                f"`{api_url}`. Start it using: `uvicorn app.main:app --reload`"
            )
        else:
            # Build payload with exact feature ordering
            payload = {
                "Time": float(input_time),
                "Amount": float(input_amount),
                "V14": float(v14),
                "V4": float(v4),
                "V12": float(v12),
                "V10": float(v10),
                "V11": float(v11),
                "V3": float(v3),
            }
            for feat, val in sec_vals.items():
                payload[feat] = float(val)

            # Ensure all V1-V28 are present
            for i in range(1, 29):
                feat_key = f"V{i}"
                if feat_key not in payload:
                    payload[feat_key] = float(default_vals[feat_key])

            with st.spinner("Executing XGBoost inference and calculating SHAP contributions..."):
                try:
                    with httpx.Client(timeout=10.0) as client:
                        response = client.post(f"{api_url}/predict", json=payload)

                    if response.status_code == 200:
                        result = response.json()
                        pred = result["prediction"]
                        prob = result["fraud_probability"]
                        risk_level = result["risk_level"]
                        threshold = result["threshold"]
                        explanation = result["explanation"]

                        st.markdown("---")
                        st.markdown("### 📋 Risk Assessment Results")

                        # Alert Banner
                        if pred == "Fraud":
                            st.error(
                                f"🚨 **HIGH RISK FRAUD ALERT — Transaction Exceeds Operational Threshold ({threshold:.2f})!** "
                                "Immediate authorization hold recommended."
                            )
                        elif risk_level == "Medium":
                            st.warning(
                                f"⚠️ **SUSPICIOUS TRANSACTION — Medium Risk Detected ({prob * 100:.2f}%)!** "
                                "Transaction routed to manual fraud investigator triage queue."
                            )
                        else:
                            st.success(
                                f"✅ **TRANSACTION APPROVED — Low Risk Profile ({prob * 100:.2f}%).** "
                                "Cleared for normal settlement."
                            )

                        # Metric Cards Layout
                        m1, m2, m3, m4 = st.columns(4)
                        with m1:
                            st.metric("Model Decision", pred)
                        with m2:
                            st.metric("Fraud Probability", f"{prob * 100:.2f}%")
                        with m3:
                            st.metric("Risk Tier", risk_level)
                        with m4:
                            st.metric("Decision Threshold", f"{threshold * 100:.0f}%")

                        # SHAP Explainability Breakdown
                        st.markdown("---")
                        st.markdown("### 🧬 SHAP Feature Attribution Breakdown")
                        st.caption(
                            "Quantifies the mathematical influence of specific transaction attributes on the model's output."
                        )

                        col_exp1, col_exp2 = st.columns(2)

                        with col_exp1:
                            st.markdown("#### 🔴 Top Risk Factors (Pushing Toward Fraud)")
                            risk_factors = explanation.get("top_risk_factors", [])
                            if risk_factors:
                                risk_df = pd.DataFrame(risk_factors)
                                risk_df.columns = ["Feature", "SHAP Impact (+)", "Direction"]
                                st.dataframe(risk_df, use_container_width=True, hide_index=True)
                            else:
                                st.info("No significant risk-increasing factors detected.")

                        with col_exp2:
                            st.markdown("#### 🟢 Top Protective Factors (Confirming Legitimacy)")
                            prot_factors = explanation.get("top_protective_factors", [])
                            if prot_factors:
                                prot_df = pd.DataFrame(prot_factors)
                                prot_df.columns = ["Feature", "SHAP Impact (-)", "Direction"]
                                st.dataframe(prot_df, use_container_width=True, hide_index=True)
                            else:
                                st.info("No protective signals detected.")

                        # Horizontal Bar Chart Visualization
                        all_factors = risk_factors + prot_factors
                        if all_factors:
                            chart_df = pd.DataFrame(all_factors).sort_values(by="shap_value", ascending=True)

                            fig, ax = plt.subplots(figsize=(10, 4.5))
                            colors = ["#22C55E" if v < 0 else "#EF4444" for v in chart_df["shap_value"]]
                            ax.barh(chart_df["feature"], chart_df["shap_value"], color=colors, alpha=0.9)
                            ax.axvline(0, color="#111827", lw=1.2, linestyle="--")
                            ax.set_xlabel("SHAP Impact on Model Log-Odds", fontsize=11, fontweight="bold")
                            ax.set_title(
                                f"Local SHAP Factor Contribution (Fraud Prob: {prob * 100:.2f}%)",
                                fontsize=12,
                                fontweight="bold",
                            )

                            red_patch = mpatches.Patch(color="#EF4444", label="Increases Fraud Risk")
                            green_patch = mpatches.Patch(color="#22C55E", label="Decreases Fraud Risk (Protective)")
                            ax.legend(handles=[red_patch, green_patch], loc="lower right", frameon=True)
                            plt.tight_layout()
                            st.pyplot(fig)

                        st.info(
                            "ℹ️ **SHAP Methodology Note**: SHAP attributions reflect mathematical contribution "
                            "to the tree ensemble's internal decision function. They describe correlations with "
                            "learned training patterns, not real-world causality."
                        )

                    elif response.status_code == 422:
                        err_detail = response.json().get("detail", "Validation error")
                        st.error(f"⚠️ **Input Validation Error (HTTP 422)**: {err_detail}")
                    else:
                        st.error(f"❌ **API Error ({response.status_code})**: {response.text}")

                except httpx.ConnectError:
                    st.error("❌ **Failed to connect to FastAPI backend.** Please verify server status.")
                except httpx.TimeoutException:
                    st.error("⏱️ **Request timed out.** The backend took too long to respond.")
                except Exception as ex:
                    st.error(f"❌ **Unexpected Error**: {str(ex)}")

# =============================================================================
# TAB 2: MODEL PERFORMANCE & ARCHITECTURE
# =============================================================================
with tab_performance:
    st.markdown("### 📊 Model Architecture & Test Evaluation")
    st.caption("Final test performance evaluated strictly on 56,746 untouched transactions.")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("PR-AUC (Primary)", "0.8137", help="Precision-Recall Area Under Curve")
    with c2:
        st.metric("F1-Score", "0.8503", help="Harmonic mean of precision and recall")
    with c3:
        st.metric("Precision", "98.61%", help="71 TP / (71 TP + 1 FP)")
    with c4:
        st.metric("Recall", "74.74%", help="71 TP / (71 TP + 24 FN)")
    with c5:
        st.metric("ROC-AUC", "0.9762")

    st.markdown("---")
    col_cm, col_specs = st.columns([1, 1])

    with col_cm:
        st.markdown("#### Test Set Confusion Matrix")
        cm_data = pd.DataFrame(
            [
                ["56,650 (Clean)", "1 (False Alarm)"],
                ["24 (Missed)", "71 (Caught)"],
            ],
            index=["Actual Legitimate", "Actual Fraud"],
            columns=["Predicted Legitimate", "Predicted Fraud"],
        )
        st.table(cm_data)
        st.caption("Evaluated at calibrated threshold **0.85** on 56,746 test cases.")

    with col_specs:
        st.markdown("#### Operational Calibration Rationale")
        st.markdown(
            """
            - **Ultra-Low False Positives**: Setting threshold to **0.85** reduced false alarms to **only 1 case** across 56,746 transactions.
            - **High Precision (98.61%)**: Minimizes operational friction for legitimate cardholders.
            - **Robust Detection**: Accurately intercepts **74.74%** of unauthorized transactions.
            """
        )

# =============================================================================
# TAB 3: SYSTEM INSIGHTS & DOCUMENTATION
# =============================================================================
with tab_insights:
    st.markdown("### ℹ️ System Insights & Documentation")

    with st.expander("How does this system work end-to-end?", expanded=True):
        st.markdown(
            """
            1. **Ingestion & Validation**: Raw transaction fields (Time, V1-V28, Amount) are validated via strict Pydantic schemas in FastAPI (`extra='forbid'`).
            2. **Leakage-Safe Preprocessing**:
               - `Time` is transformed into cyclical hour-of-day sine and cosine waves.
               - `Amount` undergoes `log1p` transformation (dropping skewness from 16.98 to 0.16) and `StandardScaler`.
               - `V1-V28` are standardized using parameters fitted exclusively on the training partition.
            3. **XGBoost Inference**: Tuned gradient-boosted trees calculate fraud probabilities.
            4. **Thresholding (0.85)**: Probability is compared against the calibrated operational threshold.
            5. **SHAP Attribution**: `TreeExplainer` decomposes the output into local risk and protective vectors.
            6. **REST Delivery**: FastAPI formats the response into structured JSON and delivers it to the Streamlit UI.
            """
        )

    with st.expander("Operational Risk Tiers Explanation"):
        st.markdown(
            """
            | Risk Tier | Probability Range | Action |
            |:---:|:---:|:---|
            | **Low Risk** | `< 0.30` | Auto-approved. No anomalous behavioral signature detected. |
            | **Medium Risk** | `0.30 – 0.85` | Queued for investigator manual review. Suspicious pattern detected. |
            | **High Risk** | `>= 0.85` | Immediate authorization block. Fraud alert triggered. |

            *Note: Risk tiers represent application-level heuristic operational boundaries for investigator routing, rather than statistically calibrated posterior probabilities.*
            """
        )
