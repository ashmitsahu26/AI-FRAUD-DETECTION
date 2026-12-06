"""
Pydantic schemas for the AI Financial Fraud Detection System API.
Provides strict validation for the 30 raw input features, structured SHAP explanations,
and health diagnostics.
"""

from typing import List, Literal
from pydantic import BaseModel, Field, ConfigDict


class TransactionInput(BaseModel):
    """
    Schema for a single financial transaction.
    Requires exactly the 30 raw features present in the training data:
    - Time: Seconds elapsed since the first transaction in the dataset.
    - V1 to V28: Anonymized PCA components representing transaction behavior.
    - Amount: Transaction amount in transaction currency (must be >= 0).
    """
    model_config = ConfigDict(extra="forbid")

    Time: float = Field(..., description="Seconds elapsed since the first recorded transaction in the dataset.")
    V1: float = Field(..., description="Anonymized PCA component 1.")
    V2: float = Field(..., description="Anonymized PCA component 2.")
    V3: float = Field(..., description="Anonymized PCA component 3.")
    V4: float = Field(..., description="Anonymized PCA component 4.")
    V5: float = Field(..., description="Anonymized PCA component 5.")
    V6: float = Field(..., description="Anonymized PCA component 6.")
    V7: float = Field(..., description="Anonymized PCA component 7.")
    V8: float = Field(..., description="Anonymized PCA component 8.")
    V9: float = Field(..., description="Anonymized PCA component 9.")
    V10: float = Field(..., description="Anonymized PCA component 10.")
    V11: float = Field(..., description="Anonymized PCA component 11.")
    V12: float = Field(..., description="Anonymized PCA component 12.")
    V13: float = Field(..., description="Anonymized PCA component 13.")
    V14: float = Field(..., description="Anonymized PCA component 14.")
    V15: float = Field(..., description="Anonymized PCA component 15.")
    V16: float = Field(..., description="Anonymized PCA component 16.")
    V17: float = Field(..., description="Anonymized PCA component 17.")
    V18: float = Field(..., description="Anonymized PCA component 18.")
    V19: float = Field(..., description="Anonymized PCA component 19.")
    V20: float = Field(..., description="Anonymized PCA component 20.")
    V21: float = Field(..., description="Anonymized PCA component 21.")
    V22: float = Field(..., description="Anonymized PCA component 22.")
    V23: float = Field(..., description="Anonymized PCA component 23.")
    V24: float = Field(..., description="Anonymized PCA component 24.")
    V25: float = Field(..., description="Anonymized PCA component 25.")
    V26: float = Field(..., description="Anonymized PCA component 26.")
    V27: float = Field(..., description="Anonymized PCA component 27.")
    V28: float = Field(..., description="Anonymized PCA component 28.")
    Amount: float = Field(..., ge=0.0, description="Transaction monetary value (must be non-negative).")

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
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
        }
    )


class RiskFactor(BaseModel):
    """
    Representation of a single feature's local SHAP contribution.
    """
    feature: str = Field(..., description="Engineered feature name.")
    shap_value: float = Field(..., description="SHAP attribution value (impact on model log-odds).")
    direction: Literal["increases_risk", "decreases_risk"] = Field(
        ..., description="Directional effect on fraud probability."
    )


class ExplanationResponse(BaseModel):
    """
    Structured breakdown of local SHAP attributions.
    """
    top_risk_factors: List[RiskFactor] = Field(
        ..., description="Top features contributing positively to fraud risk (highest impact first)."
    )
    top_protective_factors: List[RiskFactor] = Field(
        ..., description="Top features contributing negatively to fraud risk (protective signals)."
    )


class PredictionResponse(BaseModel):
    """
    Complete inference and explanation response for a single transaction.
    """
    prediction: Literal["Fraud", "Legitimate"] = Field(
        ..., description="Binary classification outcome at the operational threshold."
    )
    fraud_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Estimated probability of fraudulent activity."
    )
    threshold: float = Field(
        default=0.85, description="Decision threshold applied to the predicted probability."
    )
    risk_level: Literal["Low", "Medium", "High"] = Field(
        ..., description="Operational triage tier based on application-level risk boundaries."
    )
    explanation: ExplanationResponse = Field(
        ..., description="SHAP-based local explainability payload."
    )


class RootResponse(BaseModel):
    """
    Root endpoint service identification response.
    """
    application: str = Field(default="AI Financial Fraud Detection System")
    status: str = Field(default="running")
    version: str = Field(default="1.0")


class HealthResponse(BaseModel):
    """
    System and model artifact healthcheck response.
    """
    status: Literal["healthy", "degraded", "unhealthy"] = Field(
        ..., description="Overall health state of the ML service."
    )
    model_loaded: bool = Field(..., description="Indicates whether the trained pipeline is loaded.")
    preprocessor_loaded: bool = Field(..., description="Indicates whether the preprocessor is loaded.")
    shap_available: bool = Field(..., description="Indicates whether the SHAP TreeExplainer is operational.")
