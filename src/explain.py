import os
import sys
import numpy as np
import pandas as pd
import shap
import joblib
import json

# Add current working directory to sys.path
sys.path.append(os.getcwd())

def get_explainer(model_pipeline):
    """
    Returns a SHAP TreeExplainer built on the fitted XGBoost classifier from the pipeline.
    """
    classifier = model_pipeline.named_steps['classifier']
    explainer = shap.TreeExplainer(classifier)
    return explainer

def get_processed_feature_names(model_pipeline):
    """
    Extracts and cleans the feature names output by the preprocessor step in the pipeline.
    """
    preprocessor = model_pipeline.named_steps['preprocessor']
    raw_names = preprocessor.get_feature_names_out()
    
    # Clean prefixes like 'time_cyclical__Time_sin' -> 'Time_sin'
    cleaned_names = []
    for name in raw_names:
        if '__' in name:
            cleaned_names.append(name.split('__')[1])
        else:
            cleaned_names.append(name)
    return cleaned_names

def explain_transaction(processed_transaction, model_pipeline, explainer, threshold=0.85):
    """
    Explains a single preprocessed transaction using SHAP.
    Accepts a 1D numpy array representing the preprocessed transaction features (length 31).
    Returns a structured dictionary (JSON-friendly) summarizing risk and protective factors.
    """
    classifier = model_pipeline.named_steps['classifier']
    feature_names = get_processed_feature_names(model_pipeline)
    
    # Reshape processed transaction to 2D array
    x_2d = processed_transaction.reshape(1, -1)
    
    # Compute predicted probability and prediction class
    prob = float(classifier.predict_proba(x_2d)[0, 1])
    prediction = "Fraud" if prob >= threshold else "Legitimate"
    
    # Calculate SHAP values (log-odds impact)
    shap_vals = explainer.shap_values(x_2d)[0]
    
    # Separate features into risk and protective groups
    risk_factors = []
    protective_factors = []
    shap_dict = {}
    
    for feat_name, shap_val in zip(feature_names, shap_vals):
        shap_val = float(shap_val)
        shap_dict[feat_name] = shap_val
        if shap_val > 0:
            risk_factors.append({
                "feature": feat_name,
                "shap_value": shap_val,
                "direction": "increases_risk"
            })
        elif shap_val < 0:
            protective_factors.append({
                "feature": feat_name,
                "shap_value": shap_val,
                "direction": "decreases_risk"
            })
            
    # Sort factors by magnitude (highest impact first)
    risk_factors = sorted(risk_factors, key=lambda x: x['shap_value'], reverse=True)
    protective_factors = sorted(protective_factors, key=lambda x: x['shap_value'])
    
    return {
        "fraud_probability": prob,
        "prediction": prediction,
        "threshold": threshold,
        "top_risk_factors": risk_factors,
        "protective_factors": protective_factors,
        "shap_values": shap_dict
    }

def main():
    # Helper execution test
    model_path = "models/final_model.pkl"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please run src/train.py first.")
        sys.exit(1)
        
    print(f"Loading final pipeline from: {model_path}")
    pipeline = joblib.load(model_path)
    
    print("Building SHAP TreeExplainer...")
    explainer = get_explainer(pipeline)
    
    print("Extracting feature names...")
    feature_names = get_processed_feature_names(pipeline)
    print(f"Found {len(feature_names)} processed features: {feature_names[:5]}... {feature_names[-5:]}")
    
    # Save a configuration artifact for explainability mapping
    shap_config = {
        "model_path": model_path,
        "feature_names": feature_names,
        "explainer_type": "TreeExplainer",
        "saved_date": datetime_now_string()
    }
    
    config_path = "models/shap_config.json"
    with open(config_path, "w") as f:
        json.dump(shap_config, f, indent=4)
    print(f"Saved SHAP configuration at: {config_path}")

def datetime_now_string():
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

if __name__ == "__main__":
    main()
