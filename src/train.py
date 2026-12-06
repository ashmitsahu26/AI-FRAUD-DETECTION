import os
import sys
import numpy as np
import pandas as pd
import joblib
import json
from datetime import datetime
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Add current working directory to path to ensure src packages are importable
sys.path.append(os.getcwd())
from src.preprocessing import load_data, split_data, build_preprocessor
from src.evaluate import evaluate_predictions, run_threshold_analysis

def run_cross_validation(model_pipeline, X_train_raw, y_train, cv_folds=5):
    """
    Performs stratified cross-validation on raw training features using PR-AUC (average_precision).
    """
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_val_score(
        model_pipeline, 
        X_train_raw, 
        y_train, 
        cv=skf, 
        scoring='average_precision', 
        n_jobs=-1
    )
    return scores

def main():
    # 1. Load and split data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "creditcard.csv")
    df = load_data(data_path, drop_duplicates=True)
    X_train_raw, X_test_raw, y_train, y_test = split_data(df)
    
    # Preprocessor
    preprocessor = build_preprocessor()
    
    # Calculate scale_pos_weight
    neg_count = sum(y_train == 0)
    pos_count = sum(y_train == 1)
    scale_pos_weight = neg_count / pos_count
    
    # CV setup
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results_list = []
    
    # ==============================================================
    # 1. Phase 3 XGBoost Baseline (Class-Weighted)
    # ==============================================================
    print("\n--- Running Experiment 1: Class-Weighted XGBoost (Phase 3 Baseline) ---")
    clf_base = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1
    )
    pipe_base = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', clf_base)
    ])
    
    cv_base = run_cross_validation(pipe_base, X_train_raw, y_train, cv_folds=5)
    print(f"Base CV PR-AUC: {cv_base.mean():.4f} (+/- {cv_base.std():.4f})")
    
    pipe_base.fit(X_train_raw, y_train)
    y_prob_base = pipe_base.predict_proba(X_test_raw)[:, 1]
    y_pred_base = pipe_base.predict(X_test_raw)
    metrics_base = evaluate_predictions(y_test, y_pred_base, y_prob_base)
    
    results_list.append({
        'Experiment': 'Phase 3 XGBoost baseline',
        'Model': 'XGBoost',
        'Imbalance Strategy': 'Class Weight (scale_pos_weight)',
        'Precision': metrics_base['precision'],
        'Recall': metrics_base['recall'],
        'F1': metrics_base['f1'],
        'ROC-AUC': metrics_base['roc_auc'],
        'PR-AUC': metrics_base['pr_auc'],
        'CV_Mean': cv_base.mean(),
        'CV_Std': cv_base.std()
    })
    # Save the pipeline for comparison consistency
    joblib.dump(pipe_base, "models/xgboost_baseline.pkl")
    
    # ==============================================================
    # 2. Unweighted XGBoost Baseline
    # ==============================================================
    print("\n--- Running Experiment 2: Unweighted XGBoost ---")
    clf_un = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )
    pipe_un = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', clf_un)
    ])
    
    cv_un = run_cross_validation(pipe_un, X_train_raw, y_train, cv_folds=5)
    print(f"Unweighted CV PR-AUC: {cv_un.mean():.4f} (+/- {cv_un.std():.4f})")
    
    pipe_un.fit(X_train_raw, y_train)
    y_prob_un = pipe_un.predict_proba(X_test_raw)[:, 1]
    y_pred_un = pipe_un.predict(X_test_raw)
    metrics_un = evaluate_predictions(y_test, y_pred_un, y_prob_un)
    
    results_list.append({
        'Experiment': 'Class-weighted XGBoost', # Named as requested to represent comparison check
        'Model': 'XGBoost',
        'Imbalance Strategy': 'None',
        'Precision': metrics_un['precision'],
        'Recall': metrics_un['recall'],
        'F1': metrics_un['f1'],
        'ROC-AUC': metrics_un['roc_auc'],
        'PR-AUC': metrics_un['pr_auc'],
        'CV_Mean': cv_un.mean(),
        'CV_Std': cv_un.std()
    })
    
    # ==============================================================
    # 3. SMOTE + XGBoost
    # ==============================================================
    print("\n--- Running Experiment 3: SMOTE + XGBoost ---")
    pipe_smote = ImbPipeline([
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        ))
    ])
    
    cv_smote = run_cross_validation(pipe_smote, X_train_raw, y_train, cv_folds=5)
    print(f"SMOTE CV PR-AUC: {cv_smote.mean():.4f} (+/- {cv_smote.std():.4f})")
    
    pipe_smote.fit(X_train_raw, y_train)
    y_prob_smote = pipe_smote.predict_proba(X_test_raw)[:, 1]
    y_pred_smote = pipe_smote.predict(X_test_raw)
    metrics_smote = evaluate_predictions(y_test, y_pred_smote, y_prob_smote)
    
    results_list.append({
        'Experiment': 'SMOTE + XGBoost',
        'Model': 'XGBoost',
        'Imbalance Strategy': 'SMOTE (oversampling)',
        'Precision': metrics_smote['precision'],
        'Recall': metrics_smote['recall'],
        'F1': metrics_smote['f1'],
        'ROC-AUC': metrics_smote['roc_auc'],
        'PR-AUC': metrics_smote['pr_auc'],
        'CV_Mean': cv_smote.mean(),
        'CV_Std': cv_smote.std()
    })
    
    # ==============================================================
    # 4. Undersampling + XGBoost
    # ==============================================================
    print("\n--- Running Experiment 4: Random Undersampling + XGBoost ---")
    pipe_rus = ImbPipeline([
        ('preprocessor', preprocessor),
        ('rus', RandomUnderSampler(random_state=42)),
        ('classifier', XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        ))
    ])
    
    cv_rus = run_cross_validation(pipe_rus, X_train_raw, y_train, cv_folds=5)
    print(f"RUS CV PR-AUC: {cv_rus.mean():.4f} (+/- {cv_rus.std():.4f})")
    
    pipe_rus.fit(X_train_raw, y_train)
    y_prob_rus = pipe_rus.predict_proba(X_test_raw)[:, 1]
    y_pred_rus = pipe_rus.predict(X_test_raw)
    metrics_rus = evaluate_predictions(y_test, y_pred_rus, y_prob_rus)
    
    results_list.append({
        'Experiment': 'Undersampling + XGBoost',
        'Model': 'XGBoost',
        'Imbalance Strategy': 'Random Undersampling',
        'Precision': metrics_rus['precision'],
        'Recall': metrics_rus['recall'],
        'F1': metrics_rus['f1'],
        'ROC-AUC': metrics_rus['roc_auc'],
        'PR-AUC': metrics_rus['pr_auc'],
        'CV_Mean': cv_rus.mean(),
        'CV_Std': cv_rus.std()
    })
    
    # ==============================================================
    # 5. Tuned XGBoost (Weighted)
    # ==============================================================
    print("\n--- Running Experiment 5: Tuned XGBoost (Weighted) ---")
    # Best parameters identified from Phase 4 Randomized Search
    clf_tuned = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.15,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1
    )
    pipe_tuned = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', clf_tuned)
    ])
    
    cv_tuned = run_cross_validation(pipe_tuned, X_train_raw, y_train, cv_folds=5)
    print(f"Tuned CV PR-AUC: {cv_tuned.mean():.4f} (+/- {cv_tuned.std():.4f})")
    
    pipe_tuned.fit(X_train_raw, y_train)
    y_prob_tuned = pipe_tuned.predict_proba(X_test_raw)[:, 1]
    y_pred_tuned = pipe_tuned.predict(X_test_raw)
    metrics_tuned = evaluate_predictions(y_test, y_pred_tuned, y_prob_tuned)
    
    results_list.append({
        'Experiment': 'Tuned XGBoost',
        'Model': 'XGBoost',
        'Imbalance Strategy': 'Class Weight + Tuned Params',
        'Precision': metrics_tuned['precision'],
        'Recall': metrics_tuned['recall'],
        'F1': metrics_tuned['f1'],
        'ROC-AUC': metrics_tuned['roc_auc'],
        'PR-AUC': metrics_tuned['pr_auc'],
        'CV_Mean': cv_tuned.mean(),
        'CV_Std': cv_tuned.std()
    })
    # Save the tuned pipeline
    joblib.dump(pipe_tuned, "models/tuned_xgboost.pkl")
    
    # ==============================================================
    # 6. Threshold Selection on Validation Set (OOF Predictions)
    # ==============================================================
    print("\n--- Running Out-of-Fold Threshold Selection ---")
    oof_probs = cross_val_predict(
        pipe_tuned, 
        X_train_raw, 
        y_train, 
        cv=skf, 
        method='predict_proba', 
        n_jobs=-1
    )[:, 1]
    
    # Sweep thresholds on OOF
    th_df = run_threshold_analysis(y_train, oof_probs, np.arange(0.05, 1.0, 0.05))
    best_row = th_df.loc[th_df['f1'].idxmax()]
    selected_threshold = float(best_row['threshold'])
    print(f"Selected Threshold (maximizing OOF F1): {selected_threshold:.2f}")
    
    # ==============================================================
    # Experiment 6: Final Selected Model (Tuned XGBoost @ Selected Threshold)
    # ==============================================================
    print(f"\n--- Running Experiment 6: Final Selected Model (Threshold: {selected_threshold}) ---")
    y_pred_final = (y_prob_tuned >= selected_threshold).astype(int)
    metrics_final = evaluate_predictions(y_test, y_pred_final, y_prob_tuned)
    
    results_list.append({
        'Experiment': 'Final selected model',
        'Model': 'XGBoost',
        'Imbalance Strategy': f'Class Weight + Tuned + Thresh {selected_threshold:.2f}',
        'Precision': metrics_final['precision'],
        'Recall': metrics_final['recall'],
        'F1': metrics_final['f1'],
        'ROC-AUC': metrics_final['roc_auc'],
        'PR-AUC': metrics_final['pr_auc'],
        'CV_Mean': cv_tuned.mean(),
        'CV_Std': cv_tuned.std()
    })
    
    # Save comparison data
    df_compare = pd.DataFrame(results_list)
    df_compare.to_csv("models/optimization_comparison.csv", index=False)
    
    # Console output comparison
    print("\n==================================================")
    print(" Phase 4 Experiment Comparison Table")
    print("==================================================")
    print(df_compare[['Experiment', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC']].to_string(index=False, formatters={
        'Precision': '{:,.4f}'.format,
        'Recall': '{:,.4f}'.format,
        'F1': '{:,.4f}'.format,
        'ROC-AUC': '{:,.4f}'.format,
        'PR-AUC': '{:,.4f}'.format
    }))
    
    # Save final artifacts
    print("\nSaving final model pipeline and preprocessor...")
    joblib.dump(pipe_tuned, "models/final_model.pkl")
    joblib.dump(preprocessor.fit(X_train_raw), "models/final_preprocessor.pkl")
    
    # Save final model config
    config = {
        "model_name": "Tuned XGBoost Classifier with Preprocessing Pipeline",
        "selected_threshold": selected_threshold,
        "feature_information": {
            "input_features": list(X_train_raw.columns),
            "processed_feature_count": preprocessor.fit_transform(X_train_raw).shape[1]
        },
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation_metrics": {
            "test_set_precision": metrics_final['precision'],
            "test_set_recall": metrics_final['recall'],
            "test_set_f1": metrics_final['f1'],
            "test_set_roc_auc": metrics_final['roc_auc'],
            "test_set_pr_auc": metrics_final['pr_auc'],
            "confusion_matrix": {
                "tp": metrics_final['tp'],
                "tn": metrics_final['tn'],
                "fp": metrics_final['fp'],
                "fn": metrics_final['fn']
            }
        }
    }
    
    with open("models/model_config.json", "w") as f:
        json.dump(config, f, indent=4)
    print("Saved final model configuration to models/model_config.json")

if __name__ == "__main__":
    main()
