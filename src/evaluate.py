import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve
)

def evaluate_predictions(y_true, y_pred, y_prob=None):
    """
    Computes all standard classification metrics, confusion matrix, and splits metrics.
    """
    metrics = {}
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics['tn'] = int(tn)
    metrics['fp'] = int(fp)
    metrics['fn'] = int(fn)
    metrics['tp'] = int(tp)
    metrics['confusion_matrix'] = cm.tolist()
    
    # Probability metrics
    if y_prob is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        metrics['pr_auc'] = average_precision_score(y_true, y_prob)
    else:
        metrics['roc_auc'] = np.nan
        metrics['pr_auc'] = np.nan
        
    return metrics

def run_threshold_analysis(y_true, y_prob, thresholds=None):
    """
    Evaluates predictions across different classification thresholds.
    """
    if thresholds is None:
        thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
        
    results = []
    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        metrics = evaluate_predictions(y_true, y_pred, y_prob)
        results.append({
            'threshold': th,
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
            'fp': metrics['fp'],
            'fn': metrics['fn'],
            'tp': metrics['tp'],
            'tn': metrics['tn']
        })
    return pd.DataFrame(results)

def plot_curves(y_true, y_prob, model_name="Model", save_dir=None):
    """
    Generates and optionally saves Precision-Recall and ROC curves for a model.
    """
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot PR Curve
    axes[0].plot(recall, precision, color='blue', lw=2, label=f'PR-AUC = {pr_auc:.4f}')
    axes[0].set_xlabel('Recall (True Positive Rate)', fontsize=12)
    axes[0].set_ylabel('Precision (Positive Predictive Value)', fontsize=12)
    axes[0].set_title(f'{model_name} Precision-Recall Curve', fontsize=14, fontweight='bold')
    axes[0].set_xlim([0.0, 1.05])
    axes[0].set_ylim([0.0, 1.05])
    axes[0].legend(loc="lower left")
    
    # Plot ROC Curve
    axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC-AUC = {roc_auc:.4f}')
    axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[1].set_xlabel('False Positive Rate', fontsize=12)
    axes[1].set_ylabel('True Positive Rate', fontsize=12)
    axes[1].set_title(f'{model_name} ROC Curve', fontsize=14, fontweight='bold')
    axes[1].set_xlim([0.0, 1.05])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].legend(loc="lower right")
    
    plt.tight_layout()
    if save_dir:
        import os
        os.makedirs(save_dir, exist_ok=True)
        plot_path = os.path.join(save_dir, f"{model_name.lower().replace(' ', '_')}_curves.png")
        plt.savefig(plot_path)
        print(f"Saved performance curves for {model_name} at: {plot_path}")
    plt.show()
    plt.close()
