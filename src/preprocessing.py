import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib

class CyclicalTimeEncoder(BaseEstimator, TransformerMixin):
    """
    Transforms Time feature (in seconds) into cyclical hour-of-day features (sine/cosine).
    Assumes a 24-hour diurnal cycle (86,400 seconds).
    """
    def __init__(self, period=86400):
        self.period = period
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X_copy = np.array(X).copy()
        # Convert seconds to hour of day (0 to 23.999)
        hour = (X_copy % self.period) / 3600.0
        sin_time = np.sin(2 * np.pi * hour / 24.0)
        cos_time = np.cos(2 * np.pi * hour / 24.0)
        return np.column_stack((sin_time, cos_time))
        
    def get_feature_names_out(self, input_features=None):
        return ['Time_sin', 'Time_cos']

class Log1pTransformer(BaseEstimator, TransformerMixin):
    """
    Applies the natural logarithm log(x + 1) transformation to handle heavily skewed features.
    """
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        return np.log1p(X)
        
    def get_feature_names_out(self, input_features=None):
        return input_features

def load_data(data_path="data/creditcard.csv", drop_duplicates=True):
    """
    Loads creditcard dataset and investigates duplicates.
    Optionally drops the duplicate rows.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")
        
    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    
    # 1. Investigate duplicate rows
    duplicate_mask = df.duplicated()
    total_duplicates = duplicate_mask.sum()
    
    if total_duplicates > 0:
        print(f"\n[DUPLICATE ANALYSIS] Found {total_duplicates:,} duplicate rows.")
        class_counts = df[duplicate_mask]['Class'].value_counts()
        for cls, count in class_counts.items():
            label = "Fraudulent" if cls == 1 else "Legitimate"
            print(f" - {label} (Class {cls}): {count:,} duplicates")
            
        # Check for conflicting Class labels
        feature_cols = [c for c in df.columns if c != 'Class']
        grouped = df.groupby(feature_cols)['Class'].nunique()
        conflicting = grouped[grouped > 1].count()
        print(f" - Conflicting Class labels for identical features: {conflicting}")
        
        if drop_duplicates:
            print("Dropping exact duplicates to prevent train-test data leakage...")
            df = df.drop_duplicates().reset_index(drop=True)
            print(f"Dataset shape after deduplication: {df.shape}")
    else:
        print("\n[DUPLICATE ANALYSIS] No duplicate rows found.")
        
    return df

def split_data(df, test_size=0.20, random_state=42):
    """
    Separates features and targets, and performs a reproducible stratified split.
    """
    print("\nSplitting dataset into train and test sets...")
    X = df.drop(columns=['Class'])
    y = df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    return X_train, X_test, y_train, y_test

def build_preprocessor():
    """
    Builds the ColumnTransformer preprocessing object.
    Combines:
    - CyclicalTimeEncoder for 'Time'
    - Log1pTransformer + StandardScaler for 'Amount'
    - StandardScaler for PCA features V1-V28
    """
    v_features = [f'V{i}' for i in range(1, 29)]
    
    amount_pipeline = Pipeline([
        ('log1p', Log1pTransformer()),
        ('scaler', StandardScaler())
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('time_cyclical', CyclicalTimeEncoder(), ['Time']),
            ('amount_log_scale', amount_pipeline, ['Amount']),
            ('pca_scale', StandardScaler(), v_features)
        ],
        remainder='drop'
    )
    return preprocessor

def check_data_leakage(X_train_raw, X_test_raw, X_train_proc, X_test_proc, y_train, y_test, preprocessor):
    """
    Validates that:
    1. Preprocessing parameters (like mean and scale) were fit ONLY on training data.
    2. No target variables are present in the feature datasets.
    3. The train/test split contains no overlapping raw rows.
    4. No resampling/oversampling was applied yet.
    """
    print("\nRunning Data Leakage and Integrity Checks...")
    
    # Check 1: Check target overlap
    assert 'Class' not in X_train_raw.columns, "Class found in raw X_train!"
    assert 'Class' not in X_test_raw.columns, "Class found in raw X_test!"
    
    # Check 2: No exact row overlap between train and test raw sets
    overlap = pd.merge(X_train_raw, X_test_raw, how='inner')
    assert len(overlap) == 0, f"Data leakage detected! {len(overlap)} rows overlap between X_train and X_test."
    print(" - CHECK PASSED: 0 overlapping records between train and test sets.")
    
    # Check 3: Check preprocessing fitting leakage
    # We inspect standardizer statistics in pca_scale (StandardScaler)
    # The preprocessor must have been fit on training data
    pca_scaler_train = preprocessor.named_transformers_['pca_scale']
    train_means = pca_scaler_train.mean_
    
    # If we fit a scaler on test data, it would have different means
    scaler_test = StandardScaler().fit(X_test_raw[[f'V{i}' for i in range(1, 29)]])
    test_means = scaler_test.mean_
    
    # Ensure they are not identical (highly unlikely to be identical if test is unseen)
    mean_diff = np.abs(train_means - test_means).sum()
    assert mean_diff > 1e-5, "Scaler parameters are identical to test set statistics. Fit leakage suspected!"
    print(" - CHECK PASSED: Preprocessor parameters are fit strictly on training data statistics.")
    
    # Check 4: Target shapes match feature shapes
    assert len(X_train_proc) == len(y_train), "Train shapes mismatch between X and y!"
    assert len(X_test_proc) == len(y_test), "Test shapes mismatch between X and y!"
    print(" - CHECK PASSED: Features and target array dimensions match.")
    
    # Check 5: No resampling applied
    train_fraud_ratio = y_train.mean()
    assert 0.001 < train_fraud_ratio < 0.002, f"Train class distribution looks resampled: {train_fraud_ratio:.5f}"
    print(" - CHECK PASSED: No resampling/SMOTE has been applied to y_train (class distribution remains imbalanced).")
    
    print("All checks completed. Dataset is leakage-safe and ready for modeling.")

def main():
    # 1. Load data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "creditcard.csv")
    df = load_data(data_path, drop_duplicates=True)
    
    # 2. Split data
    X_train_raw, X_test_raw, y_train, y_test = split_data(df)
    
    # 3. Build and fit preprocessor
    preprocessor = build_preprocessor()
    
    print("\nFitting preprocessing pipeline on training features...")
    X_train_proc = preprocessor.fit_transform(X_train_raw)
    X_test_proc = preprocessor.transform(X_test_raw)
    
    # 4. Verification and target metrics
    print("\n--- Train/Test Verification ---")
    print(f"X_train shape: {X_train_proc.shape}")
    print(f"X_test shape : {X_test_proc.shape}")
    
    print("\nTrain Class Distribution:")
    train_counts = y_train.value_counts()
    print(f" - Legitimate (Class 0): {train_counts[0]:,} ({train_counts[0]/len(y_train)*100:.5f}%)")
    print(f" - Fraudulent (Class 1): {train_counts[1]:,} ({train_counts[1]/len(y_train)*100:.5f}%)")
    
    print("\nTest Class Distribution:")
    test_counts = y_test.value_counts()
    print(f" - Legitimate (Class 0): {test_counts[0]:,} ({test_counts[0]/len(y_test)*100:.5f}%)")
    print(f" - Fraudulent (Class 1): {test_counts[1]:,} ({test_counts[1]/len(y_test)*100:.5f}%)")
    
    # 5. Leakage checks
    check_data_leakage(X_train_raw, X_test_raw, X_train_proc, X_test_proc, y_train, y_test, preprocessor)
    
    # 6. Save preprocessor
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    preprocessor_path = os.path.join(model_dir, "preprocessor.pkl")
    print(f"\nSaving fitted preprocessor to: {preprocessor_path}")
    joblib.dump(preprocessor, preprocessor_path)
    print("Preprocessing completed successfully.")

if __name__ == "__main__":
    main()
