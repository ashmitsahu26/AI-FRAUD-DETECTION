"""
Unit tests for data preprocessing, leakage-safe splitting, and feature transformation.
"""

import os
import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Add repository root to path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.preprocessing import (
    CyclicalTimeEncoder,
    Log1pTransformer,
    load_data,
    split_data,
    build_preprocessor,
)

DATA_PATH = BASE_DIR / "data" / "creditcard.csv"


# -----------------------------------------------------------------------------
# 1. Custom Transformer Unit Tests
# -----------------------------------------------------------------------------
def test_cyclical_time_encoder():
    """Verify that CyclicalTimeEncoder maps seconds to sine/cosine coordinates bounded in [-1, 1]."""
    encoder = CyclicalTimeEncoder(period=86400)
    # Test at 0s (midnight), 43200s (noon), and 86400s (next midnight)
    sample_time = np.array([[0.0], [43200.0], [86400.0]])
    encoded = encoder.transform(sample_time)

    assert encoded.shape == (3, 2)
    # Midnight (hour 0): sin(0) = 0, cos(0) = 1
    assert np.isclose(encoded[0, 0], 0.0, atol=1e-5)
    assert np.isclose(encoded[0, 1], 1.0, atol=1e-5)
    # Noon (hour 12): sin(pi) = 0, cos(pi) = -1
    assert np.isclose(encoded[1, 0], 0.0, atol=1e-5)
    assert np.isclose(encoded[1, 1], -1.0, atol=1e-5)
    # Output feature names
    names = encoder.get_feature_names_out()
    assert names == ["Time_sin", "Time_cos"]


def test_log1p_transformer():
    """Verify natural logarithm log(x + 1) transformation behavior."""
    transformer = Log1pTransformer()
    sample_amounts = np.array([[0.0], [np.e - 1.0], [99.0]])
    transformed = transformer.transform(sample_amounts)

    assert transformed.shape == (3, 1)
    # log1p(0) = 0
    assert np.isclose(transformed[0, 0], 0.0)
    # log1p(e - 1) = 1
    assert np.isclose(transformed[1, 0], 1.0)
    # log1p(99) = log(100)
    assert np.isclose(transformed[2, 0], np.log(100.0))


# -----------------------------------------------------------------------------
# 2. Dataset Loading & Feature Integrity Tests
# -----------------------------------------------------------------------------
@pytest.mark.skipif(not DATA_PATH.exists(), reason="Raw dataset creditcard.csv not found")
def test_dataset_loading_and_columns():
    """Verify dataset loading, duplicate deduplication, and expected columns."""
    df = load_data(str(DATA_PATH), drop_duplicates=True)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0

    # Verify all 31 original columns exist
    expected_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    assert list(df.columns) == expected_cols

    # Verify no missing values
    assert df.isnull().sum().sum() == 0


def test_load_data_file_not_found():
    """Verify that a nonexistent file path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_data("data/nonexistent_file.csv")


# -----------------------------------------------------------------------------
# 3. Train/Test Partitioning Tests
# -----------------------------------------------------------------------------
def test_split_data():
    """Verify that split_data partitions features and target with stratification."""
    # Synthetic mini dataset
    data = {
        "Time": np.arange(100, dtype=float),
        **{f"V{i}": np.random.randn(100) for i in range(1, 29)},
        "Amount": np.random.uniform(1.0, 500.0, 100),
        "Class": [1] * 10 + [0] * 90,  # 10% fraud rate
    }
    df = pd.DataFrame(data)

    X_train, X_test, y_train, y_test = split_data(df, test_size=0.20, random_state=42)

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert "Class" not in X_train.columns
    assert "Class" not in X_test.columns
    assert len(X_train.columns) == 30
    assert len(X_test.columns) == 30

    # Verify stratified balance in both partitions (10% fraud)
    assert y_train.sum() == 8
    assert y_test.sum() == 2


# -----------------------------------------------------------------------------
# 4. Preprocessing Pipeline Transformation & Output Dimensions
# -----------------------------------------------------------------------------
def test_build_preprocessor_transformation():
    """Verify that the ColumnTransformer accurately outputs 31 engineered features."""
    raw_data = {
        "Time": [100.0, 200.0, 300.0],
        **{f"V{i}": [0.1, -0.2, 0.5] for i in range(1, 29)},
        "Amount": [10.0, 50.0, 0.0],
    }
    raw_df = pd.DataFrame(raw_data)

    preprocessor = build_preprocessor()
    preprocessor.fit(raw_df)
    transformed = preprocessor.transform(raw_df)

    # 31 features expected: Time_sin, Time_cos (2) + Amount (1) + V1-V28 (28)
    assert transformed.shape == (3, 31)
    assert not np.isnan(transformed).any()
