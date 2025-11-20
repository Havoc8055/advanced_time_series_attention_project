import numpy as np

from src.data_generation import generate_synthetic_multivariate_series, train_val_test_split
from src.config import data_config


def test_generate_synthetic_multivariate_series_shapes():
    gts = generate_synthetic_multivariate_series(length=500, n_features=4)
    df = gts.df
    assert len(df) == 500
    # timestamp + 4 features
    assert df.shape[1] == 1 + 4
    assert gts.target_col == "y"
    assert "y" in gts.feature_cols


def test_train_val_test_split_respects_lengths():
    gts = generate_synthetic_multivariate_series(length=1000)
    train_df, val_df, test_df = train_val_test_split(gts.df)
    total = len(train_df) + len(val_df) + len(test_df)
    assert total == 1000
    # Ensure chronological order (last timestamp of each split is increasing)
    assert train_df["timestamp"].max() < val_df["timestamp"].max()
    assert val_df["timestamp"].max() < test_df["timestamp"].max()