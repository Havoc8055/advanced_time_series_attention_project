import torch

from src.data_generation import generate_synthetic_multivariate_series, train_val_test_split
from src.datasets import WindowedTimeSeriesDataset
from src.models import BaselineLSTM, AttentionLSTM


def _make_small_batch():
    gts = generate_synthetic_multivariate_series(length=200, n_features=3)
    train_df, _, _ = train_val_test_split(gts.df)
    ds = WindowedTimeSeriesDataset(train_df, gts.feature_cols, gts.target_col, window_size=24)
    # Take first 8 samples
    X, y = ds.X[:8], ds.y[:8]
    return X, y, len(gts.feature_cols)


def test_baseline_lstm_forward_shape():
    X, y, input_size = _make_small_batch()
    model = BaselineLSTM(input_size=input_size, hidden_size=16, num_layers=1)
    preds = model(X)
    assert preds.shape == y.shape


def test_attention_lstm_forward_and_attention_shape():
    X, y, input_size = _make_small_batch()
    model = AttentionLSTM(input_size=input_size, hidden_size=16, num_layers=1)
    preds, attn = model(X, return_attention=True)
    assert preds.shape == y.shape
    # attn: (batch, seq_len)
    assert attn.shape[0] == X.shape[0]
    assert attn.shape[1] == X.shape[1]