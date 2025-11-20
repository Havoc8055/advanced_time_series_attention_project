\"\"\"Training script, time-series cross-validation, and hyperparameter tuning.

Run this file as a module:

    python -m src.train

or use the convenience wrapper:

    python run_experiment.py
\"\"\"

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Type

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .config import data_config, training_config, hyperparam_config
from .data_generation import (
    GeneratedTimeSeries,
    generate_synthetic_multivariate_series,
    train_val_test_split,
)
from .datasets import WindowedTimeSeriesDataset
from .models import BaselineLSTM, AttentionLSTM
from .utils import set_seed, get_device, evaluate_predictions
from . import visualize_attention


ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


def make_datasets() -> Tuple[WindowedTimeSeriesDataset, WindowedTimeSeriesDataset, WindowedTimeSeriesDataset]:
    \"\"\"Generate synthetic data and prepare train/val/test datasets.\"\"\"
    gts: GeneratedTimeSeries = generate_synthetic_multivariate_series()
    train_df, val_df, test_df = train_val_test_split(gts.df)

    train_dataset = WindowedTimeSeriesDataset(
        train_df, feature_cols=gts.feature_cols, target_col=gts.target_col
    )

    # Use the same normalization stats for val/test by reusing train_dataset's mean/std
    def _make_dataset_from_df(df):
        ds = WindowedTimeSeriesDataset(
            df,
            feature_cols=gts.feature_cols,
            target_col=gts.target_col,
            normalize=False,
        )
        # Apply train statistics
        values = (ds.raw_values - train_dataset.mean) / train_dataset.std
        ds.values = values
        ds.mean = train_dataset.mean
        ds.std = train_dataset.std
        ds._build_windows()
        return ds

    val_dataset = _make_dataset_from_df(val_df)
    test_dataset = _make_dataset_from_df(test_df)

    return train_dataset, val_dataset, test_dataset


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    criterion: nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    for X, y in loader:
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        preds = model(X)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)

    return total_loss / len(loader.dataset)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)
            preds = model(X)
            loss = criterion(preds, y)
            total_loss += loss.item() * X.size(0)

            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, y_true, y_pred


def time_series_cv_splits(
    n_samples: int, n_folds: int = 3, min_train_size: int = 200
) -> List[Tuple[np.ndarray, np.ndarray]]:
    \"\"\"Expanding-window cross-validation splits for time series.

    Returns a list of (train_indices, val_indices) pairs, where indices are
    integer positions into the windowed dataset. Each fold moves the validation
    window forward in time.
    \"\"\"

    indices = np.arange(n_samples)
    fold_sizes = np.linspace(min_train_size, n_samples - 1, num=n_folds + 1, dtype=int)

    splits = []
    for i in range(n_folds):
        train_end = fold_sizes[i]
        val_end = fold_sizes[i + 1]
        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        if len(val_idx) == 0:
            continue
        splits.append((train_idx, val_idx))
    return splits


def grid_search_time_series(
    model_class: Type[nn.Module],
    param_grid: Dict[str, List],
    train_dataset: WindowedTimeSeriesDataset,
    device: torch.device,
) -> Dict:
    \"\"\"Very small grid search using time-series cross-validation.

    The function returns a dictionary with the best parameters and the
    corresponding average validation RMSE across folds.
    \"\"\"

    from itertools import product

    cv_splits = time_series_cv_splits(len(train_dataset), n_folds=3)

    def _make_loader(dataset_subset):
        return DataLoader(dataset_subset, batch_size=training_config.batch_size, shuffle=False)

    criterion = nn.MSELoss()

    best_rmse = float("inf")
    best_params = None

    all_param_names = sorted(param_grid.keys())
    all_values = [param_grid[k] for k in all_param_names]

    for values in product(*all_values):
        params = dict(zip(all_param_names, values))
        fold_rmses = []

        for train_idx, val_idx in cv_splits:
            train_subset = Subset(train_dataset, train_idx)
            val_subset = Subset(train_dataset, val_idx)

            train_loader = _make_loader(train_subset)
            val_loader = _make_loader(val_subset)

            model = model_class(
                input_size=len(train_dataset.feature_cols), **params
            ).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=training_config.learning_rate)

            # Short training per fold to keep runtime reasonable
            for epoch in range(3):
                train_one_epoch(model, train_loader, optimizer, device, criterion)

            _, y_true, y_pred = evaluate_model(model, val_loader, device, criterion)
            metrics = evaluate_predictions(y_true, y_pred)
            fold_rmses.append(metrics["RMSE"])

        avg_rmse = float(np.mean(fold_rmses))
        print(f"Params {params} -> CV RMSE={avg_rmse:.4f}")
        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_params = params

    return {"best_params": best_params, "best_rmse": best_rmse}


def run_experiment() -> None:
    \"\"\"Run the full experiment: data gen, training, evaluation, attention plots.\"\"\"
    set_seed(training_config.seed)
    device = get_device(training_config.device)
    print(f"Using device: {device}")

    train_dataset, val_dataset, test_dataset = make_datasets()
    input_size = len(train_dataset.feature_cols)

    train_loader = DataLoader(train_dataset, batch_size=training_config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=training_config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=training_config.batch_size, shuffle=False)

    criterion = nn.MSELoss()

    # --------------------------
    # Baseline LSTM with grid search
    # --------------------------
    print("\n=== Baseline LSTM grid search ===")
    baseline_grid = {
        "hidden_size": list(hyperparam_config.baseline_hidden_sizes),
        "num_layers": list(hyperparam_config.baseline_num_layers),
    }
    baseline_search = grid_search_time_series(BaselineLSTM, baseline_grid, train_dataset, device)
    print("Best baseline params:", baseline_search)

    baseline_model = BaselineLSTM(
        input_size=input_size, **baseline_search["best_params"]
    ).to(device)
    optimizer = torch.optim.Adam(baseline_model.parameters(), lr=training_config.learning_rate)

    for epoch in range(training_config.num_epochs):
        loss = train_one_epoch(baseline_model, train_loader, optimizer, device, criterion)
        val_loss, y_true_val, y_pred_val = evaluate_model(baseline_model, val_loader, device, criterion)
        print(
            f"[Baseline] Epoch {epoch+1}/{training_config.num_epochs} "
            f"train_loss={loss:.4f} val_loss={val_loss:.4f}"
        )

    _, y_true_test, y_pred_test = evaluate_model(baseline_model, test_loader, device, criterion)
    baseline_metrics = evaluate_predictions(y_true_test, y_pred_test)
    print("\nBaseline test metrics:", baseline_metrics)

    # --------------------------
    # Attention LSTM with grid search
    # --------------------------
    print("\n=== Attention LSTM grid search ===")
    attention_grid = {
        "hidden_size": list(hyperparam_config.attention_hidden_sizes),
        "num_layers": list(hyperparam_config.attention_num_layers),
    }
    attention_search = grid_search_time_series(AttentionLSTM, attention_grid, train_dataset, device)
    print("Best attention params:", attention_search)

    attention_model = AttentionLSTM(
        input_size=input_size, **attention_search["best_params"]
    ).to(device)
    optimizer_attn = torch.optim.Adam(attention_model.parameters(), lr=training_config.learning_rate)

    for epoch in range(training_config.num_epochs):
        loss = train_one_epoch(attention_model, train_loader, optimizer_attn, device, criterion)
        val_loss, y_true_val, y_pred_val = evaluate_model(attention_model, val_loader, device, criterion)
        print(
            f"[Attention] Epoch {epoch+1}/{training_config.num_epochs} "
            f"train_loss={loss:.4f} val_loss={val_loss:.4f}"
        )

    _, y_true_test_attn, y_pred_test_attn = evaluate_model(attention_model, test_loader, device, criterion)
    attention_metrics = evaluate_predictions(y_true_test_attn, y_pred_test_attn)
    print("\nAttention model test metrics:", attention_metrics)

    # --------------------------
    # Compare and save metrics
    # --------------------------
    metrics_path = ARTIFACT_DIR / "metrics.txt"
    with metrics_path.open("w") as f:
        f.write("Baseline LSTM metrics:\n")
        f.write(str(baseline_metrics) + "\n\n")
        f.write("Attention LSTM metrics:\n")
        f.write(str(attention_metrics) + "\n")

    print(f"Saved metrics to {metrics_path}")

    # --------------------------
    # Extract and visualize attention for one batch
    # --------------------------
    attention_model.eval()
    example_batch = next(iter(test_loader))
    X_example, y_example = example_batch
    X_example = X_example.to(device)

    with torch.no_grad():
        preds, attn_weights = attention_model(X_example, return_attention=True)

    # Convert to numpy
    attn_np = attn_weights.cpu().numpy()
    # For visualization, use the target feature from the first example in the batch
    window_values = X_example[0, :, train_dataset.target_index].cpu().numpy()

    np.save(ARTIFACT_DIR / "attention_weights.npy", attn_np)
    np.save(ARTIFACT_DIR / "example_window_values.npy", window_values)

    # Also create example plots
    visualize_attention.plot_attention_heatmap(attn_np, title="Attention weights for example window")
    visualize_attention.plot_series_with_attention(
        window_values, attn_np, title="Series + attention overlay"
    )

    print("Saved attention arrays and generated plots.")


if __name__ == "__main__":
    run_experiment()