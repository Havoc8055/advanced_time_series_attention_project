\"\"\"Synthetic multivariate time series generation.

The goal is to produce a realistic-looking dataset with:

* Long-term **trend** (e.g., gradual increase over time).
* Multiple **seasonalities** (daily and weekly patterns).
* **Noise** and small random shocks.
* Several correlated features, where one feature is the main prediction target.

The dataset is generated fully programmatically so that the project can be
reproduced without any external files.
\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import pandas as pd

from .config import data_config, training_config


@dataclass
class GeneratedTimeSeries:
    \"\"\"Container for the generated dataset.

    Attributes
    ----------
    df : pd.DataFrame
        DataFrame with a `timestamp` column and one column per feature.
        The first feature (\"y\") is treated as the main target.
    target_col : str
        Name of the target column.
    feature_cols : list[str]
        Names of all feature columns (including the target).
    \"\"\"

    df: pd.DataFrame
    target_col: str
    feature_cols: List[str]


def _make_time_index(length: int, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start="2020-01-01", periods=length, freq=freq)


def generate_synthetic_multivariate_series(
    length: int | None = None,
    n_features: int | None = None,
    freq: str | None = None,
    random_state: int | None = None,
) -> GeneratedTimeSeries:
    \"\"\"Generate a synthetic multivariate time series dataset.

    The core target series `y` is built as:

        y[t] = trend[t]
             + daily_seasonality[t]
             + weekly_seasonality[t]
             + nonlinear_component[t]
             + noise[t]

    Additional feature series are then derived as noisy, lagged, or scaled
    versions of the target with small independent components. This setup
    mimics correlated real-world signals (e.g., demand and price, or
    sensor readings from nearby devices).

    Parameters
    ----------
    length :
        Number of time steps to generate. Defaults to `data_config.length`.
    n_features :
        Total number of features to generate (including the target). The first
        column is always the target. Defaults to `data_config.n_features`.
    freq :
        A pandas frequency string (\"H\" = hourly, \"D\" = daily, etc.).
        Defaults to `data_config.freq`.
    random_state :
        Optional integer seed for NumPy's RNG.

    Returns
    -------
    GeneratedTimeSeries
        A dataclass containing the DataFrame and metadata.
    \"\"\"

    if length is None:
        length = data_config.length
    if n_features is None:
        n_features = data_config.n_features
    if freq is None:
        freq = data_config.freq

    seed = training_config.seed if random_state is None else int(random_state)
    rng = np.random.default_rng(seed)

    t = np.arange(length, dtype=float)
    time_index = _make_time_index(length, freq=freq)

    # Long-term trend: slow exponential / linear growth
    trend = 0.0005 * t ** 1.1

    # Daily seasonality (24-hour period if freq="H")
    daily_period = 24.0 if freq == "H" else 7.0
    daily = 0.8 * np.sin(2 * np.pi * t / daily_period)

    # Weekly seasonality (24*7 period for hourly data, or 30 for generic monthly-ish pattern)
    weekly_period = 24.0 * 7.0 if freq == "H" else 30.0
    weekly = 1.2 * np.sin(2 * np.pi * t / weekly_period + 0.5)

    # Nonlinear component to make the pattern less trivial
    nonlinear = 0.3 * np.sin(2 * np.pi * t / (daily_period * 1.5)) * np.sign(
        np.sin(2 * np.pi * t / weekly_period)
    )

    # Random noise with occasional larger shocks
    noise = rng.normal(0, 0.5, size=length)
    shock_indices = rng.choice(length, size=max(5, length // 200), replace=False)
    noise[shock_indices] += rng.normal(0, 3.0, size=shock_indices.shape[0])

    y = trend + daily + weekly + nonlinear + noise

    data = {"timestamp": time_index, "y": y}

    # Additional correlated features
    for i in range(1, n_features):
        # Different combinations of lagging, scaling and independent noise
        lag = rng.integers(1, 24)
        scale = rng.uniform(0.5, 1.5)
        independent = rng.normal(0, 0.3, size=length)

        shifted = np.roll(y, lag)
        shifted[:lag] = y[:lag]  # avoid leakage from the end

        feature = scale * shifted + 0.3 * trend + independent
        data[f"x{i}"] = feature

    df = pd.DataFrame(data)
    feature_cols = [c for c in df.columns if c != "timestamp"]
    target_col = "y"

    return GeneratedTimeSeries(df=df, target_col=target_col, feature_cols=feature_cols)


def train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    \"\"\"Split the time series into train/validation/test segments.

    This split **preserves temporal order** and therefore avoids data leakage.
    \"\"\"

    if train_ratio is None:
        train_ratio = data_config.train_ratio
    if val_ratio is None:
        val_ratio = data_config.val_ratio

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)

    return train_df, val_df, test_df


if __name__ == "__main__":  # manual smoke test
    gts = generate_synthetic_multivariate_series()
    print(gts.df.head())
    print("Shape:", gts.df.shape)