\"\"\"Dataset utilities for windowing the time series for supervised learning.\"\"\"

from __future__ import annotations

from typing import Tuple, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import data_config


class WindowedTimeSeriesDataset(Dataset):
    \"\"\"Turn a multivariate time series into (window, target) pairs.

    Each sample consists of a contiguous window of length `window_size`
    over all feature columns, and a target value `horizon` steps ahead.
    \"\"\"

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        target_col: str,
        window_size: int | None = None,
        horizon: int | None = None,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.window_size = window_size or data_config.window_size
        self.horizon = horizon or data_config.horizon
        self.feature_cols = list(feature_cols)
        self.target_col = target_col

        values = df[self.feature_cols].values.astype("float32")
        self.raw_values = values

        if normalize:
            self.mean = values.mean(axis=0, keepdims=True)
            self.std = values.std(axis=0, keepdims=True) + 1e-8
            values = (values - self.mean) / self.std
        else:
            self.mean = None
            self.std = None

        self.values = values
        self.target_index = self.feature_cols.index(target_col)

        self._build_windows()

    def _build_windows(self) -> None:
        X, y = [], []
        T = len(self.values)
        for t in range(self.window_size, T - self.horizon + 1):
            window = self.values[t - self.window_size : t]
            target = self.values[t + self.horizon - 1, self.target_index]
            X.append(window)
            y.append(target)

        self.X = torch.from_numpy(np.stack(X, axis=0))  # (N, window_size, n_features)
        self.y = torch.from_numpy(np.array(y, dtype="float32"))  # (N,)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]