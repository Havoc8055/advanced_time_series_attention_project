\"\"\"Utility functions: metrics, device handling, and reproducibility.\"\"\"

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    \"\"\"Set random seeds for reproducibility across common libraries.\"\"\"
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "cuda") -> torch.device:
    \"\"\"Return an appropriate torch.device given a preferred device string.\"\"\"
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred)}