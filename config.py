"""Global configuration for the time series forecasting project.

All high-level knobs controlling data generation, model training, and
hyperparameter search are centralized here so that experiments are easy
to reproduce and modify.
"""

from dataclasses import dataclass


@dataclass
class DataConfig:
    # Total number of time steps in the synthetic series
    length: int = 5000
    # Number of covariate series (including the target)
    n_features: int = 3
    # Frequency of the time index ("H" = hourly)
    freq: str = "H"
    # Train/validation/test split ratios (must sum to <= 1.0)
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    # Look-back window size for the supervised learning problem
    window_size: int = 48
    # Prediction horizon (number of steps ahead)
    horizon: int = 1


@dataclass
class TrainingConfig:
    batch_size: int = 64
    num_epochs: int = 10
    learning_rate: float = 1e-3
    # Preferred device; actual device resolved via utils.get_device
    device: str = "cuda"
    seed: int = 42


@dataclass
class HyperparameterConfig:
    """Grid search spaces for basic hyperparameter tuning.

    The ranges are intentionally small to keep compute time reasonable,
    but still demonstrate time-series cross-validation.
    """

    baseline_hidden_sizes: tuple = (32, 64)
    baseline_num_layers: tuple = (1, 2)

    attention_hidden_sizes: tuple = (32, 64)
    attention_num_layers: tuple = (1, 2)
    attention_num_heads: tuple = (1, 2)  # reserved for future extensions


data_config = DataConfig()
training_config = TrainingConfig()
hyperparam_config = HyperparameterConfig()