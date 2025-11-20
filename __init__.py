"""Source package for the advanced time series forecasting project.

This package groups together configuration, data generation, dataset
construction, model definitions, training logic, utilities, and
visualization helpers.

Typical usage from the project root:

    python -m src.train
"""

from . import config, data_generation, datasets, models, train, utils, visualize_attention

__all__ = [
    "config",
    "data_generation",
    "datasets",
    "models",
    "train",
    "utils",
    "visualize_attention",
]