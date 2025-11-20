# Advanced Time Series Forecasting with Deep Learning and Attention Mechanisms

This repository implements an end‑to‑end project for **multivariate time series forecasting** with deep learning and
**attention mechanisms**. It is designed as a clean, self‑contained GitHub project that can be cloned and run with
minimal effort.

## Objectives

1. Programmatically generate a multivariate time series dataset with **trend**, **multiple seasonalities** and **noise**.
2. Implement a deep learning forecasting model (PyTorch LSTM) with an **attention mechanism**.
3. Implement a strong **baseline LSTM** model (without attention) and compare performance.
4. Perform **time‑series‑appropriate cross‑validation** (expanding window) for basic hyperparameter tuning.
5. Visualize and interpret **attention weights** to understand which time steps influence predictions.

## Project Structure

```text
havoc8055-advanced_time_series_attention_project/
├── README.md
├── LICENSE
├── requirements.txt
├── run_experiment.py
├── src
│   ├── __init__.py
│   ├── config.py
│   ├── data_generation.py
│   ├── datasets.py
│   ├── models.py
│   ├── train.py
│   ├── utils.py
│   └── visualize_attention.py
├── report
│   └── technical_report.md
└── tests
    ├── test_data_generation.py
    └── test_models_forward.py
```

## Quick Start

1. **Create and activate a virtual environment** (recommended):

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

3. **Run the full experiment** (data generation, training, evaluation, attention visuals):

Option A – via convenience script:

```bash
python run_experiment.py
```

Option B – as a module:

```bash
python -m src.train
```

This will:

- Generate a synthetic multivariate time series with multiple seasonalities and long‑term trend.
- Window and normalize the data for supervised learning.
- Train a **baseline LSTM** and an **attention‑based LSTM**.
- Perform a small hyperparameter search with **time‑series cross‑validation**.
- Evaluate both models (MAE, RMSE) on a held‑out test set.
- Save metrics and attention arrays in an `artifacts/` folder and display example plots.

## Running Tests

To run the basic sanity‑check test suite:

```bash
pytest
```

The tests validate that:

- The data generation and splitting functions run and return correctly‑shaped outputs.
- Both the baseline LSTM and attention LSTM can perform a forward pass on a small batch.

## Interpreting Attention

The attention‑based LSTM returns attention weights over the input window. The helper functions in
`src/visualize_attention.py` provide:

- A **heatmap** of attention weights over time.
- A combined **line + bar plot** overlaying the input series and attention weights.

These plots make it possible to see whether the model is focusing on:

- Recent history,
- Daily / weekly seasonal lags,
- Or particular shocks or anomalies.

## Reproducibility

- Global configuration (data length, window size, learning rate, etc.) is centralized in `src/config.py`.
- A fixed random seed is set in `src/utils.py` to keep runs as reproducible as possible across machines,
  subject to hardware and library versions.

## Notes

- This project is self‑contained and does **not** require any external datasets.
- You can freely modify the configuration in `src/config.py` to adjust sequence length, number of features,
  or model hyperparameters if you wish to extend the work.