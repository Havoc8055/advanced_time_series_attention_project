\"\"\"Visualization helpers for attention weights and time series.\"\"\"

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt


def plot_attention_heatmap(
    attention_weights: np.ndarray,
    title: str = "Attention over input window",
    x_labels: Optional[Sequence[str]] = None,
) -> None:
    \"\"\"Plot a heatmap of attention weights.

    Parameters
    ----------
    attention_weights:
        Array with shape (batch, seq_len) or (seq_len,). If 2-D, the function
        will plot the first example in the batch.
    title:
        Title for the plot.
    x_labels:
        Optional labels for the time axis (e.g., timestamps).
    \"\"\"

    if attention_weights.ndim == 2:
        attn = attention_weights[0]
    else:
        attn = attention_weights

    seq_len = attn.shape[0]

    fig, ax = plt.subplots()
    ax.imshow(attn[None, :], aspect="auto")
    ax.set_yticks([])
    ax.set_xlabel("Time step in input window")
    ax.set_title(title)

    if x_labels is not None and len(x_labels) == seq_len:
        ax.set_xticks(range(seq_len))
        ax.set_xticklabels(x_labels, rotation=90)

    plt.tight_layout()
    plt.show()


def plot_series_with_attention(
    window_values: np.ndarray,
    attention_weights: np.ndarray,
    title: str = "Target series with attention overlay",
) -> None:
    \"\"\"Plot a single input window and overlay attention weights.

    The time series is shown as a line plot and attention weights as a scaled
    bar plot, so that high-attention time steps stand out visually.
    \"\"\"

    if attention_weights.ndim == 2:
        attn = attention_weights[0]
    else:
        attn = attention_weights

    seq_len = window_values.shape[0]

    x = np.arange(seq_len)
    fig, ax1 = plt.subplots()

    ax1.plot(x, window_values, label="Normalized target")
    ax1.set_xlabel("Time step in input window")
    ax1.set_ylabel("Value")

    ax2 = ax1.twinx()
    ax2.bar(x, attn, alpha=0.3, label="Attention weight")
    ax2.set_ylabel("Attention")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()