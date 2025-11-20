\"\"\"PyTorch models for time series forecasting.

We implement two models:

1. BaselineLSTM: A standard many-to-one LSTM that summarizes the input window
   into the final hidden state and uses a linear layer for prediction.
2. AttentionLSTM: An LSTM with a simple additive attention mechanism over all
   encoder time steps (Bahdanau-style). This allows inspection of which past
   time steps contribute most to each prediction.
\"\"\"

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class BaselineLSTM(nn.Module):
    \"\"\"Plain LSTM baseline without attention.\"\"\"

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        out, (h_n, c_n) = self.lstm(x)
        # Use final hidden state from last layer
        last_hidden = h_n[-1]  # (batch, hidden_size)
        pred = self.fc(last_hidden).squeeze(-1)
        return pred


class AdditiveAttention(nn.Module):
    \"\"\"Simple additive (Bahdanau) attention mechanism.

    Given a sequence of encoder hidden states H = (h1, ..., hT), we compute
    a set of unnormalized scores:

        e_t = v^T tanh(W_h h_t)

    and normalize them with softmax to obtain attention weights alpha_t.

    The context vector is the weighted sum of encoder states:

        context = sum_t alpha_t * h_t
    \"\"\"

    def __init__(self, hidden_size: int, attn_size: int | None = None) -> None:
        super().__init__()
        attn_size = attn_size or hidden_size
        self.W_h = nn.Linear(hidden_size, attn_size, bias=True)
        self.v = nn.Linear(attn_size, 1, bias=False)

    def forward(self, encoder_outputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # encoder_outputs: (batch, seq_len, hidden_size)
        scores = self.v(torch.tanh(self.W_h(encoder_outputs)))  # (batch, seq_len, 1)
        scores = scores.squeeze(-1)  # (batch, seq_len)
        attn_weights = torch.softmax(scores, dim=-1)  # (batch, seq_len)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, attn_weights


class AttentionLSTM(nn.Module):
    \"\"\"LSTM with additive attention over all encoder time steps.\"\"\"

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
        attn_size: int | None = None,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = AdditiveAttention(hidden_size, attn_size=attn_size)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ):
        # x: (batch, seq_len, input_size)
        encoder_outputs, (h_n, c_n) = self.lstm(x)  # (batch, seq_len, hidden)
        context, attn_weights = self.attention(encoder_outputs)  # (batch, hidden), (batch, seq_len)
        pred = self.fc(context).squeeze(-1)

        if return_attention:
            return pred, attn_weights
        return pred