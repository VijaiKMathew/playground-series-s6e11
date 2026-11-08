"""Step 4: RealMLP Tabular Neural Network Paradigm.

Implements a modern regularized Multi-Layer Perceptron with Mish/SiLU activations,
LayerNorm, and AdamW optimization for continuous tabular manifolds.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np


class RealMLP(nn.Module):
    """Modern deep tabular MLP baseline with residual connections and LayerNorm."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 256,
        n_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(n_layers - 1)
        ])
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        for block in self.blocks:
            h = h + block(h)  # Residual skip connection
        logits = self.head(h).squeeze(-1)
        return logits
