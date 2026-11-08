"""Deep Tabular Feature Tokenizer Transformer (FT-Transformer) PyTorch Model.

Implements Yandex's FT-Transformer (Gorishniy et al., NeurIPS 2021) for tabular credit card fraud detection.
Maps categorical features and numerical features into shared embedding spaces,
processes them through multi-head self-attention, and computes fraud probabilities.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class NumericalFeatureTokenizer(nn.Module):
    """Tokenizes continuous numeric features into individual d-dimensional embeddings."""

    def __init__(self, n_features: int, d_token: int):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(n_features, d_token))
        self.biases = nn.Parameter(torch.empty(n_features, d_token))
        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))
        bound = 1 / math.sqrt(d_token)
        nn.init.uniform_(self.biases, -bound, bound)

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # x_num: (batch_size, n_features)
        # output: (batch_size, n_features, d_token)
        return x_num.unsqueeze(-1) * self.weights + self.biases


class CategoricalFeatureTokenizer(nn.Module):
    """Tokenizes categorical indices into d-dimensional embeddings."""

    def __init__(self, cardinalities: list[int], d_token: int):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, d_token) for cardinality in cardinalities
        ])

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        # x_cat: (batch_size, n_cat_features)
        # output: (batch_size, n_cat_features, d_token)
        tokens = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return torch.stack(tokens, dim=1)


class FTTransformer(nn.Module):
    """Full Feature Tokenizer Transformer Architecture for Tabular Classification."""

    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        d_token: int = 64,
        n_blocks: int = 3,
        n_heads: int = 4,
        ffn_mult: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_tokenizer = NumericalFeatureTokenizer(n_num_features, d_token)
        self.cat_tokenizer = CategoricalFeatureTokenizer(cat_cardinalities, d_token)
        
        # [CLS] classification token
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=int(d_token * ffn_mult),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_blocks)
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        batch_size = x_num.shape[0]
        
        t_num = self.num_tokenizer(x_num)
        t_cat = self.cat_tokenizer(x_cat)
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, t_num, t_cat], dim=1)
        
        x = self.transformer(tokens)
        cls_out = self.norm(x[:, 0])
        logits = self.head(cls_out).squeeze(-1)
        return logits
