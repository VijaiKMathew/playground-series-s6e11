#!/usr/bin/env python3
"""Swarm Worker 3 — v60 GPU Bundle 2: Full-Data 40-Epoch PLR-ResNet SWA & TabM BatchEnsemble Soup.

Fixes F-09 (`train_plr_neural_net_10fold.py` hardcoded CPU & 3-epoch GOSS underfit) and F-08:
1. Trains full-data (all 699,960 rows, no 70k subsample!) GPU PLR-ResNet (Gorishniy et al. periodic
   embeddings + 4 residual blocks + CosineAnnealingLR + Stochastic Weight Averaging / Model Soup)
   for 40 epochs across canonical 5 folds (`v60_plr_resnet_swa`).
2. Trains a BatchEnsemble TabM-style multi-head MLP (`k=16` rank-1 weight adapters) on the same
   fold-isolated Quantile-Normal `features_v59` representation (`v60_tabm_batchensemble`).
3. Saves `scratch/oof_v60_*.npy` and `scratch/test_v60_*.npy` for automatic Track B vault ingestion.
Supports `--preflight` (1-fold, 2-epoch smoke test) before full Kaggle GPU execution.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features_v59 import build_v59_feature_matrices
from src.guardrails.pipeline_auditor import audit_canonical_folds
from src.vault_loader_v59 import resolve_shared_dir


class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_features: int, n_frequencies: int = 12, sigma: float = 0.25):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * np.pi * (x.unsqueeze(-1) * self.W.unsqueeze(0))
        return torch.cat([x.unsqueeze(-1), torch.cos(proj), torch.sin(proj)], dim=-1).flatten(1)


class PLRResNetV60(nn.Module):
    """4-Block Pre-Norm PLR-ResNet with SiLU activations and calibrated dropout."""

    def __init__(self, n_num: int, d_hidden: int = 256, n_freq: int = 12, dropout: float = 0.20):
        super().__init__()
        self.plr = PeriodicEmbeddings(n_num, n_frequencies=n_freq)
        d_in = n_num * (1 + 2 * n_freq)
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_hidden),
                    nn.Linear(d_hidden, d_hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_hidden, d_hidden),
                    nn.Dropout(dropout * 0.5),
                )
                for _ in range(4)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(d_hidden), nn.Linear(d_hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.plr(x))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)


class TabMBatchEnsembleV60(nn.Module):
    """Lightweight TabM-style BatchEnsemble MLP with K=16 rank-1 multiplicative adapters."""

    def __init__(self, n_num: int, k_members: int = 16, d_hidden: int = 192, dropout: float = 0.15):
        super().__init__()
        self.k = k_members
        self.r1 = nn.Parameter(torch.ones(k_members, n_num) + 0.05 * torch.randn(k_members, n_num))
        self.s1 = nn.Parameter(torch.ones(k_members, d_hidden) + 0.05 * torch.randn(k_members, d_hidden))
        self.fc1 = nn.Linear(n_num, d_hidden)
        self.ln1 = nn.LayerNorm(d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.ln2 = nn.LayerNorm(d_hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D) -> broadcast across K members -> (B, K, D)
        xk = x.unsqueeze(1) * self.r1.unsqueeze(0)
        h = self.fc1(xk) * self.s1.unsqueeze(0)
        h = self.drop(F.silu(self.ln1(h)))
        h = h + self.drop(F.silu(self.ln2(self.fc2(h))))
        logits_k = self.head(h).squeeze(-1)  # (B, K)
        return logits_k.mean(dim=1)


def _train_torch_fold(
    model: nn.Module,
    X_trn: np.ndarray,
    y_trn: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    swa_last_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loss_fn = nn.BCEWithLogitsLoss()

    trn_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X_trn), torch.from_numpy(y_trn.astype(np.float32))
    )
    trn_loader = torch.utils.data.DataLoader(trn_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    top_states: list[tuple[float, dict]] = []

    def _predict(arr: np.ndarray) -> np.ndarray:
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(arr), 8192):
                xb = torch.from_numpy(arr[i : i + 8192]).to(device)
                preds.append(torch.sigmoid(model(xb)).cpu().numpy())
        return np.concatenate(preds, axis=0)

    for _ep in range(epochs):
        model.train()
        for xb, yb in trn_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        val_p = _predict(X_val)
        val_auc = float(roc_auc_score(y_val, val_p))
        top_states.append((val_auc, copy.deepcopy(model.state_dict())))
        top_states.sort(key=lambda item: -item[0])
        top_states = top_states[:swa_last_k]

    # Model Soup: average weights of top-K validation checkpoints
    soup_state = {}
    for k_name in top_states[0][1]:
        soup_state[k_name] = torch.stack([st[1][k_name].float() for st in top_states], dim=0).mean(dim=0)
    model.load_state_dict(soup_state)

    return _predict(X_val), _predict(X_te)


def run_gpu_bundle2(preflight: bool = False) -> dict:
    t0 = time.time()
    data_dir = resolve_shared_dir(REPO_ROOT, "data")
    scratch_dir = resolve_shared_dir(REPO_ROOT, "scratch")
    reports_dir = REPO_ROOT / "reports"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    orig_path = data_dir / "original" / "credit_card_fraud_2026.csv"
    orig_df = pd.read_csv(orig_path) if orig_path.exists() else None

    y = train_df["is_fraud"].to_numpy(dtype=np.float64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    audit_canonical_folds(folds, expected_len=len(y), min_folds=5)

    X_tr_df, X_te_df, _ = build_v59_feature_matrices(train_df, test_df, orig_df=orig_df)
    num_cols = [c for c in X_tr_df.columns if str(X_tr_df[c].dtype) != "category"]
    X_tr_raw = np.nan_to_num(X_tr_df[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_te_raw = np.nan_to_num(X_te_df[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    run_folds = [0] if preflight else [0, 1, 2, 3, 4]
    epochs = 2 if preflight else 40
    print(f"[Bundle 2] Device={device} | Features={X_tr_raw.shape[1]} | Epochs={epochs} | Folds={run_folds}")

    oof_plr, te_plr = np.zeros(len(y)), np.zeros(len(test_df))
    oof_tabm, te_tabm = np.zeros(len(y)), np.zeros(len(test_df))

    for f in run_folds:
        val_m = folds == f
        trn_m = ~val_m

        # Strictly fold-isolated Quantile-Normal transform
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100_000, random_state=42 + f)
        X_trn_q = qt.fit_transform(X_tr_raw[trn_m]).astype(np.float32)
        X_val_q = qt.transform(X_tr_raw[val_m]).astype(np.float32)
        X_te_q = qt.transform(X_te_raw).astype(np.float32)

        torch.manual_seed(1000 + f)
        plr_model = PLRResNetV60(n_num=X_trn_q.shape[1], d_hidden=256, n_freq=12, dropout=0.20)
        p_val, p_te = _train_torch_fold(plr_model, X_trn_q, y[trn_m], X_val_q, y[val_m], X_te_q, device, epochs=epochs)
        oof_plr[val_m] = p_val
        te_plr += p_te / len(run_folds)

        torch.manual_seed(2000 + f)
        tabm_model = TabMBatchEnsembleV60(n_num=X_trn_q.shape[1], k_members=16, d_hidden=192, dropout=0.15)
        t_val, t_te = _train_torch_fold(tabm_model, X_trn_q, y[trn_m], X_val_q, y[val_m], X_te_q, device, epochs=epochs)
        oof_tabm[val_m] = t_val
        te_tabm += t_te / len(run_folds)

    val_mask_all = np.isin(folds, run_folds)
    scores = {
        "v60_plr_resnet_swa": round(float(roc_auc_score(y[val_mask_all], oof_plr[val_mask_all])), 6),
        "v60_tabm_batchensemble": round(float(roc_auc_score(y[val_mask_all], oof_tabm[val_mask_all])), 6),
    }

    if not preflight:
        np.save(scratch_dir / "oof_v60_plr_resnet_swa.npy", oof_plr.astype(np.float32))
        np.save(scratch_dir / "test_v60_plr_resnet_swa.npy", te_plr.astype(np.float32))
        np.save(scratch_dir / "oof_v60_tabm_batchensemble.npy", oof_tabm.astype(np.float32))
        np.save(scratch_dir / "test_v60_tabm_batchensemble.npy", te_tabm.astype(np.float32))

    summary = {
        "bundle": "v60_gpu_bundle2_neural_soup",
        "device": str(device),
        "preflight": preflight,
        "epochs": epochs,
        "scores": scores,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (reports_dir / "v60_gpu_bundle2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Bundle 2 Complete] {scores} ({summary['elapsed_seconds']}s)")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Run 1-fold, 2-epoch smoke test before GPU launch.")
    args = parser.parse_args()
    run_gpu_bundle2(preflight=args.preflight)
