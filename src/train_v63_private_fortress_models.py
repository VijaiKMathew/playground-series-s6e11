#!/usr/bin/env python3
"""v63 Private Fortress Model Suite: Clean Residual CatBoost, Standalone CatBoost, and MPS PLR-ResNet.

Trains three strictly 5-fold leak-free models to push Track B (Private LB Top-100 Fortress):
1. `v63_catb_margin_v59`: 5-fold CatBoost SymmetricTree (depth=5) initialized from strictly
   fold-isolated v62 Track B log-odds margin on `features_v59` + out-of-original indicators.
2. `v63_catb_standalone`: 5-fold standalone CatBoost SymmetricTree (depth=6) on `features_v59`
   + out-of-original indicators (zero margin dependency).
3. `v63_mps_plr_resnet`: 5-fold PyTorch Apple Silicon MPS Periodic-Linear-Embedding ResNet
   over scaled `features_v59` + top clean paradigm probits + disagreements (smooth tail ranking).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features_v59 import build_v59_feature_matrices
from src.guardrails.pipeline_auditor import audit_canonical_folds
from src.neon_v62_breakthrough_engine import (
    fast_roc_auc,
    fit_fold_ecdf_projection,
    load_clean_7paradigm_vault,
    logit,
    ndtri_approx,
    rank_u,
)


OUT_OF_ORIG_COLS = [
    "merchant_risk_score",
    "velocity_score",
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
]


def add_out_of_orig_features(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    raw_tr: pd.DataFrame,
    raw_te: pd.DataFrame,
    orig_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add strictly leak-free out-of-original marginal memorization indicators."""
    tr_extra = {}
    te_extra = {}
    for c in OUT_OF_ORIG_COLS:
        ov = set(orig_df[c].dropna().unique())
        tr_extra[f"v63_out_orig_{c}"] = (~raw_tr[c].isin(ov)).astype(np.float32).to_numpy()
        te_extra[f"v63_out_orig_{c}"] = (~raw_te[c].isin(ov)).astype(np.float32).to_numpy()

    tr_extra["v63_out_orig_high_risk"] = np.maximum.reduce([
        tr_extra["v63_out_orig_merchant_risk_score"],
        tr_extra["v63_out_orig_velocity_score"],
        tr_extra["v63_out_orig_amount_usd"],
    ])
    te_extra["v63_out_orig_high_risk"] = np.maximum.reduce([
        te_extra["v63_out_orig_merchant_risk_score"],
        te_extra["v63_out_orig_velocity_score"],
        te_extra["v63_out_orig_amount_usd"],
    ])
    return (
        pd.concat([X_tr, pd.DataFrame(tr_extra, index=X_tr.index)], axis=1),
        pd.concat([X_te, pd.DataFrame(te_extra, index=X_te.index)], axis=1),
    )


def train_catboost_models(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    cat_cols: list[str],
    y: np.ndarray,
    folds: np.ndarray,
    scratch_dir: Path,
    run_standalone: bool = True,
) -> dict:
    """Train margin-initialized CatBoost (depth=5) and standalone CatBoost (depth=6)."""
    t0 = time.time()
    n_tr, n_te = len(X_tr), len(X_te)

    # Convert categorical columns to int32 for CatBoost stability
    X_tr_cb = X_tr.copy()
    X_te_cb = X_te.copy()
    for c in cat_cols:
        X_tr_cb[c] = X_tr_cb[c].cat.codes.astype(np.int32)
        X_te_cb[c] = X_te_cb[c].cat.codes.astype(np.int32)

    # Strictly fold-isolated base margin from v62 Track B (logit of rank_u)
    p_tb_oof = np.load(scratch_dir / "oof_v62_neon_track_b.npy").astype(np.float64)
    p_tb_te = np.load(scratch_dir / "test_v62_neon_track_b.npy").astype(np.float64)
    p0 = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    prior_offset = float(np.log(p0 / (1.0 - p0)))

    z_base_tr = np.empty(n_tr, dtype=np.float64)
    z_base_te_folds = np.zeros((5, n_te), dtype=np.float64)
    for f in range(5):
        vm = folds == f
        u_f = rank_u(p_tb_oof[vm])
        z_base_tr[vm] = 1.65 * logit(u_f) + prior_offset
        u_te_f = fit_fold_ecdf_projection(p_tb_oof[~vm], p_tb_te)
        z_base_te_folds[f] = 1.65 * logit(u_te_f) + prior_offset
    z_base_te = np.mean(z_base_te_folds, axis=0)

    print(f"[v63 CatBoost] Base v62 Track B OOF AUC = {fast_roc_auc(y, z_base_tr):.6f}", flush=True)

    oof_margin = np.zeros(n_tr, dtype=np.float64)
    te_margin = np.zeros(n_te, dtype=np.float64)
    for f in range(5):
        vm = folds == f
        tm = ~vm
        trn_pool = cb.Pool(X_tr_cb.iloc[tm], y[tm], baseline=z_base_tr[tm], cat_features=cat_cols)
        val_pool = cb.Pool(X_tr_cb.iloc[vm], y[vm], baseline=z_base_tr[vm], cat_features=cat_cols)
        te_pool = cb.Pool(X_te_cb, baseline=z_base_te, cat_features=cat_cols)
        model = cb.CatBoostClassifier(
            iterations=200,
            depth=5,
            grow_policy="SymmetricTree",
            learning_rate=0.04,
            l2_leaf_reg=25.0,
            loss_function="Logloss",
            eval_metric="AUC",
            early_stopping_rounds=40,
            thread_count=8,
            verbose=0,
            random_seed=6300 + f,
        )
        model.fit(trn_pool, eval_set=val_pool, use_best_model=True)
        oof_margin[vm] = model.predict(val_pool, prediction_type="RawFormulaVal")
        te_margin += model.predict(te_pool, prediction_type="RawFormulaVal") / 5.0
        print(
            f"  [CatB Margin Fold {f}] best_iter={model.get_best_iteration():3d} | "
            f"Val AUC={fast_roc_auc(y[vm], oof_margin[vm]):.6f} (base={fast_roc_auc(y[vm], z_base_tr[vm]):.6f})",
            flush=True,
        )

    auc_margin = fast_roc_auc(y, oof_margin)
    np.save(scratch_dir / "oof_v63_catb_margin_v59.npy", oof_margin.astype(np.float32))
    np.save(scratch_dir / "test_v63_catb_margin_v59.npy", te_margin.astype(np.float32))
    print(f"[v63 CatB Margin] Overall OOF AUC = {auc_margin:.6f} ({time.time() - t0:.1f}s)", flush=True)

    auc_standalone = None
    if run_standalone:
        t1 = time.time()
        oof_sa = np.zeros(n_tr, dtype=np.float64)
        te_sa = np.zeros(n_te, dtype=np.float64)
        te_pool_sa = cb.Pool(X_te_cb, cat_features=cat_cols)
        for f in range(5):
            vm = folds == f
            tm = ~vm
            trn_pool = cb.Pool(X_tr_cb.iloc[tm], y[tm], cat_features=cat_cols)
            val_pool = cb.Pool(X_tr_cb.iloc[vm], y[vm], cat_features=cat_cols)
            model = cb.CatBoostClassifier(
                iterations=1000,
                depth=6,
                grow_policy="SymmetricTree",
                learning_rate=0.05,
                l2_leaf_reg=12.0,
                loss_function="Logloss",
                eval_metric="AUC",
                early_stopping_rounds=60,
                thread_count=8,
                verbose=0,
                random_seed=6350 + f,
            )
            model.fit(trn_pool, eval_set=val_pool, use_best_model=True)
            oof_sa[vm] = model.predict_proba(val_pool)[:, 1]
            te_sa += model.predict_proba(te_pool_sa)[:, 1] / 5.0
            print(
                f"  [CatB Standalone Fold {f}] best_iter={model.get_best_iteration():3d} | "
                f"Val AUC={fast_roc_auc(y[vm], oof_sa[vm]):.6f}",
                flush=True,
            )
        auc_standalone = fast_roc_auc(y, oof_sa)
        np.save(scratch_dir / "oof_v63_catb_standalone_v59.npy", oof_sa.astype(np.float32))
        np.save(scratch_dir / "test_v63_catb_standalone_v59.npy", te_sa.astype(np.float32))
        print(f"[v63 CatB Standalone] Overall OOF AUC = {auc_standalone:.6f} ({time.time() - t1:.1f}s)", flush=True)

    return {"catb_margin_auc": round(auc_margin, 6), "catb_standalone_auc": round(auc_standalone, 6) if auc_standalone else None}


class PeriodicEmbedding(nn.Module):
    """Learnable Fourier Periodic Linear Embeddings for continuous tabular features."""

    def __init__(self, n_features: int, n_bins: int = 8, sigma: float = 0.1) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_features, n_bins) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> (B, F, n_bins)
        v = 2.0 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)


class PLRResNet(nn.Module):
    """Continuous Smooth PLR-ResNet for tail-quantization-free tabular probability estimation."""

    def __init__(self, n_num: int, n_model: int, hidden_dim: int = 192, n_blocks: int = 3, dropout: float = 0.25) -> None:
        super().__init__()
        self.plr = PeriodicEmbedding(n_num, n_bins=6, sigma=0.12)
        in_dim = n_num * 12 + n_num + n_model
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            for _ in range(n_blocks)
        ])
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden_dim, 1)
        # Skip linear connection from base model probits
        self.skip_models = nn.Linear(n_model, 1)

    def forward(self, x_num: torch.Tensor, x_mod: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x_num, self.plr(x_num), x_mod], dim=1)
        h = self.in_proj(h)
        for blk in self.blocks:
            h = self.act(h + blk(h))
        return self.head(h).squeeze(-1) + self.skip_models(x_mod).squeeze(-1)


def train_mps_plr_resnet(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    cat_cols: list[str],
    y: np.ndarray,
    folds: np.ndarray,
    data_dir: Path,
    scratch_dir: Path,
) -> dict:
    """Train 5-fold PyTorch MPS PLR-ResNet over scaled numerics + top clean paradigm probits."""
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n[v63 MPS PLR-ResNet] Device: {device}", flush=True)

    n_tr, n_te = len(X_tr), len(X_te)
    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    X_num_tr = np.nan_to_num(X_tr[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_num_te = np.nan_to_num(X_te[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Top diverse clean models from vault (excluding v63 itself)
    vault = load_clean_7paradigm_vault(data_dir, scratch_dir, y, n_tr, n_te)
    top_names = [k for k, _ in sorted(vault.items(), key=lambda kv: -kv[1]["auc"])[:16]]
    Z_tr = np.zeros((n_tr, len(top_names)), dtype=np.float32)
    Z_te = np.zeros((n_te, len(top_names)), dtype=np.float32)
    for j, nm in enumerate(top_names):
        raw_tr = vault[nm]["oof"]
        raw_te = vault[nm]["test"]
        u_tr = np.empty(n_tr, dtype=np.float64)
        u_te_f = np.zeros((5, n_te), dtype=np.float64)
        for f in range(5):
            vm = folds == f
            u_tr[vm] = rank_u(raw_tr[vm])
            u_te_f[f] = fit_fold_ecdf_projection(raw_tr[~vm], raw_te)
        Z_tr[:, j] = ndtri_approx(u_tr).astype(np.float32)
        Z_te[:, j] = ndtri_approx(np.clip(np.mean(u_te_f, axis=0), 1e-6, 1.0 - 1e-6)).astype(np.float32)

    oof_nn = np.zeros(n_tr, dtype=np.float64)
    te_nn = np.zeros(n_te, dtype=np.float64)
    epochs = 12
    batch_size = 2048

    for f in range(5):
        torch.manual_seed(6400 + f)
        np.random.seed(6400 + f)
        vm = folds == f
        tm = ~vm

        # Strictly in-fold standardization
        mu = X_num_tr[tm].mean(axis=0, keepdims=True)
        sd = X_num_tr[tm].std(axis=0, keepdims=True) + 1e-5
        xtr_s = np.clip((X_num_tr[tm] - mu) / sd, -8.0, 8.0)
        xva_s = np.clip((X_num_tr[vm] - mu) / sd, -8.0, 8.0)
        xte_s = np.clip((X_num_te - mu) / sd, -8.0, 8.0)

        ds_tr = TensorDataset(
            torch.from_numpy(xtr_s),
            torch.from_numpy(Z_tr[tm]),
            torch.from_numpy(y[tm].astype(np.float32)),
        )
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

        model = PLRResNet(n_num=X_num_tr.shape[1], n_model=Z_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.BCEWithLogitsLoss()

        best_auc = -1.0
        swa_va = np.zeros(int(vm.sum()), dtype=np.float64)
        swa_te = np.zeros(n_te, dtype=np.float64)
        swa_cnt = 0

        for ep in range(epochs):
            model.train()
            for bx_n, bx_m, by in dl_tr:
                bx_n, bx_m, by = bx_n.to(device), bx_m.to(device), by.to(device)
                opt.zero_grad()
                logits = model(bx_n, bx_m)
                loss = loss_fn(logits, by)
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_preds = []
                for i in range(0, len(xva_s), 8192):
                    va_preds.append(
                        model(
                            torch.from_numpy(xva_s[i : i + 8192]).to(device),
                            torch.from_numpy(Z_tr[vm][i : i + 8192]).to(device),
                        ).cpu().numpy()
                    )
                p_va = np.concatenate(va_preds)
                ep_auc = fast_roc_auc(y[vm], p_va)
                if ep_auc > best_auc:
                    best_auc = ep_auc
                if ep >= epochs - 4:
                    te_preds = []
                    for i in range(0, len(xte_s), 8192):
                        te_preds.append(
                            model(
                                torch.from_numpy(xte_s[i : i + 8192]).to(device),
                                torch.from_numpy(Z_te[i : i + 8192]).to(device),
                            ).cpu().numpy()
                        )
                    swa_va += p_va
                    swa_te += np.concatenate(te_preds)
                    swa_cnt += 1

        oof_nn[vm] = swa_va / max(1, swa_cnt)
        te_nn += (swa_te / max(1, swa_cnt)) / 5.0
        print(
            f"  [MPS PLR-ResNet Fold {f}] SWA Val AUC={fast_roc_auc(y[vm], oof_nn[vm]):.6f} (peak={best_auc:.6f})",
            flush=True,
        )

    auc_nn = fast_roc_auc(y, oof_nn)
    np.save(scratch_dir / "oof_v63_mps_plr_resnet.npy", oof_nn.astype(np.float32))
    np.save(scratch_dir / "test_v63_mps_plr_resnet.npy", te_nn.astype(np.float32))
    print(f"[v63 MPS PLR-ResNet] Overall OOF AUC = {auc_nn:.6f} ({time.time() - t0:.1f}s)", flush=True)
    return {"mps_plr_resnet_auc": round(auc_nn, 6)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-standalone", action="store_true")
    args = parser.parse_args()

    data_dir = REPO_ROOT / "data"
    scratch_dir = REPO_ROOT / "scratch"
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "processed/train.parquet")
    test_df = pd.read_parquet(data_dir / "processed/test.parquet")
    orig_df = pd.read_csv(data_dir / "original/credit_card_fraud_2026.csv")
    y = train_df["is_fraud"].to_numpy(dtype=np.float64)
    folds = train_df["fold"].to_numpy(dtype=np.int64)
    audit_canonical_folds(folds, expected_len=len(y), min_folds=5)

    X_tr, X_te, cat_cols = build_v59_feature_matrices(train_df, test_df, orig_df=orig_df)
    X_tr, X_te = add_out_of_orig_features(X_tr, X_te, train_df, test_df, orig_df)
    print(f"v63 Feature Matrix: train={X_tr.shape}, test={X_te.shape}, cat_cols={len(cat_cols)}", flush=True)

    res_cb = train_catboost_models(X_tr, X_te, cat_cols, y, folds, scratch_dir, run_standalone=not args.skip_standalone)
    res_nn = train_mps_plr_resnet(X_tr, X_te, cat_cols, y, folds, data_dir, scratch_dir)

    summary = {**res_cb, **res_nn}
    (reports_dir / "v63_models_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[v63 Training Complete] {summary}", flush=True)


if __name__ == "__main__":
    main()
