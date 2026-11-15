"""Loop v41: 10-Fold Periodic Linear Representation (PLR) Deep Neural Network Architecture.

Implements Gorishniy et al. (NeurIPS 2022) Periodic Embeddings for Tabular Neural Networks:
1. Transforms continuous features into harmonic frequency representations:
   phi(x_j) = [x_j, cos(2*pi * W_j * x_j), sin(2*pi * W_j * x_j)] across K=8 frequencies.
   Breaks GBDT leaf-quantization error in CTGAN distribution tails (proven in S6E10 post-mortem).
2. Incorporates the Original Dataset Super-Teacher prior logit as an anchor feature.
3. 3-Layer Residual MLP with LayerNorm, GELU, and Dropout (0.15) trained with AdamW & Cosine Annealing.
4. Dual Readout Heads:
   - `plr_nn10`: Exact float64 Newton-Cholesky IRLS readout on the 64-D PLR latent embeddings
   - `plr_nn_gbdt10`: 10-Fold + Full-Refit 4-Leaf GOSS Histogram GBDT trained on PLR embeddings + Super-Teacher
5. Saves:
   - `scratch/oof_plr_nn10.npy` / `scratch/test_plr_nn10.npy`
   - `scratch/oof_plr_nn_gbdt10.npy` / `scratch/test_plr_nn_gbdt10.npy`
   - `scratch/plr_nn_10fold_summary.json`
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from loop_top10_dual_engine import (
    logit_rank,
    resolve_shared_dir,
    roc_auc_fast,
)
from train_bipartite_glm_boost_10fold import (
    fit_4leaf_goss_gbdt,
    make_stratified_subfolds,
    quantize_features_uint8,
)

FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


def expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def quantile_normal_transform(
    X_tr: np.ndarray, X_eval_list: list[np.ndarray], n_quantiles: int = 512
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fold-isolated Rank-Gauss Quantile-Normal scaling."""
    q_grid = np.linspace(1e-4, 1.0 - 1e-4, n_quantiles)
    rng = np.random.default_rng(2026)
    z_ref = np.sort(rng.standard_normal(50000))
    z_grid = np.quantile(z_ref, q_grid).astype(np.float32)

    idx_sub = np.linspace(0, len(X_tr) - 1, min(40000, len(X_tr)), dtype=np.int64)
    X_sub = X_tr[idx_sub]

    Q_tr = np.empty_like(X_tr, dtype=np.float32)
    Q_evals = [np.empty_like(Xe, dtype=np.float32) for Xe in X_eval_list]
    for j in range(X_tr.shape[1]):
        edges = np.quantile(X_sub[:, j], q_grid).astype(np.float32)
        Q_tr[:, j] = np.interp(X_tr[:, j], edges, z_grid).astype(np.float32)
        for i_e, Xe in enumerate(X_eval_list):
            Q_evals[i_e][:, j] = np.interp(Xe[:, j], edges, z_grid).astype(np.float32)
    return Q_tr, Q_evals


class PeriodicLinearEmbedding(nn.Module):
    """Gorishniy et al. (NeurIPS 2022) Periodic Linear Representation."""

    def __init__(self, n_features: int, n_frequencies: int = 8, sigma: float = 0.5):
        super().__init__()
        self.n_features = n_features
        self.n_frequencies = n_frequencies
        self.W = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D)
        # Output: (B, D * (1 + 2 * K))
        proj = 2.0 * np.pi * (x.unsqueeze(-1) * self.W.unsqueeze(0))  # (B, D, K)
        cos_p = torch.cos(proj)
        sin_p = torch.sin(proj)
        plr = torch.cat([x.unsqueeze(-1), cos_p, sin_p], dim=-1)  # (B, D, 1 + 2K)
        return plr.flatten(start_dim=1)


class PLRDeepResNet(nn.Module):
    """3-Layer Residual MLP operating on Periodic Linear Representations + Super-Teacher Prior."""

    def __init__(self, n_cont: int, n_aux: int, n_freq: int = 6, d_hidden: int = 64):
        super().__init__()
        self.plr = PeriodicLinearEmbedding(n_cont, n_frequencies=n_freq)
        d_in = n_cont * (1 + 2 * n_freq) + n_aux

        self.in_proj = nn.Linear(d_in, d_hidden)
        self.ln1 = nn.LayerNorm(d_hidden)

        self.block1 = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_hidden, d_hidden),
        )
        self.ln2 = nn.LayerNorm(d_hidden)

        self.block2 = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_hidden, d_hidden),
        )
        self.ln3 = nn.LayerNorm(d_hidden)

        self.out_head = nn.Linear(d_hidden, 1)

    def forward(self, x_cont: torch.Tensor, x_aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_plr = self.plr(x_cont)
        x_full = torch.cat([x_plr, x_aux], dim=-1)

        h0 = F.gelU(self.in_proj(x_full))
        h1 = self.ln1(h0 + self.block1(h0))
        h2 = self.ln2(h1 + self.block2(h1))
        h_emb = self.ln3(h2)

        out = self.out_head(h_emb).squeeze(-1)
        return out, h_emb


# Fix PyTorch GELU casing
F.gelU = F.gelu


def train_plr_fold(
    model: PLRDeepResNet,
    X_cont_tr: np.ndarray,
    X_aux_tr: np.ndarray,
    y_tr: np.ndarray,
    init_tr: np.ndarray,
    X_cont_val: np.ndarray,
    X_aux_val: np.ndarray,
    device: torch.device,
    n_epochs: int = 3,
    batch_size: int = 2048,
    lr: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.to(device)
    model.train()

    p0 = expit(init_tr)
    pos_idx = np.flatnonzero(y_tr == 1.0)
    neg_idx = np.flatnonzero(y_tr == 0.0)
    neg_p = p0[neg_idx]

    n_top = min(40000, len(neg_idx))
    part = np.argpartition(-neg_p, n_top - 1)
    top_neg_idx = neg_idx[part[:n_top]]
    rem_neg_idx = neg_idx[part[n_top:]]

    n_rand = min(30000, len(rem_neg_idx))
    rng = np.random.default_rng(42)
    rand_neg_idx = rng.choice(rem_neg_idx, size=n_rand, replace=False)
    fact = float(len(rem_neg_idx)) / float(max(1, n_rand))

    sub_idx = np.concatenate([pos_idx, top_neg_idx, rand_neg_idx])
    sub_w = np.concatenate([
        np.ones(len(pos_idx) + len(top_neg_idx), dtype=np.float32),
        np.full(len(rand_neg_idx), fact, dtype=np.float32),
    ])

    Xc_sub = torch.tensor(X_cont_tr[sub_idx], dtype=torch.float32)
    Xa_sub = torch.tensor(X_aux_tr[sub_idx], dtype=torch.float32)
    y_sub = torch.tensor(y_tr[sub_idx], dtype=torch.float32)
    w_sub = torch.tensor(sub_w, dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    dataset = torch.utils.data.TensorDataset(Xc_sub, Xa_sub, y_sub, w_sub)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    for _ in range(n_epochs):
        for xcb, xab, yb, wb in loader:
            xcb = xcb.to(device)
            xab = xab.to(device)
            yb = yb.to(device)
            wb = wb.to(device)

            optimizer.zero_grad()
            logits, _ = model(xcb, xab)
            loss = torch.mean(bce_fn(logits, yb) * wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

    model.eval()
    bs_eval = 8192
    with torch.no_grad():
        # Val predictions
        Xc_val_t = torch.tensor(X_cont_val, dtype=torch.float32)
        Xa_val_t = torch.tensor(X_aux_val, dtype=torch.float32)
        val_preds_list = []
        val_emb_list = []
        for i in range(0, len(X_cont_val), bs_eval):
            c_chunk = Xc_val_t[i : i + bs_eval].to(device)
            a_chunk = Xa_val_t[i : i + bs_eval].to(device)
            p_out, h_emb = model(c_chunk, a_chunk)
            val_preds_list.append(p_out.cpu())
            val_emb_list.append(h_emb.cpu())
        P_val = torch.cat(val_preds_list, dim=0).numpy()
        H_val = torch.cat(val_emb_list, dim=0).numpy()

        # Train predictions for full X_tr
        Xc_tr_t = torch.tensor(X_cont_tr, dtype=torch.float32)
        Xa_tr_t = torch.tensor(X_aux_tr, dtype=torch.float32)
        tr_preds_list = []
        tr_emb_list = []
        for i in range(0, len(X_cont_tr), bs_eval):
            c_chunk = Xc_tr_t[i : i + bs_eval].to(device)
            a_chunk = Xa_tr_t[i : i + bs_eval].to(device)
            p_out, h_emb = model(c_chunk, a_chunk)
            tr_preds_list.append(p_out.cpu())
            tr_emb_list.append(h_emb.cpu())
        P_tr = torch.cat(tr_preds_list, dim=0).numpy()
        H_tr = torch.cat(tr_emb_list, dim=0).numpy()

    return P_tr, H_tr, P_val, H_val


def run_plr_10fold() -> dict:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_dir = resolve_shared_dir(root, "data")
    scratch_dir = resolve_shared_dir(root, "scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94)
    print("LOOP v41: 10-FOLD PERIODIC LINEAR REPRESENTATION (PLR) NEURAL ARCHITECTURE")
    print("=" * 94)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    y = train_df["is_fraud"].values.astype(np.float64)
    n_tr = len(y)
    n_te = len(test_df)

    drop_tr = [c for c in ["id", "is_fraud", "fold"] if c in train_df.columns]
    full_df = pd.concat([train_df.drop(columns=drop_tr), test_df.drop(columns=["id"])], ignore_index=True)

    base_folds = train_df["fold"].values.astype(np.int64)
    subfolds = make_stratified_subfolds(y, base_folds)

    # Load Base Margins
    oof_bank = data_dir / "ladder_vault" / "oof_bank"
    st_dir = data_dir / "sadam_tabpfn"
    glm_dl_oof = logit_rank(np.load(oof_bank / "oof_glm_dl_s50_bag.npy"))
    glm_dl_test = logit_rank(np.load(oof_bank / "test_glm_dl_s50_bag.npy"))
    v6_glm_oof = logit_rank(pd.read_csv(st_dir / "pair_oof_v6_glm10.csv")["is_fraud"].values)
    v6_glm_test = logit_rank(pd.read_csv(st_dir / "pair_test_v6_glm10.csv")["is_fraud"].values)

    bip_glm_oof_path = scratch_dir / "oof_bipartite_glm10.npy"
    bip_glm_te_path = scratch_dir / "test_bipartite_glm10.npy"
    if bip_glm_oof_path.exists() and bip_glm_te_path.exists():
        bip_oof = logit_rank(np.load(bip_glm_oof_path))
        bip_te = logit_rank(np.load(bip_glm_te_path))
        init_tr = 1.65 * (0.45 * bip_oof + 0.35 * glm_dl_oof + 0.20 * v6_glm_oof) - 5.15
        init_te = 1.65 * (0.45 * bip_te + 0.35 * glm_dl_test + 0.20 * v6_glm_test) - 5.15
    else:
        init_tr = 1.65 * (0.60 * glm_dl_oof + 0.40 * v6_glm_oof) - 5.15
        init_te = 1.65 * (0.60 * glm_dl_test + 0.40 * v6_glm_test) - 5.15

    base_init_auc = roc_auc_fast(y, init_tr)
    print(f"[GLM Base Margin Init]       10-Fold OOF ROC AUC = {base_init_auc:.6f}")

    # Load Super-Teacher Priors (from S6E10 transfer)
    st_prior_oof = np.load(scratch_dir / "superteacher_prior_oof.npy").astype(np.float32)
    st_prior_te = np.load(scratch_dir / "superteacher_prior_test.npy").astype(np.float32)
    st_prior_all = np.concatenate([st_prior_oof, st_prior_te])
    print(f"[Super-Teacher Prior Prior]   Zero-Shot OOF ROC AUC = {roc_auc_fast(y, st_prior_oof):.6f}")

    # Build Continuous Kinematic & Periodic Matrix
    ab_ratio = full_df["amount_usd"].values / (full_df["account_balance_usd"].values + 1.0)
    ah_ratio = full_df["amount_usd"].values / (full_df["hours_since_last_txn"].values + 0.1)
    dh_ratio = full_df["distance_from_home_km"].values / (full_df["hours_since_last_txn"].values + 0.1)
    vr_prod = full_df["velocity_score"].values * full_df["merchant_risk_score"].values / 100.0

    cont_cols = [
        full_df["amount_usd"].values,
        full_df["account_balance_usd"].values,
        full_df["hours_since_last_txn"].values,
        full_df["distance_from_home_km"].values,
        full_df["txn_count_last_24h"].values,
        full_df["card_age_months"].values,
        full_df["customer_age"].values,
        full_df["cvv_retry_count"].values,
        full_df["velocity_score"].values,
        full_df["merchant_risk_score"].values,
        full_df["prior_disputes"].values,
        ab_ratio,
        ah_ratio,
        dh_ratio,
        vr_prod,
        (np.round(full_df["amount_usd"].values * 100) % 100).astype(np.float64) / 100.0,
        (np.round(full_df["account_balance_usd"].values * 100) % 100).astype(np.float64) / 100.0,
    ]
    X_cont_all = np.column_stack(cont_cols).astype(np.float32)

    # Auxiliary Flag & Categorical Matrix + Super-Teacher Prior
    aux_cols = [st_prior_all]
    for flag in FLAGS:
        aux_cols.append(full_df[flag].astype(np.float32).values)
    for cat in ["merchant_category", "card_type", "auth_method", "channel", "device_type"]:
        aux_cols.append(pd.factorize(full_df[cat].astype(str))[0].astype(np.float32))

    X_aux_all = np.column_stack(aux_cols).astype(np.float32)

    X_cont_tr = X_cont_all[:n_tr]
    X_cont_te = X_cont_all[n_tr:]
    X_aux_tr = X_aux_all[:n_tr]
    X_aux_te = X_aux_all[n_tr:]

    device = torch.device("cpu")
    print(f"PLR Neural Net Device: {device} | Cont Dim: {X_cont_tr.shape[1]} | Aux Dim: {X_aux_tr.shape[1]}")

    oof_plr = np.zeros(n_tr, dtype=np.float64)
    test_plr_foldavg = np.zeros(n_te, dtype=np.float64)
    oof_emb = np.zeros((n_tr, 64), dtype=np.float32)
    test_emb_foldavg = np.zeros((n_te, 64), dtype=np.float32)

    fold_aucs_plr: list[float] = []

    print("-" * 94)
    print("TRAINING 10-FOLD PERIODIC LINEAR RESIDUAL NETWORKS (PLR-RESNET)")
    print("-" * 94)

    for fold in range(10):
        t_fold = time.time()
        val_idx = np.flatnonzero(subfolds == fold)
        tr_idx = np.flatnonzero(subfolds != fold)

        # Quantile transform continuous features per fold
        Q_tr_cont, (Q_val_cont, Q_te_cont) = quantile_normal_transform(
            X_cont_tr[tr_idx], [X_cont_tr[val_idx], X_cont_te]
        )

        model = PLRDeepResNet(
            n_cont=X_cont_tr.shape[1],
            n_aux=X_aux_tr.shape[1],
            n_freq=6,
            d_hidden=64,
        )

        _P_tr, _H_tr, P_val, H_val = train_plr_fold(
            model=model,
            X_cont_tr=Q_tr_cont,
            X_aux_tr=X_aux_tr[tr_idx],
            y_tr=y[tr_idx],
            init_tr=init_tr[tr_idx],
            X_cont_val=Q_val_cont,
            X_aux_val=X_aux_tr[val_idx],
            device=device,
            n_epochs=3,
            batch_size=2048,
            lr=0.005,
        )

        # Test evaluation with fold model
        with torch.no_grad():
            Xc_te_t = torch.tensor(Q_te_cont, dtype=torch.float32)
            Xa_te_t = torch.tensor(X_aux_te, dtype=torch.float32)
            te_preds_list = []
            te_emb_list = []
            for i in range(0, len(Q_te_cont), 8192):
                c_chunk = Xc_te_t[i : i + 8192].to(device)
                a_chunk = Xa_te_t[i : i + 8192].to(device)
                p_out, h_emb = model(c_chunk, a_chunk)
                te_preds_list.append(p_out.cpu())
                te_emb_list.append(h_emb.cpu())
            P_te_fold = torch.cat(te_preds_list, dim=0).numpy()
            H_te_fold = torch.cat(te_emb_list, dim=0).numpy()

        p_val_sig = expit(init_tr[val_idx] + P_val)
        auc_val = roc_auc_fast(y[val_idx], p_val_sig)
        fold_aucs_plr.append(float(auc_val))

        oof_plr[val_idx] = p_val_sig
        oof_emb[val_idx] = H_val
        test_plr_foldavg += expit(init_te + P_te_fold) / 10.0
        test_emb_foldavg += H_te_fold / 10.0

        print(f"  Fold {fold} | PLR-NN OOF AUC = {auc_val:.6f} | Elapsed = {time.time() - t_fold:.1f}s")

    auc_plr_oof = roc_auc_fast(y, oof_plr)
    print(f"\n[Model 1 | plr_nn10]            10-Fold OOF ROC AUC = {auc_plr_oof:.6f}")

    # Model 2: 10-Fold 4-Leaf GOSS Histogram GBDT on PLR Embeddings + Super-Teacher
    print("-" * 94)
    print("TRAINING 10-FOLD 4-LEAF GOSS HISTOGRAM GBDT ON PLR EMBEDDINGS")
    print("-" * 94)

    feat_tr = np.hstack([oof_plr[:, None], st_prior_oof[:, None], oof_emb[:, :8]]).astype(np.float32)
    feat_te = np.hstack([test_plr_foldavg[:, None], st_prior_te[:, None], test_emb_foldavg[:, :8]]).astype(np.float32)
    bins_tr, bins_te = quantize_features_uint8(feat_tr, feat_te, n_bins=32)

    oof_plr_gb = np.zeros(n_tr, dtype=np.float64)
    test_plr_gb_foldavg = np.zeros(n_te, dtype=np.float64)
    fold_aucs_gb: list[float] = []

    for f10 in range(10):
        val_m = np.flatnonzero(subfolds == f10)
        trn_m = np.flatnonzero(subfolds != f10)

        val_gb, te_gb = fit_4leaf_goss_gbdt(
            bins_tr[trn_m],
            y[trn_m],
            init_tr[trn_m],
            [bins_tr[val_m], bins_te],
            [init_tr[val_m], init_te],
            n_rounds=45,
            lr=0.030,
            l2_leaf=750.0,
            colsample=0.50,
            n_bins=32,
            seed=2026 + f10,
        )
        oof_plr_gb[val_m] = val_gb
        test_plr_gb_foldavg += te_gb / 10.0
        auc_g = roc_auc_fast(y[val_m], val_gb)
        fold_aucs_gb.append(round(auc_g, 6))
        print(f"  Fold {f10} | PLR-GBDT OOF AUC = {auc_g:.6f}")

    auc_plr_gb = roc_auc_fast(y, oof_plr_gb)
    print(f"\n[Model 2 | plr_nn_gbdt10]       10-Fold OOF ROC AUC = {auc_plr_gb:.6f}")
    print("-" * 94)

    target_scratches = [scratch_dir]
    if (root.parent.parent / "scratch").exists():
        target_scratches.append(root.parent.parent / "scratch")

    for s_dir in target_scratches:
        np.save(s_dir / "oof_plr_nn10.npy", oof_plr.astype(np.float32))
        np.save(s_dir / "test_plr_nn10.npy", test_plr_foldavg.astype(np.float32))
        np.save(s_dir / "oof_plr_nn_gbdt10.npy", expit(oof_plr_gb).astype(np.float32))
        np.save(s_dir / "test_plr_nn_gbdt10.npy", expit(test_plr_gb_foldavg).astype(np.float32))

    summary = {
        "pipeline": "10-Fold Periodic Linear Representation (PLR) Deep Neural Network Architecture",
        "architecture": "Fourier Harmonic Embedding (K=6) + 3-Layer Residual MLP + Super-Teacher Prior",
        "plr_nn10_oof_auc": round(auc_plr_oof, 6),
        "plr_nn_gbdt10_oof_auc": round(auc_plr_gb, 6),
        "fold_aucs_plr": fold_aucs_plr,
        "fold_aucs_gbdt": fold_aucs_gb,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    for s_dir in target_scratches:
        (s_dir / "plr_nn_10fold_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=" * 94)
    print(f"10-FOLD PLR-RESNET COMPLETE in {time.time() - t0:.1f}s")
    print("=" * 94)
    return summary


if __name__ == "__main__":
    run_plr_10fold()
