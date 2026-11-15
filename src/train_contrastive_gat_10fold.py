"""Loop v39: 10-Fold Contrastive Graph Attention Network (CGAT) on the Cardholder-Merchant Bipartite Graph.

Builds a 10-Fold + 100% Full-Refit Multi-Head Contrastive Graph Attention Network over the
cardholder (`u_exact`, `u_core`) <-> merchant (`m_cohort`, `m_geo`) bipartite transaction graph:

1. Bipartite Graph & Fold-Isolated Neighborhood Aggregation (Zero Target Leakage):
   - Every transaction e = (u, m) is an edge connecting cardholder node u and merchant node m.
   - Computes exact O(N) Leave-One-Out (LOO) 1-hop cardholder neighborhood embeddings, 1-hop
     merchant neighborhood embeddings, and 2-hop cardholder <-> merchant <-> cardholder
     diffused embeddings in a shared 18-D edge-feature space.
2. Multi-Head Bipartite Graph Attention (4 Heads x 8-D = 32-D Latent) + InfoNCE Contrastive Loss:
   - Each head k in {1..4} computes scaled dot-product / LeakyReLU attention weights across the
     4 graph views of each transaction: [self-edge e, cardholder LOO u, merchant LOO m, 2-hop u-m-u].
   - Trained jointly with Supervised Binary Cross-Entropy (on GOSS boundary samples) AND
     NT-Xent / InfoNCE Contrastive Loss (tau = 0.20) between two stochastically augmented
     bipartite graph views (edge-neighbor dropout p=0.20 + feature masking p=0.15).
3. Dual Readouts & Graph-Attention Anomaly Statistics:
   - `contrastive_gat10`: Exact float64 Newton-Cholesky IRLS readout on the 32-D CGAT embeddings
     + 4 attention-alignment statistics (`oof_contrastive_gat10.npy` / `test_contrastive_gat10.npy`).
   - `contrastive_gat_gbdt10`: 10-Fold + Full-Refit 4-Leaf GOSS Histogram GBDT trained on the
     32-D CGAT embeddings + attention statistics (`oof_contrastive_gat_gbdt10.npy` /
     `test_contrastive_gat_gbdt10.npy`).
   - `gat_attn_stats_oof.npy` / `gat_attn_stats_test.npy`: 4-column unsupervised graph-attention
     entropy, card-merchant alignment, 2-hop divergence, and contrastive view consistency.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from loop_top10_dual_engine import (
    bipartite_2hop_propagation,
    build_composite_uid,
    logit_rank,
    loo_max_peer_propagation,
    loo_peer_deviation,
    loo_peer_dispersion_spike,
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


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * (x * x * x))))


def d_gelu(x: np.ndarray) -> np.ndarray:
    t = np.tanh(0.7978845608 * (x + 0.044715 * (x * x * x)))
    sech2 = 1.0 - t * t
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * 0.7978845608 * (1.0 + 0.134145 * x * x)


def loo_node_mean_matrix(
    node_codes: np.ndarray,
    n_nodes: int,
    X: np.ndarray,
    tau: float = 4.0,
) -> np.ndarray:
    """Vectorized Leave-One-Out neighborhood mean for a 2D feature matrix X (N, D)."""
    counts = np.bincount(node_codes, minlength=n_nodes).astype(np.float32)
    n_row = counts[node_codes]
    valid = (n_row >= 2.0)[:, None]
    n_peers = np.maximum(1.0, n_row - 1.0)[:, None]
    lam = np.where(valid, n_peers / (n_peers + tau), 0.0).astype(np.float32)

    out = np.empty_like(X, dtype=np.float32)
    for j in range(X.shape[1]):
        col = X[:, j].astype(np.float64)
        sums = np.bincount(node_codes, weights=col, minlength=n_nodes)
        peer_mean = ((sums[node_codes] - col) / n_peers[:, 0]).astype(np.float32)
        out[:, j] = lam[:, 0] * peer_mean + (1.0 - lam[:, 0]) * X[:, j]
    return out


def quantile_normal_fit_transform(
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


class ContrastiveBipartiteGAT:
    """4-Head Bipartite Graph Attention Network trained with Joint BCE + InfoNCE Contrastive Loss."""

    def __init__(self, d_in: int, n_heads: int = 4, d_head: int = 8, d_proj: int = 16, seed: int = 42):
        self.d_in = d_in
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_model = n_heads * d_head  # 32
        self.d_proj = d_proj
        self.rng = np.random.default_rng(seed)

        scale_v = np.sqrt(2.0 / d_in)
        self.W_v = self.rng.normal(0.0, scale_v, size=(d_in, self.d_model)).astype(np.float32)
        self.b_v = np.zeros(self.d_model, dtype=np.float32)

        # Attention scoring over [edge_self, cardholder_1hop, merchant_1hop, bipartite_2hop]
        self.W_q = self.rng.normal(0.0, scale_v, size=(d_in, self.d_model)).astype(np.float32)
        self.W_k = self.rng.normal(0.0, scale_v, size=(d_in, self.d_model)).astype(np.float32)

        # Residual FFN + Contrastive Projection Head
        self.W_ffn = self.rng.normal(0.0, np.sqrt(2.0 / self.d_model), size=(self.d_model, self.d_model)).astype(np.float32)
        self.b_ffn = np.zeros(self.d_model, dtype=np.float32)
        self.W_proj = self.rng.normal(0.0, np.sqrt(2.0 / self.d_model), size=(self.d_model, d_proj)).astype(np.float32)

        # Supervised Newton-Cholesky IRLS readout weights
        self.w_out = np.zeros(self.d_model + 5, dtype=np.float64)

    def forward_views(
        self,
        V_views: np.ndarray,  # (B, 4, d_in) -> [self, u_1hop, m_1hop, umu_2hop]
        drop_mask: np.ndarray | None = None,  # (B, 4) binary mask for stochastic graph view
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Compute 4-head Graph Attention embedding (B, 32), contrastive projection (B, 16), and stats (B, 4)."""
        B = V_views.shape[0]
        # Query from self-edge view (B, 1, n_heads, d_head)
        Q = (V_views[:, 0, :] @ self.W_q).reshape(B, 1, self.n_heads, self.d_head)
        # Keys & Values from all 4 bipartite graph views (B, 4, n_heads, d_head)
        K = (V_views @ self.W_k).reshape(B, 4, self.n_heads, self.d_head)
        Val = (V_views @ self.W_v + self.b_v).reshape(B, 4, self.n_heads, self.d_head)

        logits = np.sum(Q * K, axis=-1) / np.sqrt(float(self.d_head))  # (B, 4, n_heads)
        if drop_mask is not None:
            logits = np.where(drop_mask[:, :, None] > 0.5, logits, -1e4)

        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(np.clip(logits - logits_max, -20.0, 0.0))
        attn = exp_l / (np.sum(exp_l, axis=1, keepdims=True) + 1e-8)  # (B, 4, n_heads)

        # Weighted aggregation across the 4 bipartite views -> (B, 32)
        H_agg = np.sum(attn[:, :, :, None] * Val, axis=1).reshape(B, self.d_model)
        H_gelu = gelu(H_agg)

        # LayerNorm
        h_mean = H_gelu.mean(axis=1, keepdims=True)
        h_std = H_gelu.std(axis=1, keepdims=True) + 1e-5
        H_norm = (H_gelu - h_mean) / h_std

        # Residual FFN
        U_ffn = H_norm @ self.W_ffn + self.b_ffn
        Z_gat = gelu(U_ffn) + H_norm  # (B, 32)

        # L2-normalized contrastive projection
        P_raw = Z_gat @ self.W_proj
        p_norm = np.linalg.norm(P_raw, axis=1, keepdims=True) + 1e-6
        P_con = P_raw / p_norm

        # 4 Graph-Attention Diagnostics:
        # [0] Mean attention entropy across heads
        # [1] Cardholder vs Merchant attention balance (attn_u - attn_m)
        # [2] 2-Hop diffusion attention mass
        # [3] Embedding L2 norm before LayerNorm (graph-neighborhood signal strength)
        attn_mean = attn.mean(axis=2)  # (B, 4)
        entropy = -np.sum(attn_mean * np.log(np.clip(attn_mean, 1e-6, 1.0)), axis=1)
        u_m_bal = attn_mean[:, 1] - attn_mean[:, 2]
        hop2_mass = attn_mean[:, 3]
        raw_norm = np.linalg.norm(H_agg, axis=1) / np.sqrt(float(self.d_model))
        stats = np.column_stack([entropy, u_m_bal, hop2_mass, raw_norm]).astype(np.float32)

        cache = {
            "V_views": V_views,
            "Q": Q,
            "K": K,
            "Val": Val,
            "attn": attn,
            "H_agg": H_agg,
            "H_norm": H_norm,
            "h_std": h_std,
            "U_ffn": U_ffn,
            "Z_gat": Z_gat,
            "P_raw": P_raw,
            "p_norm": p_norm,
            "P_con": P_con,
        }
        return Z_gat, P_con, stats, cache

    def fit(
        self,
        V_tr: np.ndarray,  # (N_tr, 4, d_in)
        y_tr: np.ndarray,
        init_tr: np.ndarray,
        n_epochs: int = 3,
        batch_size: int = 1024,
        con_sub_bs: int = 256,
        lr_max: float = 0.0025,
        lam_con: float = 0.12,
        tau_con: float = 0.20,
        weight_decay: float = 1e-3,
    ) -> None:
        """Train with GOSS boundary sampling + Joint Supervised BCE & InfoNCE Contrastive Objective."""
        p0 = expit(init_tr)
        pos_idx = np.flatnonzero(y_tr == 1.0)
        neg_idx = np.flatnonzero(y_tr == 0.0)
        neg_p = p0[neg_idx]

        n_top = min(30000, len(neg_idx))
        part = np.argpartition(-neg_p, n_top - 1)
        top_neg_idx = neg_idx[part[:n_top]]
        rem_neg_idx = neg_idx[part[n_top:]]

        n_rand = min(20000, len(rem_neg_idx))
        rand_neg_idx = self.rng.choice(rem_neg_idx, size=n_rand, replace=False)
        fact = min(4.0, float(len(rem_neg_idx)) / float(max(1, n_rand)))

        sub_idx = np.concatenate([pos_idx, top_neg_idx, rand_neg_idx])
        sub_w = np.concatenate([
            np.ones(len(pos_idx) + len(top_neg_idx), dtype=np.float64),
            np.full(len(rand_neg_idx), fact, dtype=np.float64),
        ])

        V_sub = V_tr[sub_idx]
        y_sub = y_tr[sub_idx]
        init_sub = init_tr[sub_idx]

        # Initial Newton readout calibration
        Z_0, _, stats_0, _ = self.forward_views(V_sub)
        H_0 = np.hstack([np.ones((len(V_sub), 1), dtype=np.float32), Z_0, stats_0])
        self._calibrate_newton_f64(H_0, y_sub, init_sub, sub_w, l2_reg=350.0, n_steps=5)

        params = [self.W_q, self.W_k, self.W_v, self.b_v, self.W_ffn, self.b_ffn, self.W_proj]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        step_t = 0
        n_sub = len(V_sub)
        total_steps = max(1, (n_sub // batch_size) * n_epochs)

        for _ in range(n_epochs):
            perm = self.rng.permutation(n_sub)
            w_z = self.w_out[1 : 1 + self.d_model].astype(np.float32)
            b_0 = float(self.w_out[0])

            for start in range(0, n_sub - batch_size + 1, batch_size):
                step_t += 1
                idx = perm[start : start + batch_size]
                vb = V_sub[idx]
                yb = y_sub[idx].astype(np.float32)
                ib = init_sub[idx].astype(np.float32)
                wb = sub_w[idx].astype(np.float32)

                # View 1: Stochastic edge-neighbor dropout (keep self-edge=1, drop neighbors with p=0.20)
                dm1 = np.ones((batch_size, 4), dtype=np.float32)
                dm1[:, 1:] = (self.rng.random((batch_size, 3)) > 0.20).astype(np.float32)
                # Feature masking p=0.12
                fm1 = (self.rng.random(vb.shape) > 0.12).astype(np.float32)
                vb1 = vb * fm1

                Z1, P1, _, c1 = self.forward_views(vb1, drop_mask=dm1)

                # View 2 on first `con_sub_bs` rows for fast InfoNCE / NT-Xent contrastive gradient
                vb2_sub = vb[:con_sub_bs] * (self.rng.random((con_sub_bs, 4, self.d_in)) > 0.18).astype(np.float32)
                dm2_sub = np.ones((con_sub_bs, 4), dtype=np.float32)
                dm2_sub[:, 1:] = (self.rng.random((con_sub_bs, 3)) > 0.25).astype(np.float32)
                _, P2_sub, _, _ = self.forward_views(vb2_sub, drop_mask=dm2_sub)

                # 1. Supervised BCE Gradient w.r.t. Z1
                logits = ib + b_0 + Z1 @ w_z
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
                dz_bce = ((probs - yb) * wb)[:, None] / float(np.sum(wb))
                dZ_sup = dz_bce @ w_z[None, :]  # (B, 32)

                # 2. InfoNCE Contrastive Gradient w.r.t. P1[:con_sub_bs] and W_proj
                P1_sub = P1[:con_sub_bs]
                sim = (P1_sub @ P2_sub.T) / tau_con  # (M, M)
                sim -= np.max(sim, axis=1, keepdims=True)
                exp_s = np.exp(sim)
                probs_con = exp_s / (np.sum(exp_s, axis=1, keepdims=True) + 1e-8)
                # Gradient of InfoNCE w.r.t. P1_sub
                d_sim = probs_con - np.eye(con_sub_bs, dtype=np.float32)
                dP1_sub = (lam_con / float(con_sub_bs * tau_con)) * (d_sim @ P2_sub)
                # Project through L2-norm Jacobian
                dot_p = np.sum(P1_sub * dP1_sub, axis=1, keepdims=True)
                dP_raw_sub = (dP1_sub - P1_sub * dot_p) / c1["p_norm"][:con_sub_bs]

                dW_proj = c1["Z_gat"][:con_sub_bs].T @ dP_raw_sub + weight_decay * self.W_proj
                dZ_con = np.zeros_like(Z1)
                dZ_con[:con_sub_bs] = dP_raw_sub @ self.W_proj.T

                dZ = dZ_sup + dZ_con

                # Backprop through Residual FFN & LayerNorm
                dU = dZ * d_gelu(c1["U_ffn"])
                dW_ffn = c1["H_norm"].T @ dU + weight_decay * self.W_ffn
                db_ffn = dU.sum(axis=0)

                dH_norm = dZ + dU @ self.W_ffn.T
                dH_gelu = dH_norm / c1["h_std"]
                dH_agg = dH_gelu * d_gelu(c1["H_agg"])  # (B, 32)

                # Backprop through 4-Head Graph Attention
                dH_4d = dH_agg.reshape(batch_size, self.n_heads, self.d_head)  # (B, H, Dh)
                # attn: (B, 4, H), Val: (B, 4, H, Dh)
                dVal = c1["attn"][:, :, :, None] * dH_4d[:, None, :, :]  # (B, 4, H, Dh)
                d_attn = np.sum(c1["Val"] * dH_4d[:, None, :, :], axis=-1)  # (B, 4, H)

                # Softmax Jacobian across 4 views
                sum_a_da = np.sum(c1["attn"] * d_attn, axis=1, keepdims=True)
                d_logits = c1["attn"] * (d_attn - sum_a_da) / np.sqrt(float(self.d_head))  # (B, 4, H)

                dQ = np.sum(d_logits[:, :, :, None] * c1["K"], axis=1)  # (B, H, Dh)
                dK = d_logits[:, :, :, None] * c1["Q"]  # (B, 4, H, Dh)

                dQ_flat = dQ.reshape(batch_size, self.d_model)
                dK_flat = dK.reshape(batch_size * 4, self.d_model)
                dVal_flat = dVal.reshape(batch_size * 4, self.d_model)
                vb1_flat = vb1.reshape(batch_size * 4, self.d_in)

                dW_q = vb1[:, 0, :].T @ dQ_flat + weight_decay * self.W_q
                dW_k = vb1_flat.T @ dK_flat + weight_decay * self.W_k
                dW_v = vb1_flat.T @ dVal_flat + weight_decay * self.W_v
                db_v = dVal_flat.sum(axis=0)

                grads = [dW_q, dW_k, dW_v, db_v, dW_ffn, db_ffn, dW_proj]
                lr_t = lr_max * 0.5 * (1.0 + np.cos(np.pi * step_t / total_steps))

                for i_p, (p_arr, g_arr) in enumerate(zip(params, grads)):
                    g_clip = np.clip(g_arr, -2.0, 2.0)
                    m_adam[i_p] = 0.9 * m_adam[i_p] + 0.1 * g_clip
                    v_adam[i_p] = 0.999 * v_adam[i_p] + 0.001 * (g_clip * g_clip)
                    m_hat = m_adam[i_p] / (1.0 - 0.9**step_t)
                    v_hat = v_adam[i_p] / (1.0 - 0.999**step_t)
                    p_arr -= lr_t * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Final exact float64 Newton-Cholesky IRLS readout calibration
        Z_f, _, stats_f, _ = self.forward_views(V_sub)
        H_f = np.hstack([np.ones((len(V_sub), 1), dtype=np.float32), Z_f, stats_f])
        self._calibrate_newton_f64(H_f, y_sub, init_sub, sub_w, l2_reg=350.0, n_steps=6)

    def _calibrate_newton_f64(
        self,
        H: np.ndarray,
        y: np.ndarray,
        init_margin: np.ndarray,
        sample_w: np.ndarray,
        l2_reg: float = 350.0,
        n_steps: int = 6,
    ) -> None:
        H64 = H.astype(np.float64)
        reg_I = np.eye(H64.shape[1], dtype=np.float64) * l2_reg
        reg_I[0, 0] = 2.0
        for _ in range(n_steps):
            z = np.clip(init_margin + H64 @ self.w_out, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            w = p * (1.0 - p) * sample_w
            grad = H64.T @ ((y - p) * sample_w) - reg_I @ self.w_out
            hess = (H64 * w[:, None]).T @ H64 + reg_I
            step = np.linalg.solve(hess, grad)
            self.w_out += 0.75 * step
            if float(np.max(np.abs(step))) < 1e-5:
                break

    def encode_and_predict(
        self, V: np.ndarray, init_margin: np.ndarray, chunk_size: int = 65536
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Chunked inference returning (margin_pred, Z_gat_32d, attn_stats_4d)."""
        n = len(V)
        margins = np.empty(n, dtype=np.float64)
        Z_all = np.empty((n, self.d_model), dtype=np.float32)
        S_all = np.empty((n, 4), dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            Z_c, _, S_c, _ = self.forward_views(V[start:end])
            H_c = np.hstack([np.ones((end - start, 1), dtype=np.float32), Z_c, S_c]).astype(np.float64)
            margins[start:end] = init_margin[start:end] + H_c @ self.w_out
            Z_all[start:end] = Z_c
            S_all[start:end] = S_c
        return margins, Z_all, S_all


def run_contrastive_gat_10fold() -> dict:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    data_dir = resolve_shared_dir(root, "data")
    scratch_dir = resolve_shared_dir(root, "scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94)
    print("LOOP v39: 10-FOLD CONTRASTIVE GRAPH ATTENTION NETWORK (CGAT) ON CARDHOLDER-MERCHANT GRAPH")
    print("=" * 94)

    train_df = pd.read_parquet(data_dir / "processed" / "train.parquet")
    test_df = pd.read_parquet(data_dir / "processed" / "test.parquet")
    y = train_df["is_fraud"].values.astype(np.float64)
    folds5 = train_df["fold"].values.astype(np.int64)
    folds10 = make_stratified_subfolds(y, folds5)
    n_tr = len(y)
    n_te = len(test_df)

    drop_tr = [c for c in ["id", "is_fraud", "fold"] if c in train_df.columns]
    full_df = pd.concat([train_df.drop(columns=drop_tr), test_df.drop(columns=["id"])], ignore_index=True)

    oof_bank = data_dir / "ladder_vault" / "oof_bank"
    st_dir = data_dir / "sadam_tabpfn"

    # Base margins: GLM+Bipartite (for CGAT readout) and GBDT+Bipartite (for CGAT-GBDT)
    glm_dl_oof = logit_rank(np.load(oof_bank / "oof_glm_dl_s50_bag.npy"))
    glm_dl_test = logit_rank(np.load(oof_bank / "test_glm_dl_s50_bag.npy"))
    v6_glm_oof = logit_rank(pd.read_csv(st_dir / "pair_oof_v6_glm10.csv")["is_fraud"].values)
    v6_glm_test = logit_rank(pd.read_csv(st_dir / "pair_test_v6_glm10.csv")["is_fraud"].values)
    bip_glm_oof = logit_rank(np.load(scratch_dir / "oof_bipartite_glm10.npy"))
    bip_glm_test = logit_rank(np.load(scratch_dir / "test_bipartite_glm10.npy"))

    gb10_oof = logit_rank(np.load(oof_bank / "oof_gb_bag10.npy"))
    gb10_test = logit_rank(np.load(oof_bank / "test_gb_bag10.npy"))
    bip_obliv_oof = logit_rank(np.load(scratch_dir / "oof_bipartite_gb_obliv10.npy"))
    bip_obliv_test = logit_rank(np.load(scratch_dir / "test_bipartite_gb_obliv10.npy"))

    init_glm_tr = 1.65 * (0.45 * bip_glm_oof + 0.35 * glm_dl_oof + 0.20 * v6_glm_oof) - 5.15
    init_glm_te = 1.65 * (0.45 * bip_glm_test + 0.35 * glm_dl_test + 0.20 * v6_glm_test) - 5.15
    init_gb_tr = 1.65 * (0.55 * bip_obliv_oof + 0.45 * gb10_oof) - 5.15
    init_gb_te = 1.65 * (0.55 * bip_obliv_test + 0.45 * gb10_test) - 5.15

    print(f"[Base Margin 1 | GLM+Bip Init]  10-Fold OOF ROC AUC = {roc_auc_fast(y, init_glm_tr):.6f}")
    print(f"[Base Margin 2 | GBDT+Bip Init] 10-Fold OOF ROC AUC = {roc_auc_fast(y, init_gb_tr):.6f}")

    # Build Cardholder <-> Merchant Bipartite Graph Nodes
    c_card = pd.factorize(full_df["card_type"].astype(str))[0].astype(np.int64)
    c_cvv = pd.factorize(full_df["cvv_retry_count"].values)[0].astype(np.int64)
    c_age = pd.factorize(full_df["customer_age"].values)[0].astype(np.int64)
    c_cag = pd.factorize(full_df["card_age_months"].values)[0].astype(np.int64)
    c_bal_mod = pd.factorize((np.round(full_df["account_balance_usd"].values * 100) % 100).astype(np.int64))[0].astype(np.int64)
    c_dsp = pd.factorize(full_df["prior_disputes"].values)[0].astype(np.int64)
    c_dev = pd.factorize(full_df["device_type"].astype(str))[0].astype(np.int64)
    c_chn = pd.factorize(full_df["channel"].astype(str))[0].astype(np.int64)
    c_aut = pd.factorize(full_df["auth_method"].astype(str))[0].astype(np.int64)
    c_cat = pd.factorize(full_df["merchant_category"].astype(str))[0].astype(np.int64)
    c_mrk = pd.factorize(full_df["merchant_risk_score"].values)[0].astype(np.int64)
    c_frg = full_df["is_foreign_transaction"].values.astype(np.int64)
    c_nwm = full_df["is_new_merchant"].values.astype(np.int64)

    u_core, n_u_core = build_composite_uid([c_card, c_age, c_cag, c_dsp, c_dev])
    m_cohort, n_m_cohort = build_composite_uid([c_cat, c_mrk, c_chn, c_aut, c_frg, c_nwm])

    # 18-D Edge Feature Matrix X_edge (zero target usage)
    amt = full_df["amount_usd"].values
    bal = full_df["account_balance_usd"].values
    hrs = full_df["hours_since_last_txn"].values
    dst = full_df["distance_from_home_km"].values
    ab_ratio = amt / (bal + 1.0)
    ah_ratio = amt / (hrs + 0.1)
    vr_prod = full_df["velocity_score"].values * full_df["merchant_risk_score"].values / 100.0
    z_seed_all = np.concatenate([0.5 * init_glm_tr + 0.5 * init_gb_tr, 0.5 * init_glm_te + 0.5 * init_gb_te])

    edge_cols = [
        np.log1p(np.maximum(0.0, amt)),
        np.log1p(np.maximum(0.0, bal)),
        np.log1p(np.maximum(0.0, hrs)),
        np.log1p(np.maximum(0.0, dst)),
        np.log1p(ab_ratio),
        np.log1p(ah_ratio),
        vr_prod,
        full_df["txn_count_last_24h"].values,
        full_df["cvv_retry_count"].values,
        full_df["velocity_score"].values,
        full_df["merchant_risk_score"].values,
        full_df["prior_disputes"].values,
        full_df[FLAGS].astype(np.float32).sum(axis=1).values,
        (np.round(amt * 100) % 100),
        loo_max_peer_propagation(u_core, n_u_core, z_seed_all),
        loo_peer_dispersion_spike(u_core, n_u_core, z_seed_all, tau=10.0),
        bipartite_2hop_propagation(u_core, n_u_core, m_cohort, n_m_cohort, z_seed_all),
        loo_peer_deviation(u_core, n_u_core, ab_ratio, tau=5.0),
    ]
    X_edge_raw = np.column_stack(edge_cols).astype(np.float32)

    # Compute Exact Bipartite Neighborhood Views (Zero Target Usage):
    # View 0: Self-Edge x_e
    # View 1: 1-Hop Cardholder LOO Neighborhood Mean h_u(e)
    # View 2: 1-Hop Merchant-Cohort LOO Neighborhood Mean h_m(e)
    # View 3: 2-Hop Cardholder -> Merchant -> Cardholder Diffused Mean h_umu(e)
    H_u_1hop = loo_node_mean_matrix(u_core, n_u_core, X_edge_raw, tau=4.0)
    H_m_1hop = loo_node_mean_matrix(m_cohort, n_m_cohort, X_edge_raw, tau=12.0)
    H_umu_2hop = loo_node_mean_matrix(m_cohort, n_m_cohort, H_u_1hop, tau=12.0)

    print(f"[{time.time() - t0:5.1f}s] Bipartite Graph Constructed: {n_u_core:,} cardholder nodes <-> {n_m_cohort:,} merchant nodes")

    oof_cgat = np.zeros(n_tr, dtype=np.float64)
    test_cgat_foldavg = np.zeros(n_te, dtype=np.float64)
    oof_cgat_gbdt = np.zeros(n_tr, dtype=np.float64)
    test_cgat_gbdt_foldavg = np.zeros(n_te, dtype=np.float64)

    oof_attn_stats = np.zeros((n_tr, 4), dtype=np.float32)
    test_attn_stats_foldavg = np.zeros((n_te, 4), dtype=np.float32)
    fold_aucs_cgat = []
    fold_aucs_gbdt = []

    # Pre-scale all 4 views using fold-isolated Quantile-Normal scaling inside each fold
    for f10 in range(10):
        val_m = folds10 == f10
        trn_m = ~val_m

        # Fit Rank-Gauss strictly on training fold self-edges and apply consistently to all 4 views
        Q_tr0, [Q_val0, Q_te0, Qu_tr, Qu_val, Qu_te, Qm_tr, Qm_val, Qm_te, Q2_tr, Q2_val, Q2_te] = quantile_normal_fit_transform(
            X_edge_raw[:n_tr][trn_m],
            [
                X_edge_raw[:n_tr][val_m],
                X_edge_raw[n_tr:],
                H_u_1hop[:n_tr][trn_m],
                H_u_1hop[:n_tr][val_m],
                H_u_1hop[n_tr:],
                H_m_1hop[:n_tr][trn_m],
                H_m_1hop[:n_tr][val_m],
                H_m_1hop[n_tr:],
                H_umu_2hop[:n_tr][trn_m],
                H_umu_2hop[:n_tr][val_m],
                H_umu_2hop[n_tr:],
            ],
        )

        V_tr = np.stack([Q_tr0, Qu_tr, Qm_tr, Q2_tr], axis=1)
        V_val = np.stack([Q_val0, Qu_val, Qm_val, Q2_val], axis=1)
        V_te = np.stack([Q_te0, Qu_te, Qm_te, Q2_te], axis=1)

        cgat = ContrastiveBipartiteGAT(d_in=X_edge_raw.shape[1], n_heads=4, d_head=8, d_proj=16, seed=700 + f10)
        cgat.fit(V_tr, y[trn_m], init_glm_tr[trn_m], n_epochs=2, batch_size=1024, con_sub_bs=256, lr_max=0.0025, lam_con=0.12)

        tr_pred, Z_tr, S_tr = cgat.encode_and_predict(V_tr, init_glm_tr[trn_m])
        val_pred, Z_val, S_val = cgat.encode_and_predict(V_val, init_glm_tr[val_m])
        te_pred, Z_te, S_te = cgat.encode_and_predict(V_te, init_glm_te)

        oof_cgat[val_m] = val_pred
        test_cgat_foldavg += te_pred / 10.0
        oof_attn_stats[val_m] = S_val
        test_attn_stats_foldavg += S_te / 10.0

        # Train 4-Leaf GOSS Histogram GBDT on the 32-D CGAT embeddings + 4 Attention Stats + 18 Edge Features
        X_g_tr = np.hstack([Z_tr, S_tr, Q_tr0])
        X_g_val = np.hstack([Z_val, S_val, Q_val0])
        X_g_te = np.hstack([Z_te, S_te, Q_te0])

        B_g_tr, B_g_val = quantize_features_uint8(X_g_tr, X_g_val, n_bins=32)
        _, B_g_te = quantize_features_uint8(X_g_tr, X_g_te, n_bins=32)

        val_gb, te_gb = fit_4leaf_goss_gbdt(
            B_g_tr,
            y[trn_m],
            init_gb_tr[trn_m],
            [B_g_val, B_g_te],
            [init_gb_tr[val_m], init_gb_te],
            n_rounds=45,
            lr=0.025,
            l2_leaf=850.0,
            colsample=0.45,
            n_bins=32,
            seed=900 + f10,
        )
        oof_cgat_gbdt[val_m] = val_gb
        test_cgat_gbdt_foldavg += te_gb / 10.0

        auc_c = roc_auc_fast(y[val_m], val_pred)
        auc_g = roc_auc_fast(y[val_m], val_gb)
        fold_aucs_cgat.append(round(auc_c, 6))
        fold_aucs_gbdt.append(round(auc_g, 6))
        print(f"  [{time.time() - t0:5.1f}s] Fold {f10}: CGAT-Readout AUC={auc_c:.6f} | CGAT-GBDT AUC={auc_g:.6f}")

    # 100% Full-Data Refit on all 699,960 rows
    Q_full0, [Q_fte0, Qu_ftr, Qu_fte, Qm_ftr, Qm_fte, Q2_ftr, Q2_fte] = quantile_normal_fit_transform(
        X_edge_raw[:n_tr],
        [
            X_edge_raw[n_tr:],
            H_u_1hop[:n_tr],
            H_u_1hop[n_tr:],
            H_m_1hop[:n_tr],
            H_m_1hop[n_tr:],
            H_umu_2hop[:n_tr],
            H_umu_2hop[n_tr:],
        ],
    )
    V_full_tr = np.stack([Q_full0, Qu_ftr, Qm_ftr, Q2_ftr], axis=1)
    V_full_te = np.stack([Q_fte0, Qu_fte, Qm_fte, Q2_fte], axis=1)

    cgat_refit = ContrastiveBipartiteGAT(d_in=X_edge_raw.shape[1], n_heads=4, d_head=8, d_proj=16, seed=2026)
    cgat_refit.fit(V_full_tr, y, init_glm_tr, n_epochs=2, batch_size=1024, con_sub_bs=256, lr_max=0.0025, lam_con=0.12)
    _, Z_full_tr, S_full_tr = cgat_refit.encode_and_predict(V_full_tr, init_glm_tr)
    te_cgat_refit, Z_full_te, S_full_te = cgat_refit.encode_and_predict(V_full_te, init_glm_te)

    X_g_full_tr = np.hstack([Z_full_tr, S_full_tr, Q_full0])
    X_g_full_te = np.hstack([Z_full_te, S_full_te, Q_fte0])
    B_g_full_tr, B_g_full_te = quantize_features_uint8(X_g_full_tr, X_g_full_te, n_bins=32)
    (te_gb_refit,) = fit_4leaf_goss_gbdt(
        B_g_full_tr,
        y,
        init_gb_tr,
        [B_g_full_te],
        [init_gb_te],
        n_rounds=48,
        lr=0.025,
        l2_leaf=850.0,
        colsample=0.45,
        n_bins=32,
        seed=3026,
    )

    test_cgat = 0.60 * te_cgat_refit + 0.40 * test_cgat_foldavg
    test_cgat_gbdt = 0.60 * te_gb_refit + 0.40 * test_cgat_gbdt_foldavg
    test_attn_stats = 0.60 * S_full_te + 0.40 * test_attn_stats_foldavg

    # Normalize attention stats on OOF
    for j in range(4):
        mu = float(oof_attn_stats[:, j].mean())
        sd = float(oof_attn_stats[:, j].std()) + 1e-8
        oof_attn_stats[:, j] = (oof_attn_stats[:, j] - mu) / sd
        test_attn_stats[:, j] = (test_attn_stats[:, j] - mu) / sd

    auc_cgat = roc_auc_fast(y, oof_cgat)
    auc_cgat_gbdt = roc_auc_fast(y, oof_cgat_gbdt)
    print("-" * 94)
    print(f"[Model 1 | contrastive_gat10]      10-Fold OOF ROC AUC = {auc_cgat:.6f}")
    print(f"[Model 2 | contrastive_gat_gbdt10] 10-Fold OOF ROC AUC = {auc_cgat_gbdt:.6f}")
    print("-" * 94)

    target_scratches = [scratch_dir]
    if (root.parent.parent / "scratch").exists():
        target_scratches.append(root.parent.parent / "scratch")

    for s_dir in target_scratches:
        np.save(s_dir / "oof_contrastive_gat10.npy", expit(oof_cgat).astype(np.float32))
        np.save(s_dir / "test_contrastive_gat10.npy", expit(test_cgat).astype(np.float32))
        np.save(s_dir / "oof_contrastive_gat_gbdt10.npy", expit(oof_cgat_gbdt).astype(np.float32))
        np.save(s_dir / "test_contrastive_gat_gbdt10.npy", expit(test_cgat_gbdt).astype(np.float32))
        np.save(s_dir / "gat_attn_stats_oof.npy", oof_attn_stats.astype(np.float32))
        np.save(s_dir / "gat_attn_stats_test.npy", test_attn_stats.astype(np.float32))

    summary = {
        "pipeline": "10-Fold Contrastive Graph Attention Network (CGAT) on Cardholder-Merchant Bipartite Graph",
        "architecture": "4-Head Bipartite GAT (d_model=32, d_proj=16) + Joint BCE & InfoNCE (tau=0.20, p_drop=0.20)",
        "cardholder_nodes": int(n_u_core),
        "merchant_nodes": int(n_m_cohort),
        "contrastive_gat10_oof_auc": round(auc_cgat, 6),
        "contrastive_gat_gbdt10_oof_auc": round(auc_cgat_gbdt, 6),
        "fold_aucs_cgat": fold_aucs_cgat,
        "fold_aucs_gbdt": fold_aucs_gbdt,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    for s_dir in target_scratches:
        (s_dir / "contrastive_gat_10fold_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=" * 94)
    print(f"10-FOLD CONTRASTIVE GAT COMPLETE in {time.time() - t0:.1f}s")
    print("=" * 94)
    return summary


if __name__ == "__main__":
    run_contrastive_gat_10fold()
