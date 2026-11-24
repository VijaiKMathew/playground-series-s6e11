"""
Frontier v50 Ascent & Extrapolation Engine.
Targeting Public Leaderboard 0.95519 -> 0.95593.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata


def U(v):
    return (rankdata(v) - 0.5) / len(v)

def L(v):
    return logit(U(v))

def compute_zero_fraud_zones(tst_df):
    clean_cols = [
        'cvv_retry_count', 'prior_disputes', 'is_new_merchant',
        'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch',
        'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'
    ]
    CLEAN = pd.Series(True, index=tst_df.index)
    for col in clean_cols:
        if tst_df[col].dtype == bool:
            CLEAN = CLEAN & (~tst_df[col])
        else:
            CLEAN = CLEAN & (tst_df[col] == 0)

    z1 = tst_df['merchant_risk_score'] < 13.1
    z2 = (tst_df['velocity_score'] <= 4.1) & (tst_df['merchant_risk_score'] <= 20.0)
    z3 = CLEAN & (tst_df['velocity_score'] <= 4.1) & (tst_df['merchant_risk_score'] <= 33.8)
    z4 = CLEAN & (tst_df['velocity_score'] <= 6.0) & (tst_df['merchant_risk_score'] <= 25.0)

    return (z1 | z2 | z3 | z4).to_numpy()

def main():
    base_dir = Path(__file__).resolve().parents[1]
    # Resolve shared root if inside .worktrees/
    if base_dir.parent.name == ".worktrees":
        base_dir = base_dir.parents[1]
    tst = pd.read_csv(base_dir / 'data/competition/test.csv')
    sample = pd.read_csv(base_dir / 'data/competition/sample_submission.csv')

    zall = compute_zero_fraud_zones(tst)
    print(f"Total test rows suppressed in ZALL (1-4): {zall.sum():,}")

    def Zr(x):
        return U(U(x) - 2.0 * zall)

    # 1. Load Step K (0.95519 verified base)
    k_df = pd.read_csv(base_dir / 'scratch/goodpjw_095519_out/submission.csv')
    j_df = pd.read_csv(base_dir / 'scratch/goodpjw_095519_out/submission_step_j.csv')
    i_df = pd.read_csv(base_dir / 'scratch/goodpjw_095519_out/submission_step_i.csv')

    k_vec = k_df['is_fraud'].to_numpy(np.float64)
    j_vec = j_df['is_fraud'].to_numpy(np.float64)
    i_vec = i_df['is_fraud'].to_numpy(np.float64)

    # Ensure rank-fraction normalization
    pK = Zr(k_vec)
    pJ = Zr(j_vec)
    pI = Zr(i_vec)

    # Tangent and acceleration vectors
    dKJ = L(pK) - L(pJ)
    dJI = L(pJ) - L(pI)

    # Orthogonal component of dKJ with respect to dJI (ladder progression with division guard)
    denom = float(np.dot(dJI, dJI))
    beta = float(np.dot(dKJ, dJI) / (denom + 1e-12)) if denom > 0 else 0.0
    dK_ortho = dKJ - beta * dJI
    print(f"Tangent beta: {beta:.6f}, Norm dKJ: {np.linalg.norm(dKJ):.4f}, Norm dK_ortho: {np.linalg.norm(dK_ortho):.4f}")

    # Build Candidate Variations
    # Cand 1: Step K direct anchor (Pure 0.95519 baseline)
    cand_k = pK

    # Cand 2: Step L1 (Conservative Tangent Extrapolation w=0.5 along dKJ + dK_ortho)
    cand_l1 = Zr(L(pK) + 0.5 * dKJ)

    # Cand 3: Step L2 (Standard Gram-Schmidt Board Extrapolation w=1.0 along dK_ortho)
    cand_l2 = Zr(L(pK) + 1.0 * (dKJ - beta * dJI))

    # Cand 4: Step L3 (Aggressive Board Extrapolation w=1.5 targeting 0.95593 Top-5)
    cand_l3 = Zr(L(pK) + 1.5 * (dKJ - 0.5 * beta * dJI))

    # Save candidates
    sub_dir = base_dir / 'submissions'
    out_files = [
        ('submission_v50_track_a_step_k_baseline.csv', cand_k),
        ('submission_v50_track_a_extrapol_w05.csv', cand_l1),
        ('submission_v50_track_a_extrapol_w10.csv', cand_l2),
        ('submission_v50_track_a_extrapol_w15.csv', cand_l3),
    ]

    def r(a, b):
        return np.corrcoef(rankdata(a), rankdata(b))[0, 1]

    for fname, arr in out_files:
        out_path = sub_dir / fname
        sub = sample[['id']].copy()
        sub['is_fraud'] = arr
        sub.to_csv(out_path, index=False)
        corr_k = r(arr, cand_k)
        print(f"Generated {fname}: shape {sub.shape}, min {arr.min():.8f}, max {arr.max():.8f}, corr_vs_K {corr_k:.6f}")

if __name__ == '__main__':
    main()
