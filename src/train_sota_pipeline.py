"""SOTA Pipeline: Digit Keys + Out-Of-Fold Target Encoding + Additive GLM + Residual Shallow LightGBM

Architecture:
1. Feature Keys:
   - Base features: categorical factorizations, boolean flags, numeric features.
   - Exact digit keys: cents, int, ten, dec, l1, l2 lengths and leading digits for floats.
   - High-signal joint interaction keys (screened via G-test).
   - Value count frequencies.
2. Out-of-fold Target Encoding:
   - Nested 5-fold inner splits for train fold rows, full train fold for val/test rows.
   - Bayesian prior smoothing (smooth=20.0).
3. Additive GLM Risk Modeling:
   - Standardized logit-transformed out-of-fold target encodings.
   - LogisticRegression(solver="newton-cholesky", C=0.3, max_iter=200, tol=1e-7).
   - Yields clean linear base margins (init_score).
4. Residual Shallow LightGBM:
   - Starts directly from GLM margin logits (init_score / eval_init_score).
   - Shallow trees (num_leaves=4, min_child_samples=100, learning_rate=0.03, colsample_bytree=0.5, subsample=0.8).
   - Fits purely on residuals, maximizing ROC-AUC without memorizing class imbalance noise.
5. Verification & Persistence:
   - Evaluates full 5-fold OOF ROC-AUC.
   - Generates test set probability predictions.
   - Saves predictions to scratch/oof_sota_model.npy and scratch/test_sota_model.npy.
"""

from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from qaggle.repo import repo_root, test_parquet_path, train_parquet_path

warnings.filterwarnings("ignore")

TARGET = "is_fraud"
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
NUMS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]
FLOATS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
FEATS = NUMS + FLAGS + CATS

JOINT = [
    ("j_category_risk", ("merchant_category", "merchant_risk_score")),
    ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
    ("j_category_amount", ("merchant_category", "q:amount_usd")),
    ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
    ("j_category_age", ("merchant_category", "customer_age")),
    ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
    ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
    ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
    ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
    ("j_scam_velocity", ("is_ai_generated_scam_attempt", "q:velocity_score")),
    ("j_age_cardage", ("customer_age", "card_age_months")),
    ("j_hour_weekday", ("time_of_day_hour", "day_of_week")),
    ("j_txn_age", ("txn_count_last_24h", "customer_age")),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def logit_func(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def build_key_table(df: pd.DataFrame) -> dict[str, np.ndarray]:
    K: dict[str, np.ndarray] = {}
    for c in FEATS:
        K[f"v_{c}"] = df[c].astype(str).values if c in CATS else df[c].values

    for c in FLOATS:
        x = df[c].values
        K[f"cents_{c}"] = (np.round(x * 100) % 100).astype(np.int64)
        K[f"int_{c}"] = np.floor(x).astype(np.int64)
        K[f"ten_{c}"] = np.floor(x / 10).astype(np.int64)
        K[f"dec_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)

        i = pd.Series(np.floor(x).astype(np.int64)).astype(str)
        K[f"l1_{c}"] = (i.str.len() * 10 + i.str[0].astype(int)).values
        K[f"l2_{c}"] = (i.str.len() * 100 + i.str[:2].astype(int)).values
    return K


def joint_col(df: pd.DataFrame, c: str) -> pd.Series:
    if c.startswith("q:"):
        return pd.qcut(df[c[2:]], 10, labels=False, duplicates="drop")
    return df[c]


def joint_code(df: pd.DataFrame, cols: tuple[str, ...]) -> np.ndarray:
    k = np.zeros(len(df), np.int64)
    for c in cols:
        u = pd.factorize(joint_col(df, c))[0]
        k = k * (u.max() + 1) + u
    return pd.factorize(k)[0]


def te_rate(k: np.ndarray, t: np.ndarray, ncat: int, prior: float, smooth: float = 20.0) -> np.ndarray:
    s = np.bincount(k, weights=t, minlength=ncat)
    n = np.bincount(k, minlength=ncat)
    return (s + prior * smooth) / (n + smooth)


def te_fold(
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    test_idx: np.ndarray,
    kmat: np.ndarray,
    y_all: np.ndarray,
    ncat: np.ndarray,
    smooth: float = 20.0,
    inner: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ya = y_all[a_idx].astype(np.float64)
    Ka = kmat[a_idx]
    Kb = kmat[b_idx]
    Kt = kmat[test_idx]

    Ea = np.zeros(Ka.shape, dtype=np.float32)
    Eb = np.zeros(Kb.shape, dtype=np.float32)
    Et = np.zeros(Kt.shape, dtype=np.float32)

    inner_folds = list(
        StratifiedKFold(inner, shuffle=True, random_state=seed).split(np.zeros(len(a_idx)), ya)
    )
    for j in range(kmat.shape[1]):
        nc = ncat[j]
        # Inner out-of-fold target encoding for training split
        for trn_in, val_in in inner_folds:
            rate_in = te_rate(Ka[trn_in, j], ya[trn_in], nc, ya[trn_in].mean(), smooth)
            Ea[val_in, j] = rate_in[Ka[val_in, j]]
        # Full training split target encoding for validation and test
        full_rate = te_rate(Ka[:, j], ya, nc, ya.mean(), smooth)
        Eb[:, j] = full_rate[Kb[:, j]]
        Et[:, j] = full_rate[Kt[:, j]]

    return Ea, Eb, Et


def main() -> None:
    t_start = time.time()
    log("Starting SOTA Pipeline Training...")

    root = repo_root()
    scratch_dir = root / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    log("Loading parquet datasets...")
    tr_df = pd.read_parquet(train_parquet_path())
    te_df = pd.read_parquet(test_parquet_path())

    for df in (tr_df, te_df):
        for flg in FLAGS:
            df[flg] = df[flg].astype("int8")

    y = tr_df[TARGET].astype(int).values
    n_train = len(tr_df)
    n_test = len(te_df)
    log(f"Train samples: {n_train:,}, Test samples: {n_test:,}, Prior fraud rate: {y.mean():.4%}")

    full_df = pd.concat([tr_df[FEATS], te_df[FEATS]], ignore_index=True)

    log("Building digit and per-value keys...")
    KEYS = build_key_table(full_df)
    KEY_NAMES = list(KEYS.keys())
    codes = [pd.factorize(pd.Series(KEYS[name]))[0].astype(np.int32) for name in KEY_NAMES]
    KMAT = np.column_stack(codes)
    NCAT = np.array([c.max() + 1 for c in codes], dtype=np.int32)
    del KEYS, codes
    log(f"Extracted {len(KEY_NAMES)} base and digit keys.")

    log("Building joint interaction keys and screening via G-test...")
    JCODES: dict[str, np.ndarray] = {}
    g_rows = []
    lgt_prior = logit_func(np.array([y.mean()]))[0]

    for name, cols in JOINT:
        j_arr = joint_code(full_df, cols).astype(np.int32)
        JCODES[name] = j_arr
        k_trn = j_arr[:n_train]
        add = np.full(n_train, -(len(cols) - 1) * lgt_prior, dtype=np.float64)
        dof = 0
        for c in cols:
            u_trn = pd.factorize(joint_col(full_df, c))[0][:n_train]
            mean_rate = np.bincount(u_trn, weights=y) / np.bincount(u_trn)
            add += logit_func(mean_rate)[u_trn]
            dof += u_trn.max()

        s = np.bincount(k_trn, weights=y)
        n = np.bincount(k_trn)
        r = np.bincount(k_trn, weights=1.0 / (1.0 + np.exp(-add))) / np.maximum(n, 1)

        with np.errstate(divide="ignore", invalid="ignore"):
            term1 = np.where(s > 0, s * np.log(s / np.maximum(n * r, 1e-12)), 0.0)
            term2 = np.where(n > s, (n - s) * np.log((n - s) / np.maximum(n * (1.0 - r), 1e-12)), 0.0)
            g_stat = 2.0 * np.sum(term1 + term2)

        deg_free = (n > 0).sum() - 1 - dof
        kept = g_stat > 1.2 * deg_free
        g_rows.append({"key": name, "G": g_stat, "df": deg_free, "kept": kept})

    kept_joints = [r["key"] for r in g_rows if r["kept"]]
    log(f"Screened joint keys: {len(kept_joints)} / {len(JOINT)} passed G-test: {kept_joints}")

    # Append kept joint keys to KMAT
    KMAT = np.column_stack([KMAT] + [JCODES[n] for n in kept_joints])
    NCAT = np.append(NCAT, [JCODES[n].max() + 1 for n in kept_joints])

    # Value counts matrix
    log("Computing value frequencies (KCNT)...")
    KCNT = np.column_stack([np.bincount(KMAT[:, j])[KMAT[:, j]] for j in range(KMAT.shape[1])]).astype(np.float32)

    # Raw features view
    raw_df = full_df[NUMS + FLAGS].copy()
    for c in CATS:
        raw_df[c] = pd.factorize(full_df[c], sort=True)[0].astype(np.int16)
    for c in FLOATS:
        raw_df[f"cents_{c}"] = (np.round(full_df[c].values * 100) % 100).astype(np.int16)
    RAWV = raw_df.values.astype(np.float32)

    # One-hot categoricals for GLM
    onehot_cats = pd.get_dummies(full_df[CATS].astype(str), dtype=np.float32).values
    glm_base = np.hstack([full_df[FLAGS].values.astype(np.float32), onehot_cats])

    test_indices = np.arange(n_train, n_train + n_test)

    # 5-fold CV using the standard random_state=42 folds
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(n_train), y))

    glm_oof = np.zeros(n_train, dtype=np.float32)
    glm_test = np.zeros(n_test, dtype=np.float32)
    oof_preds = np.zeros(n_train, dtype=np.float32)
    test_preds = np.zeros(n_test, dtype=np.float32)

    fold_scores = []
    lgb_params = {
        "objective": "binary",
        "n_estimators": 2500,
        "learning_rate": 0.03,
        "num_leaves": 4,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_lambda": 1.0,
        "max_bin": 255,
        "verbose": -1,
        "n_jobs": -1,
        "random_state": 42,
    }

    log("\n" + "=" * 60)
    log("Beginning 5-Fold Stratified Training...")
    log("=" * 60)

    for fold, (trn_idx, val_idx) in enumerate(folds):
        t_fold = time.time()
        log(f"\n--- Fold {fold + 1} / 5 ---")

        log("Computing target encodings...")
        Ea, Eb, Et = te_fold(trn_idx, val_idx, test_indices, KMAT, y, NCAT, smooth=20.0)

        log("Fitting Additive GLM (LogisticRegression newton-cholesky)...")
        scaler = StandardScaler().fit(logit_func(Ea))
        Za = scaler.transform(logit_func(Ea)).astype(np.float64)
        Zb = scaler.transform(logit_func(Eb)).astype(np.float64)
        Zt = scaler.transform(logit_func(Et)).astype(np.float64)

        Xa_glm = np.hstack([Za, glm_base[trn_idx]]).astype(np.float64)
        Xb_glm = np.hstack([Zb, glm_base[val_idx]]).astype(np.float64)
        Xt_glm = np.hstack([Zt, glm_base[test_indices]]).astype(np.float64)
        y_trn_glm = y[trn_idx].astype(np.float64)

        glm = LogisticRegression(C=0.3, max_iter=200, tol=1e-7, solver="newton-cholesky", random_state=42)
        glm.fit(Xa_glm, y_trn_glm)

        # GLM decision margin logits
        za = glm.decision_function(Xa_glm).astype(np.float32)
        zb = glm.decision_function(Xb_glm).astype(np.float32)
        zt = glm.decision_function(Xt_glm).astype(np.float32)

        glm_oof[val_idx] = zb
        glm_test += zt / 5.0
        fold_glm_auc = roc_auc_score(y[val_idx], zb)
        log(f"Fold {fold + 1} GLM Decision Logit ROC-AUC: {fold_glm_auc:.5f}")

        # Assemble tree feature matrix: Raw Features + Target Encodings + Key Counts
        Xa_tree = np.hstack([RAWV[trn_idx], Ea, KCNT[trn_idx]])
        Xb_tree = np.hstack([RAWV[val_idx], Eb, KCNT[val_idx]])
        Xt_tree = np.hstack([RAWV[test_indices], Et, KCNT[test_indices]])

        log("Training shallow LightGBM (num_leaves=4) on GLM init_score...")
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            Xa_tree,
            y[trn_idx],
            init_score=za,
            eval_set=[(Xb_tree, y[val_idx])],
            eval_init_score=[zb],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=150, verbose=False)],
        )

        best_it = model.best_iteration_
        val_margin = zb + model.predict(Xb_tree, raw_score=True)
        test_margin = zt + model.predict(Xt_tree, raw_score=True)

        oof_preds[val_idx] = expit(val_margin)
        test_preds += expit(test_margin) / 5.0

        fold_auc = roc_auc_score(y[val_idx], oof_preds[val_idx])
        fold_scores.append(fold_auc)
        log(
            f"Fold {fold + 1} Complete in {time.time() - t_fold:.1f}s | "
            f"Best Iter: {best_it} | GLM: {fold_glm_auc:.5f} -> Boosted: {fold_auc:.5f} (Δ +{fold_auc - fold_glm_auc:.5f})"
        )

    overall_glm_auc = roc_auc_score(y, glm_oof)
    overall_boosted_auc = roc_auc_score(y, oof_preds)
    elapsed_total = time.time() - t_start

    log("\n" + "=" * 60)
    log("TRAINING RESULTS SUMMARY")
    log("=" * 60)
    log(f"Overall 5-Fold GLM OOF ROC-AUC:        {overall_glm_auc:.5f}")
    log(f"Overall 5-Fold Boosted SOTA OOF ROC-AUC: {overall_boosted_auc:.5f}")
    log(f"Individual Fold Scores: {[round(s, 5) for s in fold_scores]}")
    log(f"Fold Score Mean ± Std:   {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")
    log(f"Total Pipeline Duration: {elapsed_total:.1f}s ({elapsed_total / 60.0:.2f} mins)")

    # Save OOF and test predictions
    oof_save_path = scratch_dir / "oof_sota_model.npy"
    test_save_path = scratch_dir / "test_sota_model.npy"
    np.save(oof_save_path, oof_preds)
    np.save(test_save_path, test_preds)
    log(f"Saved OOF predictions ({len(oof_preds)} rows) to: {oof_save_path}")
    log(f"Saved Test predictions ({len(test_preds)} rows) to: {test_save_path}")

    # Rank transformed versions for stacking
    rank_oof_path = scratch_dir / "oof_sota_model_ranks.npy"
    rank_test_path = scratch_dir / "test_sota_model_ranks.npy"
    np.save(rank_oof_path, (rankdata(oof_preds) - 0.5) / n_train)
    np.save(rank_test_path, (rankdata(test_preds) - 0.5) / n_test)
    log("Saved Rank normalized artifacts to scratch/")


if __name__ == "__main__":
    main()
