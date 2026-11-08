"""Step 3: Additive GLM Base Margins + Shallow Tree Boosting.

Fits a regularized Newton-Cholesky LogisticRegression model on standardized
out-of-fold target encodings, then passes base margins to shallow GBDTs (depth 2-3, leaves 4).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier


class GLMResidualBooster:
    """Additive GLM + Residual Shallow GBDT model."""

    def __init__(
        self,
        glm_c: float = 0.3,
        num_leaves: int = 4,
        learning_rate: float = 0.03,
        n_estimators: int = 1000,
        random_state: int = 42,
    ):
        self.glm_c = glm_c
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.random_state = random_state

        self.glm = LogisticRegression(
            C=self.glm_c,
            max_iter=200,
            tol=1e-7,
            solver="newton-cholesky",
        )
        self.tree = LGBMClassifier(
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            n_estimators=self.n_estimators,
            min_child_samples=100,
            colsample_bytree=0.5,
            subsample=0.8,
            random_state=self.random_state,
            verbose=-1,
            n_jobs=-1,
        )

    def fit(
        self,
        X_glm_train: np.ndarray,
        X_tree_train: np.ndarray,
        y_train: np.ndarray,
        X_glm_val: np.ndarray | None = None,
        X_tree_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> GLMResidualBooster:
        # 1. Fit GLM on dense features / target encodings
        self.glm.fit(X_glm_train.astype(np.float64), y_train.astype(np.float64))
        za_train = self.glm.decision_function(X_glm_train.astype(np.float64))

        # 2. Fit shallow tree on residuals via init_score
        if X_tree_val is not None and X_glm_val is not None and y_val is not None:
            zb_val = self.glm.decision_function(X_glm_val.astype(np.float64))
            self.tree.fit(
                X_tree_train,
                y_train,
                init_score=za_train,
                eval_set=[(X_tree_val, y_val)],
                eval_init_score=[zb_val],
                eval_metric="auc",
            )
        else:
            self.tree.fit(X_tree_train, y_train, init_score=za_train)

        return self

    def predict_margin(self, X_glm: np.ndarray, X_tree: np.ndarray) -> np.ndarray:
        glm_margin = self.glm.decision_function(X_glm.astype(np.float64))
        tree_residual = self.tree.predict(X_tree, raw_score=True)
        return glm_margin + tree_residual

    def predict_proba(self, X_glm: np.ndarray, X_tree: np.ndarray) -> np.ndarray:
        margin = self.predict_margin(X_glm, X_tree)
        p = 1.0 / (1.0 + np.exp(-margin))
        return np.column_stack([1.0 - p, p])
