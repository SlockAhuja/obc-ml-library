"""
ood.py
Lightweight OOD detectors for MR-Cascade (operating in float32):
  - none            : OOD disabled (for ablation A3)
  - box             : Axis-aligned standardized hypercube (max_j |x_tilde[j]| <= tau)
  - l2              : Standardized L2-squared distance (sum_j x_tilde[j]^2 <= tau)
  - diag_mahalanobis: Minimum per-class diagonal Mahalanobis squared distance
  - pca_residual    : Low-rank PCA orthogonal reconstruction error in scaled space

Physical sensor range guard [phys_min, phys_max] is applied ONLY when dataset
metadata explicitly defines valid sensor limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class OODDetector:
    method: str  # "none" | "box" | "l2" | "diag_mahalanobis" | "pca_residual"
    num_features: int
    tau_ood: float
    quantile: float = 0.99
    phys_min: Optional[np.ndarray] = None
    phys_max: Optional[np.ndarray] = None
    # Class-conditional diagonal Mahalanobis parameters (shape C x D)
    class_means: Optional[np.ndarray] = None
    class_inv_vars: Optional[np.ndarray] = None
    # PCA residual basis (shape k x D)
    pca_basis: Optional[np.ndarray] = None

    def fit(
        self,
        X_train_scaled_f32: np.ndarray,
        y_train: np.ndarray,
        X_train_raw_f32: Optional[np.ndarray] = None,
        pca_components: int = 3,
    ) -> "OODDetector":
        X_s = np.asarray(X_train_scaled_f32, dtype=np.float32)
        if self.method == "none":
            self.tau_ood = np.float32(np.finfo(np.float32).max)
            return self

        if self.method == "box":
            scores = np.max(np.abs(X_s), axis=1).astype(np.float32)
        elif self.method == "l2":
            scores = np.sum(X_s * X_s, axis=1, dtype=np.float32)
        elif self.method == "diag_mahalanobis":
            if X_train_raw_f32 is None:
                X_in = X_s
            else:
                X_in = np.asarray(X_train_raw_f32, dtype=np.float32)
            classes = np.unique(y_train)
            means = []
            inv_vars = []
            for c in classes:
                Xc = X_in[y_train == c]
                mu = np.mean(Xc, axis=0).astype(np.float32)
                var = np.var(Xc, axis=0).astype(np.float32)
                var = np.maximum(var, np.float32(1e-6))
                means.append(mu)
                inv_vars.append((1.0 / var).astype(np.float32))
            self.class_means = np.vstack(means).astype(np.float32)
            self.class_inv_vars = np.vstack(inv_vars).astype(np.float32)
            scores = self._compute_raw_scores(X_s, X_in)
        elif self.method == "pca_residual":
            k = min(pca_components, max(1, X_s.shape[1] - 1))
            cov = np.cov(X_s.astype(np.float64), rowvar=False)
            eigvals, eigvecs = np.linalg.eigh(cov)
            top_idx = np.argsort(eigvals)[::-1][:k]
            self.pca_basis = eigvecs[:, top_idx].T.astype(np.float32)  # shape (k, D)
            scores = self._compute_raw_scores(X_s, X_s)
        else:
            raise ValueError(f"Unknown OOD method: {self.method}")

        self.tau_ood = float(np.float32(np.quantile(scores, self.quantile)))
        return self

    def _compute_raw_scores(
        self,
        X_scaled_f32: np.ndarray,
        X_raw_f32: np.ndarray,
    ) -> np.ndarray:
        if self.method == "none":
            return np.zeros(X_scaled_f32.shape[0], dtype=np.float32)
        if self.method == "box":
            return np.max(np.abs(X_scaled_f32), axis=1).astype(np.float32)
        if self.method == "l2":
            return np.sum(X_scaled_f32 * X_scaled_f32, axis=1, dtype=np.float32)
        if self.method == "diag_mahalanobis":
            assert self.class_means is not None and self.class_inv_vars is not None
            # min_c sum_j (x_j - mu_{c,j})^2 * inv_var_{c,j}
            best = np.full(X_raw_f32.shape[0], np.inf, dtype=np.float32)
            for c in range(self.class_means.shape[0]):
                diff = X_raw_f32 - self.class_means[c]
                d2 = np.sum(diff * diff * self.class_inv_vars[c], axis=1, dtype=np.float32)
                best = np.minimum(best, d2)
            return best
        if self.method == "pca_residual":
            assert self.pca_basis is not None
            total_sq = np.sum(X_scaled_f32 * X_scaled_f32, axis=1, dtype=np.float32)
            proj = X_scaled_f32 @ self.pca_basis.T
            proj_sq = np.sum(proj * proj, axis=1, dtype=np.float32)
            return np.maximum(np.float32(0.0), total_sq - proj_sq).astype(np.float32)
        raise ValueError(f"Unknown OOD method: {self.method}")

    def evaluate(
        self,
        X_scaled_f32: np.ndarray,
        X_raw_f32: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return:
          ood_ok    : bool array (True iff physical bounds pass AND score <= tau_ood AND finite)
          scores    : float32 OOD distance scores
          overflow  : bool array (True if OOD score overflowed to Inf/NaN)
        """
        if self.method == "none":
            n = X_scaled_f32.shape[0]
            return np.ones(n, dtype=bool), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=bool)

        phys_ok = np.ones(X_raw_f32.shape[0], dtype=bool)
        if self.phys_min is not None and self.phys_max is not None:
            pmin = np.asarray(self.phys_min, dtype=np.float32)
            pmax = np.asarray(self.phys_max, dtype=np.float32)
            phys_ok = np.all((X_raw_f32 >= pmin) & (X_raw_f32 <= pmax), axis=1)

        scores = self._compute_raw_scores(X_scaled_f32, X_raw_f32)
        overflow = ~np.isfinite(scores)
        ood_ok = phys_ok & (~overflow) & (scores <= np.float32(self.tau_ood))
        return ood_ok, scores, overflow

    def param_count_floats(self) -> int:
        if self.method == "none":
            return 0
        if self.method == "box":
            return 1 + (2 * self.num_features if self.phys_min is not None else 0)
        if self.method == "l2":
            return 1 + (2 * self.num_features if self.phys_min is not None else 0)
        if self.method == "diag_mahalanobis":
            assert self.class_means is not None
            return 1 + 2 * self.class_means.size + (2 * self.num_features if self.phys_min is not None else 0)
        if self.method == "pca_residual":
            assert self.pca_basis is not None
            return 1 + self.pca_basis.size + (2 * self.num_features if self.phys_min is not None else 0)
        return 0

