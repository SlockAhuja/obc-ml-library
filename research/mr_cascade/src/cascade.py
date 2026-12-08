"""
cascade.py
Python reference implementation of the modified MR-Cascade architecture:
  - Stage-1 linear scorer with offline standardization folding & conditioning check
  - Margin evaluation (top1 - top2 logit difference, zero exp/log)
  - Clopper-Pearson fixed-sequence calibrated per-class risk thresholds
  - Physical sensor range guard + L2^2 / Diag-Mahalanobis / PCA-residual OOD gate
  - Stage-2 compact ReLU MLP (or alternative Decision Tree for ablation A5)
  - Explicit 5-outcome routing codes and NaN/Inf/overflow handling
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from src.calibration import ClassCalibrationRecord, calibrate_per_class_thresholds
from src.ood import OODDetector


class RouteFlag(IntEnum):
    ROUTE_FAST_EXIT = 1
    ROUTE_LOW_MARGIN = 2
    ROUTE_OOD_ESCALATED = 3
    ROUTE_REJECTED = 4
    ROUTE_OVERFLOW = 5


@dataclass
class CascadePredictionResult:
    status_ok: np.ndarray      # bool per sample
    predictions: np.ndarray    # int32 (-1 on rejected/overflow)
    stages: np.ndarray         # int32 (1, 2, or 0 on error)
    route_flags: np.ndarray    # int32 (RouteFlag values)
    margins: np.ndarray        # float32
    ood_scores: np.ndarray     # float32
    stage2_invocation_rate: float
    fast_exit_rate: float
    ood_escalation_rate: float
    rejected_count: int
    overflow_count: int
    avg_macs: float
    max_macs: int
    latency_ms_total: float
    us_per_sample: float


class MRCascadeClassifier:
    def __init__(
        self,
        num_classes: int,
        class_names: Sequence[str],
        critical_classes: Sequence[int],
        ood_method: str = "l2",
        ood_quantile: float = 0.99,
        pca_components: int = 3,
        phys_min: Optional[np.ndarray] = None,
        phys_max: Optional[np.ndarray] = None,
        stage2_kind: str = "mlp",  # "mlp" | "decision_tree" | "none"
        stage2_hidden: Tuple[int, ...] = (32, 16),
        stage2_dt_depth: int = 8,
        use_margin_gate: bool = True,
        use_risk_calibration: bool = True,
        naive_prob_threshold: float = 0.90,
        fwer_delta: float = 0.05,
        alpha_nominal: float = 0.01,
        alpha_fault: float = 0.02,
        disable_critical_fault_exit: bool = True,
        grid_size: int = 20,
        float32_margin_eps: float = 1e-5,
        seed: int = 42,
    ) -> None:
        self.num_classes = num_classes
        self.class_names = list(class_names)
        self.critical_classes = tuple(critical_classes)
        self.ood_method = ood_method
        self.ood_quantile = ood_quantile
        self.pca_components = pca_components
        self.phys_min = phys_min
        self.phys_max = phys_max
        self.stage2_kind = stage2_kind
        self.stage2_hidden = stage2_hidden
        self.stage2_dt_depth = stage2_dt_depth
        self.use_margin_gate = use_margin_gate
        self.use_risk_calibration = use_risk_calibration
        self.naive_prob_threshold = naive_prob_threshold
        self.fwer_delta = fwer_delta
        self.alpha_nominal = alpha_nominal
        self.alpha_fault = alpha_fault
        self.disable_critical_fault_exit = disable_critical_fault_exit
        self.grid_size = grid_size
        self.float32_margin_eps = float32_margin_eps
        self.seed = seed

        # Learned parameters (populated on fit)
        self.num_features: int = 0
        self.mean_f32: np.ndarray = np.empty(0, dtype=np.float32)
        self.inv_std_f32: np.ndarray = np.empty(0, dtype=np.float32)
        self.s1_W_f32: np.ndarray = np.empty(0, dtype=np.float32)
        self.s1_b_f32: np.ndarray = np.empty(0, dtype=np.float32)
        self.s1_W_folded_f32: np.ndarray = np.empty(0, dtype=np.float32)
        self.s1_b_folded_f32: np.ndarray = np.empty(0, dtype=np.float32)
        self.use_folded_weights: bool = False
        self.folding_max_rel_err: float = 0.0

        self.ood_detector: Optional[OODDetector] = None
        self.exit_thresholds: np.ndarray = np.empty(0, dtype=np.float32)
        self.calibration_records: List[ClassCalibrationRecord] = []

        # Stage-2 weights (MLP extracted to float32 numpy arrays or DT object)
        self.s2_weights: List[np.ndarray] = []
        self.s2_biases: List[np.ndarray] = []
        self.s2_dt: Optional[DecisionTreeClassifier] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> "MRCascadeClassifier":
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int32)
        X_ca = np.asarray(X_cal, dtype=np.float64)
        y_ca = np.asarray(y_cal, dtype=np.int32)

        self.num_features = X_tr.shape[1]

        # 1. Standardization parameters fit STRICTLY on X_train
        mu64 = np.mean(X_tr, axis=0)
        std64 = np.std(X_tr, axis=0)
        std64 = np.maximum(std64, 1e-6)
        inv_std64 = 1.0 / std64

        self.mean_f32 = mu64.astype(np.float32)
        self.inv_std_f32 = inv_std64.astype(np.float32)

        X_tr_s64 = (X_tr - mu64) * inv_std64
        X_tr_s32 = ((X_tr.astype(np.float32) - self.mean_f32) * self.inv_std_f32).astype(np.float32)

        # 2. Fit Stage-1 linear scorer (Logistic Regression)
        s1_clf = LogisticRegression(
            max_iter=1000,
            random_state=self.seed,
        )
        s1_clf.fit(X_tr_s64, y_tr)

        W1_64 = np.zeros((self.num_classes, self.num_features), dtype=np.float64)
        b1_64 = np.zeros(self.num_classes, dtype=np.float64)
        if self.num_classes == 2 and s1_clf.coef_.shape[0] == 1:
            # Binary representation: class 1 logit = +w*x + b, class 0 logit = -(w*x + b)/?
            # Equivalent 2-logit representation with exact softmax/margin: [-0.5*z, +0.5*z] -> margin = |z|
            W1_64[0] = -0.5 * s1_clf.coef_[0]
            W1_64[1] = +0.5 * s1_clf.coef_[0]
            b1_64[0] = -0.5 * s1_clf.intercept_[0]
            b1_64[1] = +0.5 * s1_clf.intercept_[0]
        else:
            W1_64[:] = s1_clf.coef_
            b1_64[:] = s1_clf.intercept_

        self.s1_W_f32 = W1_64.astype(np.float32)
        self.s1_b_f32 = b1_64.astype(np.float32)

        # Conditioning check for offline weight folding into raw x
        W_fold_64 = W1_64 * inv_std64[None, :]
        b_fold_64 = b1_64 - np.sum(W_fold_64 * mu64[None, :], axis=1)
        self.s1_W_folded_f32 = W_fold_64.astype(np.float32)
        self.s1_b_folded_f32 = b_fold_64.astype(np.float32)

        z_ref_64 = X_tr_s64 @ W1_64.T + b1_64
        z_fold_32 = (X_tr.astype(np.float32) @ self.s1_W_folded_f32.T + self.s1_b_folded_f32).astype(np.float32)
        denom = np.maximum(1.0, np.max(np.abs(z_ref_64)))
        self.folding_max_rel_err = float(np.max(np.abs(z_ref_64 - z_fold_32.astype(np.float64))) / denom)
        self.use_folded_weights = self.folding_max_rel_err <= 1e-5

        # 3. Fit OOD detector strictly on X_train
        self.ood_detector = OODDetector(
            method=self.ood_method,
            num_features=self.num_features,
            tau_ood=0.0,
            quantile=self.ood_quantile,
            phys_min=self.phys_min,
            phys_max=self.phys_max,
        ).fit(
            X_tr_s32,
            y_tr,
            X_train_raw_f32=X_tr.astype(np.float32),
            pca_components=self.pca_components,
        )

        # 4. Fit Stage-2 model strictly on X_train
        if self.stage2_kind == "mlp":
            mlp = MLPClassifier(
                hidden_layer_sizes=self.stage2_hidden,
                activation="relu",
                max_iter=400,
                random_state=self.seed,
            )
            mlp.fit(X_tr_s64, y_tr)
            self.s2_weights = [w.T.astype(np.float32) for w in mlp.coefs_]  # (out_dim, in_dim)
            self.s2_biases = [b.astype(np.float32) for b in mlp.intercepts_]
            self.s2_dt = None
        elif self.stage2_kind == "decision_tree":
            self.s2_dt = DecisionTreeClassifier(
                max_depth=self.stage2_dt_depth,
                min_samples_leaf=4,
                random_state=self.seed,
            ).fit(X_tr.astype(np.float32), y_tr)
            self.s2_weights = []
            self.s2_biases = []
        elif self.stage2_kind == "none":
            self.s2_weights = []
            self.s2_biases = []
            self.s2_dt = None
        else:
            raise ValueError(f"Unknown stage2_kind: {self.stage2_kind}")

        # 5. Calibrate Stage-1 exit thresholds strictly on X_cal (using float32 runtime scores)
        X_ca_f32 = X_ca.astype(np.float32)
        X_ca_s32 = ((X_ca_f32 - self.mean_f32) * self.inv_std_f32).astype(np.float32)
        ood_ok_cal, _, _ = self.ood_detector.evaluate(X_ca_s32, X_ca_f32)
        z1_cal, y1_cal, margins_cal = self._eval_stage1_f32(X_ca_f32, X_ca_s32)

        if self.stage2_kind == "none":
            # Ablation A4: No Stage 2 -> exit everything at Stage 1
            self.exit_thresholds = np.zeros(self.num_classes, dtype=np.float32)
            self.calibration_records = []
        elif not self.use_margin_gate:
            # Ablation A1: Without Margin Gate (always exit if OOD passes; or always escalate)
            # Here: if use_margin_gate=False, exit whenever OOD passes (threshold 0.0)
            self.exit_thresholds = np.zeros(self.num_classes, dtype=np.float32)
            self.calibration_records = []
        elif not self.use_risk_calibration:
            # Ablation A2: Naive symmetric probability threshold without Clopper-Pearson
            # p_max >= p_thr <=> m >= ln((C - 1) * p_thr / (1 - p_thr)) for worst-case bound
            # or exact softmax check; here convert symmetric binary-like logit margin ln(p/(1-p))
            p = self.naive_prob_threshold
            tau_naive = float(np.log((self.num_classes - 1) * p / (1.0 - p)))
            self.exit_thresholds = np.full(self.num_classes, np.float32(tau_naive), dtype=np.float32)
            self.calibration_records = []
        else:
            self.exit_thresholds, self.calibration_records = calibrate_per_class_thresholds(
                y_cal_true=y_ca,
                y_cal_pred1=y1_cal,
                margins_f32=margins_cal,
                ood_ok_cal=ood_ok_cal,
                num_classes=self.num_classes,
                class_names=self.class_names,
                critical_classes=self.critical_classes,
                fwer_delta=self.fwer_delta,
                alpha_nominal=self.alpha_nominal,
                alpha_fault=self.alpha_fault,
                disable_critical_fault_exit=self.disable_critical_fault_exit,
                grid_size=self.grid_size,
                float32_margin_eps=self.float32_margin_eps,
            )

        return self

    def _eval_stage1_f32(
        self,
        X_raw_f32: np.ndarray,
        X_scaled_f32: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.use_folded_weights:
            logits = (X_raw_f32 @ self.s1_W_folded_f32.T + self.s1_b_folded_f32).astype(np.float32)
        else:
            logits = (X_scaled_f32 @ self.s1_W_f32.T + self.s1_b_f32).astype(np.float32)

        y1 = np.argmax(logits, axis=1).astype(np.int32)
        # Top-2 margin
        sorted_logits = np.sort(logits, axis=1)
        margins = (sorted_logits[:, -1] - sorted_logits[:, -2]).astype(np.float32)
        return logits, y1, margins

    def _eval_stage2_f32(
        self,
        X_raw_f32: np.ndarray,
        X_scaled_f32: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.stage2_kind == "decision_tree":
            assert self.s2_dt is not None
            preds = self.s2_dt.predict(X_raw_f32).astype(np.int32)
            return preds, np.ones(len(preds), dtype=bool)

        h = X_scaled_f32
        num_layers = len(self.s2_weights)
        for l_idx in range(num_layers):
            W = self.s2_weights[l_idx]
            b = self.s2_biases[l_idx]
            h = (h @ W.T + b).astype(np.float32)
            if l_idx + 1 < num_layers:
                h = np.maximum(np.float32(0.0), h).astype(np.float32)

        finite_ok = np.all(np.isfinite(h), axis=1)
        preds = np.where(finite_ok, np.argmax(h, axis=1), -1).astype(np.int32)
        return preds, finite_ok

    def stage1_macs(self) -> int:
        ood_macs = self.num_features if self.ood_method in ("l2", "diag_mahalanobis") else 0
        if self.ood_method == "pca_residual" and self.ood_detector and self.ood_detector.pca_basis is not None:
            ood_macs = self.num_features * (self.ood_detector.pca_basis.shape[0] + 1)
        scale_macs = 0 if self.use_folded_weights else self.num_features
        return scale_macs + ood_macs + (self.num_classes * self.num_features)

    def stage2_macs(self) -> int:
        if self.stage2_kind == "decision_tree" or self.stage2_kind == "none":
            return 0
        return sum(int(W.shape[0] * W.shape[1]) for W in self.s2_weights)

    def memory_footprint_bytes(self) -> Dict[str, int]:
        s1_bytes = int(self.s1_W_f32.size + self.s1_b_f32.size + self.mean_f32.size + self.inv_std_f32.size) * 4
        cal_bytes = int(self.exit_thresholds.size) * 4
        ood_bytes = (self.ood_detector.param_count_floats() * 4) if self.ood_detector else 0
        if self.stage2_kind == "mlp":
            s2_bytes = sum(int(W.size + b.size) * 4 for W, b in zip(self.s2_weights, self.s2_biases))
            width = max([self.num_features] + [int(W.shape[0]) for W in self.s2_weights])
            scratch_bytes = 2 * width * 4
        elif self.stage2_kind == "decision_tree" and self.s2_dt is not None:
            s2_bytes = int(self.s2_dt.tree_.node_count) * 16
            scratch_bytes = self.num_features * 4
        else:
            s2_bytes = 0
            scratch_bytes = self.num_features * 4
        return {
            "stage1_and_scaling_bytes": s1_bytes,
            "calibration_bytes": cal_bytes,
            "ood_bytes": ood_bytes,
            "stage2_params_bytes": s2_bytes,
            "static_scratch_ram_bytes": scratch_bytes,
            "total_params_bytes": s1_bytes + cal_bytes + ood_bytes + s2_bytes,
            "dynamic_heap_bytes": 0,
        }

    def predict_detailed(self, X: np.ndarray) -> CascadePredictionResult:
        assert self.ood_detector is not None
        X_in = np.asarray(X)
        n = X_in.shape[0]

        t0 = time.perf_counter()

        # Check feature dimension
        if X_in.ndim != 2 or X_in.shape[1] != self.num_features:
            raise ValueError(f"Expected shape (N, {self.num_features}), got {X_in.shape}")

        X_f32 = X_in.astype(np.float32)
        input_finite = np.all(np.isfinite(X_f32), axis=1)

        # Allocate result buffers
        status_ok = np.zeros(n, dtype=bool)
        predictions = np.full(n, -1, dtype=np.int32)
        stages = np.zeros(n, dtype=np.int32)
        route_flags = np.full(n, int(RouteFlag.ROUTE_REJECTED), dtype=np.int32)
        margins = np.zeros(n, dtype=np.float32)
        ood_scores = np.zeros(n, dtype=np.float32)

        valid_idx = np.where(input_finite)[0]
        if len(valid_idx) > 0:
            Xv = X_f32[valid_idx]
            Xv_s = ((Xv - self.mean_f32) * self.inv_std_f32).astype(np.float32)
            scale_overflow = ~np.all(np.isfinite(Xv_s), axis=1)

            ood_ok, ood_sc, ood_overflow = self.ood_detector.evaluate(Xv_s, Xv)
            logits1, y1, m1 = self._eval_stage1_f32(Xv, Xv_s)
            s1_overflow = (~np.all(np.isfinite(logits1), axis=1)) | (~np.isfinite(m1))
            any_s1_overflow = scale_overflow | ood_overflow | s1_overflow

            # Evaluate exit conditions
            taus = self.exit_thresholds[y1]
            tau_valid = np.isfinite(taus) & (taus >= np.float32(0.0))
            fast_mask = (~any_s1_overflow) & ood_ok & tau_valid & (m1 >= taus)

            # Record overflow rows
            ov_global = valid_idx[any_s1_overflow]
            route_flags[ov_global] = int(RouteFlag.ROUTE_OVERFLOW)
            ood_scores[valid_idx] = ood_sc
            margins[valid_idx] = m1

            # Record fast-exit rows
            fast_global = valid_idx[fast_mask]
            status_ok[fast_global] = True
            predictions[fast_global] = y1[fast_mask]
            stages[fast_global] = 1
            route_flags[fast_global] = int(RouteFlag.ROUTE_FAST_EXIT)

            # Escalate remaining finite non-overflow rows to Stage 2
            esc_local = (~any_s1_overflow) & (~fast_mask)
            if np.any(esc_local):
                esc_global = valid_idx[esc_local]
                if self.stage2_kind == "none":
                    status_ok[esc_global] = True
                    predictions[esc_global] = y1[esc_local]
                    stages[esc_global] = 1
                    route_flags[esc_global] = int(RouteFlag.ROUTE_FAST_EXIT)
                else:
                    y2, s2_finite = self._eval_stage2_f32(Xv[esc_local], Xv_s[esc_local])
                    s2_ok_global = esc_global[s2_finite]
                    s2_ov_global = esc_global[~s2_finite]

                    status_ok[s2_ok_global] = True
                    predictions[s2_ok_global] = y2[s2_finite]
                    stages[s2_ok_global] = 2

                    ood_esc_mask = ~ood_ok[esc_local]
                    for loc_i, glob_i in enumerate(esc_global):
                        if not s2_finite[loc_i]:
                            route_flags[glob_i] = int(RouteFlag.ROUTE_OVERFLOW)
                            stages[glob_i] = 0
                        elif ood_esc_mask[loc_i]:
                            route_flags[glob_i] = int(RouteFlag.ROUTE_OOD_ESCALATED)
                        else:
                            route_flags[glob_i] = int(RouteFlag.ROUTE_LOW_MARGIN)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_valid = max(1, int(np.sum(status_ok)))
        n_s2 = int(np.sum(stages == 2))
        n_fast = int(np.sum(route_flags == int(RouteFlag.ROUTE_FAST_EXIT)))
        n_ood_esc = int(np.sum(route_flags == int(RouteFlag.ROUTE_OOD_ESCALATED)))

        s1_mac = self.stage1_macs()
        s2_mac = self.stage2_macs()
        s2_rate = float(n_s2) / float(n_valid)
        avg_macs = float(s1_mac) + s2_rate * float(s2_mac)

        return CascadePredictionResult(
            status_ok=status_ok,
            predictions=predictions,
            stages=stages,
            route_flags=route_flags,
            margins=margins,
            ood_scores=ood_scores,
            stage2_invocation_rate=s2_rate,
            fast_exit_rate=float(n_fast) / float(n_valid),
            ood_escalation_rate=float(n_ood_esc) / float(n_valid),
            rejected_count=int(np.sum(route_flags == int(RouteFlag.ROUTE_REJECTED))),
            overflow_count=int(np.sum(route_flags == int(RouteFlag.ROUTE_OVERFLOW))),
            avg_macs=avg_macs,
            max_macs=s1_mac + s2_mac,
            latency_ms_total=elapsed_ms,
            us_per_sample=(elapsed_ms * 1000.0) / float(max(1, n)),
        )

