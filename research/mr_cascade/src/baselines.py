"""
baselines.py
Reproducible baseline implementations evaluated under identical splits,
strict Train-only preprocessing, and float32 runtime input emulation:
  - Decision Tree (depth tuned on validation or fixed)
  - Logistic Regression
  - Gaussian Naive Bayes
  - Linear SVM
  - Compact 2-3 Layer MLP
  - Symmetric Early-Exit MLP (BranchyNet-style symmetric probability threshold)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


@dataclass
class BaselineEvalOutput:
    name: str
    predictions: np.ndarray
    probabilities: Optional[np.ndarray]
    stage2_invocation_rate: float
    avg_macs: float
    max_macs: int
    param_bytes: int
    scratch_bytes: int
    latency_ms_total: float
    us_per_sample: float


def _softmax_f32(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted.astype(np.float64))
    return (exps / np.sum(exps, axis=1, keepdims=True)).astype(np.float32)


def run_all_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    num_classes: int,
    seed: int = 42,
    mlp_hidden: Tuple[int, ...] = (32, 16),
    symmetric_prob_threshold: float = 0.90,
) -> List[BaselineEvalOutput]:
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int32)
    X_ca = np.asarray(X_cal, dtype=np.float64)
    y_ca = np.asarray(y_cal, dtype=np.int32)
    X_te_f32 = np.asarray(X_test, dtype=np.float32)

    D = X_tr.shape[1]
    mu = np.mean(X_tr, axis=0)
    std = np.maximum(np.std(X_tr, axis=0), 1e-6)
    inv_std = 1.0 / std
    mu_f32 = mu.astype(np.float32)
    inv_std_f32 = inv_std.astype(np.float32)

    X_tr_s = (X_tr - mu) * inv_std
    X_ca_s = (X_ca - mu) * inv_std
    X_te_s32 = ((X_te_f32 - mu_f32) * inv_std_f32).astype(np.float32)

    outputs: List[BaselineEvalOutput] = []

    # 1. Decision Tree (select best max_depth on validation/calibration split)
    best_dt = None
    best_dt_acc = -1.0
    for depth in (3, 5, 8, 12):
        dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=4, random_state=seed)
        dt.fit(X_tr.astype(np.float32), y_tr)
        acc = float(np.mean(dt.predict(X_ca.astype(np.float32)) == y_ca))
        if acc > best_dt_acc:
            best_dt_acc = acc
            best_dt = dt
    assert best_dt is not None
    t0 = time.perf_counter()
    dt_preds = best_dt.predict(X_te_f32).astype(np.int32)
    dt_probs = best_dt.predict_proba(X_te_f32).astype(np.float32)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    outputs.append(
        BaselineEvalOutput(
            name=f"DecisionTree(d={best_dt.tree_.max_depth})",
            predictions=dt_preds,
            probabilities=dt_probs,
            stage2_invocation_rate=0.0,
            avg_macs=0.0,
            max_macs=0,
            param_bytes=int(best_dt.tree_.node_count) * 16,
            scratch_bytes=0,
            latency_ms_total=dt_ms,
            us_per_sample=(dt_ms * 1000.0) / len(X_te_f32),
        )
    )

    # 2. Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_s, y_tr)
    t0 = time.perf_counter()
    lr_preds = lr.predict(X_te_s32).astype(np.int32)
    lr_probs = lr.predict_proba(X_te_s32).astype(np.float32)
    lr_ms = (time.perf_counter() - t0) * 1000.0
    lr_macs = D + num_classes * D
    outputs.append(
        BaselineEvalOutput(
            name="LogisticRegression",
            predictions=lr_preds,
            probabilities=lr_probs,
            stage2_invocation_rate=0.0,
            avg_macs=float(lr_macs),
            max_macs=lr_macs,
            param_bytes=(2 * D + num_classes * (D + 1)) * 4,
            scratch_bytes=D * 4,
            latency_ms_total=lr_ms,
            us_per_sample=(lr_ms * 1000.0) / len(X_te_f32),
        )
    )

    # 3. Gaussian Naive Bayes
    gnb = GaussianNB().fit(X_tr_s, y_tr)
    t0 = time.perf_counter()
    gnb_preds = gnb.predict(X_te_s32).astype(np.int32)
    gnb_probs = gnb.predict_proba(X_te_s32).astype(np.float32)
    gnb_ms = (time.perf_counter() - t0) * 1000.0
    gnb_macs = D + 2 * num_classes * D
    outputs.append(
        BaselineEvalOutput(
            name="GaussianNB",
            predictions=gnb_preds,
            probabilities=gnb_probs,
            stage2_invocation_rate=0.0,
            avg_macs=float(gnb_macs),
            max_macs=gnb_macs,
            param_bytes=(2 * D + num_classes * (1 + 2 * D)) * 4,
            scratch_bytes=D * 4,
            latency_ms_total=gnb_ms,
            us_per_sample=(gnb_ms * 1000.0) / len(X_te_f32),
        )
    )

    # 4. Linear SVM (LinearSVC)
    svm = LinearSVC(max_iter=5000, random_state=seed).fit(X_tr_s, y_tr)
    t0 = time.perf_counter()
    svm_scores = svm.decision_function(X_te_s32)
    svm_preds = svm.predict(X_te_s32).astype(np.int32)
    svm_ms = (time.perf_counter() - t0) * 1000.0
    if svm_scores.ndim == 1:
        svm_probs = _softmax_f32(np.column_stack([-svm_scores, svm_scores]))
    else:
        svm_probs = _softmax_f32(svm_scores)
    svm_macs = D + num_classes * D
    outputs.append(
        BaselineEvalOutput(
            name="LinearSVM",
            predictions=svm_preds,
            probabilities=svm_probs,
            stage2_invocation_rate=0.0,
            avg_macs=float(svm_macs),
            max_macs=svm_macs,
            param_bytes=(2 * D + num_classes * (D + 1)) * 4,
            scratch_bytes=D * 4,
            latency_ms_total=svm_ms,
            us_per_sample=(svm_ms * 1000.0) / len(X_te_f32),
        )
    )

    # 5. Compact 2-3 Layer MLP (identical architecture to MR-Cascade Stage 2)
    mlp = MLPClassifier(
        hidden_layer_sizes=mlp_hidden,
        activation="relu",
        max_iter=400,
        random_state=seed,
    ).fit(X_tr_s, y_tr)
    t0 = time.perf_counter()
    mlp_preds = mlp.predict(X_te_s32).astype(np.int32)
    mlp_probs = mlp.predict_proba(X_te_s32).astype(np.float32)
    mlp_ms = (time.perf_counter() - t0) * 1000.0
    mlp_macs = D + sum(int(W.shape[0] * W.shape[1]) for W in mlp.coefs_)
    mlp_param_bytes = (2 * D + sum(int(W.size + b.size) for W, b in zip(mlp.coefs_, mlp.intercepts_))) * 4
    mlp_width = max([D] + list(mlp_hidden) + [num_classes])
    outputs.append(
        BaselineEvalOutput(
            name=f"CompactMLP{mlp_hidden}",
            predictions=mlp_preds,
            probabilities=mlp_probs,
            stage2_invocation_rate=1.0,
            avg_macs=float(mlp_macs),
            max_macs=mlp_macs,
            param_bytes=mlp_param_bytes,
            scratch_bytes=2 * mlp_width * 4,
            latency_ms_total=mlp_ms,
            us_per_sample=(mlp_ms * 1000.0) / len(X_te_f32),
        )
    )

    # 6. Symmetric Early-Exit Baseline (BranchyNet-style: Stage-1 Logistic softmax prob >= threshold)
    t0 = time.perf_counter()
    s1_probs = lr.predict_proba(X_te_s32).astype(np.float32)
    s1_preds = np.argmax(s1_probs, axis=1).astype(np.int32)
    max_probs = np.max(s1_probs, axis=1)
    exit_mask = max_probs >= np.float32(symmetric_prob_threshold)
    sym_preds = np.where(exit_mask, s1_preds, mlp_preds).astype(np.int32)
    sym_probs = np.where(exit_mask[:, None], s1_probs, mlp_probs).astype(np.float32)
    sym_ms = (time.perf_counter() - t0) * 1000.0
    s2_rate = float(np.mean(~exit_mask))
    s1_only_macs = D + num_classes * D
    s2_only_macs = sum(int(W.shape[0] * W.shape[1]) for W in mlp.coefs_)
    outputs.append(
        BaselineEvalOutput(
            name=f"SymmetricEarlyExit(p>={symmetric_prob_threshold:.2f})",
            predictions=sym_preds,
            probabilities=sym_probs,
            stage2_invocation_rate=s2_rate,
            avg_macs=float(s1_only_macs) + s2_rate * float(s2_only_macs),
            max_macs=s1_only_macs + s2_only_macs,
            param_bytes=mlp_param_bytes + num_classes * (D + 1) * 4,
            scratch_bytes=2 * mlp_width * 4,
            latency_ms_total=sym_ms,
            us_per_sample=(sym_ms * 1000.0) / len(X_te_f32),
        )
    )

    return outputs

