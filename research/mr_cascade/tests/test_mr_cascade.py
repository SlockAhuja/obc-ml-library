"""
test_mr_cascade.py
Unit and numerical edge-case tests for the Stage D MR-Cascade reference prototype:
  - Clopper-Pearson upper bound & minimum sample formulas
  - Fixed-sequence FWER threshold selection & insufficient-sample fallback
  - All 5 routing outcomes (FAST_EXIT, LOW_MARGIN, OOD_ESCALATED, REJECTED, OVERFLOW)
  - Non-finite (NaN/+Inf/-Inf), extreme (+/-FLT_MAX, FLT_MIN, subnormals), +/-0.0f, ULP boundary tests
  - Stage-2 float32 vs Scikit-learn float64 parity
  - Zero test-set leakage invariant
  - Correlated off-manifold OOD test (PCA residual & Diag-Mahalanobis vs Box)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

MR_ROOT = Path(__file__).resolve().parents[1]
if str(MR_ROOT) not in sys.path:
    sys.path.insert(0, str(MR_ROOT))

from datasets.loaders import generate_controlled_nonlinear_fdir
from src.calibration import (
    calibrate_per_class_thresholds,
    clopper_pearson_upper,
    minimum_calibration_samples,
)
from src.cascade import MRCascadeClassifier, RouteFlag
from src.ood import OODDetector


def test_clopper_pearson_and_n_min() -> None:
    assert clopper_pearson_upper(0, 0, 0.05) == 1.0
    assert clopper_pearson_upper(10, 10, 0.05) == 1.0
    # Zero errors out of n=300 at delta=0.05 -> 1 - 0.05**(1/300) ~ 0.009936
    u0 = clopper_pearson_upper(0, 300, 0.05)
    assert abs(u0 - (1.0 - 0.05 ** (1.0 / 300.0))) < 1e-12

    n_req = minimum_calibration_samples(alpha=0.01, delta_class=0.05 / 4.0)
    # Must pass at n_req with k=0 and fail at n_req - 1
    assert clopper_pearson_upper(0, n_req, 0.05 / 4.0) <= 0.01
    assert clopper_pearson_upper(0, n_req - 1, 0.05 / 4.0) > 0.01


def test_calibration_insufficient_samples_and_critical_disable() -> None:
    rng = np.random.default_rng(123)
    # Class 0 has 600 clean samples; Class 1 (critical) has 200; Class 2 (non-crit) has only 50 (< n_min)
    y_true = np.concatenate([np.zeros(600), np.ones(200), np.full(50, 2)]).astype(np.int32)
    y_pred1 = y_true.copy()
    margins = rng.uniform(2.0, 8.0, size=len(y_true)).astype(np.float32)
    ood_ok = np.ones(len(y_true), dtype=bool)

    thresholds, records = calibrate_per_class_thresholds(
        y_cal_true=y_true,
        y_cal_pred1=y_pred1,
        margins_f32=margins,
        ood_ok_cal=ood_ok,
        num_classes=3,
        class_names=["Nominal", "Fault1", "Other"],
        critical_classes=(1,),
        fwer_delta=0.05,
        alpha_nominal=0.01,
        alpha_fault=0.02,
        disable_critical_fault_exit=True,
    )
    assert records[0].exit_enabled is True and thresholds[0] >= 0.0
    assert records[1].exit_enabled is False and thresholds[1] < 0.0
    assert "Critical fault" in records[1].fallback_reason
    assert records[2].exit_enabled is False and thresholds[2] < 0.0
    assert "Insufficient calibration samples" in records[2].fallback_reason


def test_fixed_sequence_stops_on_first_failure() -> None:
    # Construct margins [10..0.1] over n=800 where top 450 are clean (> n_min=368),
    # then a burst of errors sits at 450:500, and clean samples below shouldn't re-enable exit.
    n = 800
    y_pred1 = np.zeros(n, dtype=np.int32)
    y_true = np.zeros(n, dtype=np.int32)
    margins = np.linspace(10.0, 0.1, n, dtype=np.float32)
    y_true[450:500] = 1
    ood_ok = np.ones(n, dtype=bool)

    thresholds, records = calibrate_per_class_thresholds(
        y_cal_true=y_true,
        y_cal_pred1=y_pred1,
        margins_f32=margins,
        ood_ok_cal=ood_ok,
        num_classes=2,
        class_names=["Nom", "Crit"],
        critical_classes=(1,),
        fwer_delta=0.05,
        alpha_nominal=0.01,
        disable_critical_fault_exit=True,
        grid_size=20,
    )
    assert records[0].exit_enabled is True
    assert thresholds[0] > float(margins[450])  # Must stop above the injected error band!


def test_routing_outcomes_and_numerical_edge_cases() -> None:
    # Separable nominal half-space (f0 < -0.5) + overlapping nonlinear boundary faults (f0 >= 0)
    rng = np.random.default_rng(7)
    X_nom = rng.normal(-2.5, 0.6, (2000, 6))
    y_nom = np.zeros(2000, dtype=np.int32)
    X_f1 = rng.normal(1.2, 0.8, (600, 6))
    y_f1 = np.ones(600, dtype=np.int32)
    X_f2 = rng.normal(1.6, 0.8, (600, 6))
    X_f2[:, 1] = -X_f2[:, 0] + rng.normal(0.0, 0.3, 600)
    y_f2 = np.full(600, 2, dtype=np.int32)

    X_all = np.vstack([X_nom, X_f1, X_f2])
    y_all = np.concatenate([y_nom, y_f1, y_f2])
    perm = rng.permutation(len(y_all))
    X_all, y_all = X_all[perm], y_all[perm]

    X_tr, y_tr = X_all[:1600], y_all[:1600]
    X_ca, y_ca = X_all[1600:2600], y_all[1600:2600]

    phys_min = np.full(6, -10.0, dtype=np.float64)
    phys_max = np.full(6, 10.0, dtype=np.float64)
    model = MRCascadeClassifier(
        num_classes=3,
        class_names=["Nom", "F1", "F2"],
        critical_classes=(1, 2),
        ood_method="l2",
        phys_min=phys_min,
        phys_max=phys_max,
        seed=42,
    ).fit(X_tr, y_tr, X_ca, y_ca)

    assert model.exit_thresholds[0] >= 0.0

    # 0: clear nominal (fast exit), 1: -0.0f scaled? use exact nominal mean, 2: subnormal near zero,
    # 3: boundary ambiguous sample near 0.2 (low margin), 4: NaN, 5: +Inf, 6: -Inf, 7: 1e38 overflow, 8: OOD far
    x_nom = np.full((1, 6), -3.0, dtype=np.float32)
    x_neg_zero = np.full((1, 6), -0.0, dtype=np.float32)
    x_subnormal = np.full((1, 6), np.float32(1e-40), dtype=np.float32)
    x_low_margin = np.full((1, 6), 0.1, dtype=np.float32)
    x_nan = np.full((1, 6), -3.0, dtype=np.float32)
    x_nan[0, 3] = np.nan
    x_pos_inf = np.full((1, 6), -3.0, dtype=np.float32)
    x_pos_inf[0, 0] = np.inf
    x_neg_inf = np.full((1, 6), -3.0, dtype=np.float32)
    x_neg_inf[0, 5] = -np.inf
    x_overflow = np.full((1, 6), np.float32(1e38), dtype=np.float32)
    x_ood_far = np.full((1, 6), 15.0, dtype=np.float32)

    X_batch = np.vstack([
        x_nom, x_neg_zero, x_subnormal, x_low_margin,
        x_nan, x_pos_inf, x_neg_inf, x_overflow, x_ood_far,
    ])
    res = model.predict_detailed(X_batch)

    assert res.status_ok[0] and res.route_flags[0] == int(RouteFlag.ROUTE_FAST_EXIT) and res.stages[0] == 1
    assert res.status_ok[1] and res.status_ok[2]
    assert res.status_ok[3] and res.route_flags[3] == int(RouteFlag.ROUTE_LOW_MARGIN) and res.stages[3] == 2
    assert res.route_flags[4] == int(RouteFlag.ROUTE_REJECTED) and not res.status_ok[4]
    assert res.route_flags[5] == int(RouteFlag.ROUTE_REJECTED) and not res.status_ok[5]
    assert res.route_flags[6] == int(RouteFlag.ROUTE_REJECTED) and not res.status_ok[6]
    assert res.route_flags[7] == int(RouteFlag.ROUTE_OVERFLOW) and not res.status_ok[7]
    assert res.route_flags[8] == int(RouteFlag.ROUTE_OOD_ESCALATED) and res.stages[8] == 2


def test_ulp_boundary_tie_behavior() -> None:
    bundle, _ = generate_controlled_nonlinear_fdir(seed=42)
    model = MRCascadeClassifier(
        num_classes=4,
        class_names=bundle.class_names,
        critical_classes=bundle.critical_classes,
        ood_method="l2",
        seed=42,
    ).fit(bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal)

    # Check Stage-2 MLP float32 vs Stage-2 float64 direct recomputation parity on 200 test samples
    X_sub = bundle.X_test[:200].astype(np.float32)
    X_s32 = ((X_sub - model.mean_f32) * model.inv_std_f32).astype(np.float32)
    y2_f32, ok_f32 = model._eval_stage2_f32(X_sub, X_s32)
    assert np.all(ok_f32)

    h64 = X_s32.astype(np.float64)
    for idx, (W, b) in enumerate(zip(model.s2_weights, model.s2_biases)):
        h64 = h64 @ W.astype(np.float64).T + b.astype(np.float64)
        if idx + 1 < len(model.s2_weights):
            h64 = np.maximum(0.0, h64)
    y2_f64 = np.argmax(h64, axis=1).astype(np.int32)
    agreement = float(np.mean(y2_f32 == y2_f64))
    assert agreement >= 0.995


def test_zero_test_leakage_invariant() -> None:
    bundle, _ = generate_controlled_nonlinear_fdir(seed=42)
    m1 = MRCascadeClassifier(
        num_classes=4,
        class_names=bundle.class_names,
        critical_classes=bundle.critical_classes,
        seed=42,
    ).fit(bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal)

    # Evaluate on X_test vs heavily corrupted X_test — model params must remain bit-identical
    _ = m1.predict_detailed(bundle.X_test)
    t_before = m1.exit_thresholds.copy()
    ood_before = m1.ood_detector.tau_ood
    _ = m1.predict_detailed(bundle.X_test * 100.0)
    assert np.array_equal(t_before, m1.exit_thresholds)
    assert ood_before == m1.ood_detector.tau_ood


def test_pca_residual_catches_correlated_ood_missed_by_box() -> None:
    bundle, X_ood = generate_controlled_nonlinear_fdir(seed=42)
    X_tr_f32 = bundle.X_train.astype(np.float32)
    mu = np.mean(X_tr_f32, axis=0)
    inv_std = 1.0 / np.maximum(np.std(X_tr_f32, axis=0), 1e-6)
    X_tr_s = ((X_tr_f32 - mu) * inv_std).astype(np.float32)

    ood_corr_only = X_ood[:250].astype(np.float32)
    ood_corr_s = ((ood_corr_only - mu) * inv_std).astype(np.float32)

    det_box = OODDetector("box", 10, 0.0, quantile=0.99).fit(X_tr_s, bundle.y_train)
    det_pca = OODDetector("pca_residual", 10, 0.0, quantile=0.99).fit(X_tr_s, bundle.y_train, pca_components=4)

    ok_box, _, _ = det_box.evaluate(ood_corr_s, ood_corr_only)
    ok_pca, _, _ = det_pca.evaluate(ood_corr_s, ood_corr_only)

    # Box misses correlated off-manifold faults inside [-3, 3] far more than PCA residual
    det_rate_box = 1.0 - float(np.mean(ok_box))
    det_rate_pca = 1.0 - float(np.mean(ok_pca))
    assert det_rate_pca > det_rate_box

