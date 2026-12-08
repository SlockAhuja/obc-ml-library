"""
calibration.py
Clopper-Pearson exact Binomial upper confidence bounds and fixed-sequence
FWER-controlled threshold selection for MR-Cascade.
Reference: docs/advanced_research/statistical_calibration_design.md
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class ClassCalibrationRecord:
    class_id: int
    class_name: str
    is_critical: bool
    selected_threshold: float  # -1.0 disables Stage-1 exit for this class
    exit_enabled: bool
    alpha_target: float
    delta_class: float
    n_min_required: int
    n_cal_predicted: int
    n_exit: int
    k_errors: int
    empirical_risk: float
    cp_upper_bound: float
    empirical_coverage_within_class: float
    fallback_reason: str


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """
    One-sided exact (1 - delta) Clopper-Pearson Binomial upper confidence limit.
    Returns 1.0 when n == 0 or k == n.
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if n <= 0 or k >= n:
        return 1.0
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if k == 0:
        return float(1.0 - (delta ** (1.0 / float(n))))
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def minimum_calibration_samples(alpha: float, delta_class: float) -> int:
    """
    Minimum sample count n_min needed so that even 0 errors (k=0) achieves
    Clopper-Pearson upper bound <= alpha at confidence (1 - delta_class).
    """
    if not (0.0 < alpha < 1.0) or not (0.0 < delta_class < 1.0):
        raise ValueError("alpha and delta_class must lie in (0, 1).")
    return int(math.ceil(math.log(delta_class) / math.log(1.0 - alpha)))


def calibrate_per_class_thresholds(
    y_cal_true: np.ndarray,
    y_cal_pred1: np.ndarray,
    margins_f32: np.ndarray,
    ood_ok_cal: np.ndarray,
    num_classes: int,
    class_names: Sequence[str],
    critical_classes: Sequence[int],
    fwer_delta: float = 0.05,
    alpha_nominal: float = 0.01,
    alpha_fault: float = 0.02,
    disable_critical_fault_exit: bool = True,
    grid_size: int = 20,
    float32_margin_eps: float = 1e-5,
) -> Tuple[np.ndarray, List[ClassCalibrationRecord]]:
    """
    Fixed-sequence descending threshold selection with per-class level delta / C.
    Walks from highest candidate margin downward; stops at first threshold that
    violates n_exit >= n_min or U_CP <= alpha_c, selecting the last passing threshold.
    """
    if len(y_cal_true) == 0:
        raise ValueError("Calibration set cannot be empty.")
    if not (len(y_cal_true) == len(y_cal_pred1) == len(margins_f32) == len(ood_ok_cal)):
        raise ValueError("Calibration arrays must have identical length.")

    delta_class = fwer_delta / float(num_classes)
    crit_set = set(int(c) for c in critical_classes)

    thresholds = np.full(num_classes, -1.0, dtype=np.float32)
    records: List[ClassCalibrationRecord] = []

    for c in range(num_classes):
        is_crit = c in crit_set
        alpha_c = alpha_fault if is_crit else alpha_nominal
        n_min = minimum_calibration_samples(alpha_c, delta_class)

        mask_c = (y_cal_pred1 == c) & (ood_ok_cal.astype(bool))
        n_pred_c = int(np.sum(mask_c))

        if is_crit and disable_critical_fault_exit:
            records.append(
                ClassCalibrationRecord(
                    class_id=c,
                    class_name=class_names[c],
                    is_critical=True,
                    selected_threshold=-1.0,
                    exit_enabled=False,
                    alpha_target=alpha_c,
                    delta_class=delta_class,
                    n_min_required=n_min,
                    n_cal_predicted=n_pred_c,
                    n_exit=0,
                    k_errors=0,
                    empirical_risk=0.0,
                    cp_upper_bound=1.0,
                    empirical_coverage_within_class=0.0,
                    fallback_reason="Critical fault exit disabled by safety policy (always escalate to Stage 2).",
                )
            )
            continue

        if n_pred_c < n_min:
            records.append(
                ClassCalibrationRecord(
                    class_id=c,
                    class_name=class_names[c],
                    is_critical=is_crit,
                    selected_threshold=-1.0,
                    exit_enabled=False,
                    alpha_target=alpha_c,
                    delta_class=delta_class,
                    n_min_required=n_min,
                    n_cal_predicted=n_pred_c,
                    n_exit=0,
                    k_errors=0,
                    empirical_risk=0.0,
                    cp_upper_bound=1.0,
                    empirical_coverage_within_class=0.0,
                    fallback_reason=f"Insufficient calibration samples (n_pred={n_pred_c} < n_min={n_min}).",
                )
            )
            continue

        m_c = margins_f32[mask_c]
        y_c = y_cal_true[mask_c]

        # Pre-specified descending quantile grid (excluding trivial empty tail)
        qs = np.linspace(0.95, 0.0, grid_size)
        cand_taus = np.unique(np.quantile(m_c, qs))[::-1]

        last_valid_tau: float | None = None
        last_stats = (0, 0, 1.0)

        for tau in cand_taus:
            exit_sub = m_c >= np.float32(tau)
            n_exit = int(np.sum(exit_sub))
            if n_exit < n_min:
                # Continue downward from strictest quantile until n_exit reaches n_min,
                # OR if we already passed a valid threshold, stop fixed sequence.
                if last_valid_tau is not None:
                    break
                continue

            k_err = int(np.sum(y_c[exit_sub] != c))
            u_cp = clopper_pearson_upper(k_err, n_exit, delta_class)
            if u_cp <= alpha_c:
                last_valid_tau = float(tau)
                last_stats = (n_exit, k_err, u_cp)
            else:
                # Fixed-sequence FWER rule: stop at first failing hypothesis once n_min is met
                break

        if last_valid_tau is None:
            records.append(
                ClassCalibrationRecord(
                    class_id=c,
                    class_name=class_names[c],
                    is_critical=is_crit,
                    selected_threshold=-1.0,
                    exit_enabled=False,
                    alpha_target=alpha_c,
                    delta_class=delta_class,
                    n_min_required=n_min,
                    n_cal_predicted=n_pred_c,
                    n_exit=0,
                    k_errors=0,
                    empirical_risk=0.0,
                    cp_upper_bound=1.0,
                    empirical_coverage_within_class=0.0,
                    fallback_reason=f"No threshold achieved U_CP <= {alpha_c:.4f} at delta/C={delta_class:.4f}.",
                )
            )
        else:
            tau_safe = float(np.float32(last_valid_tau + float32_margin_eps))
            thresholds[c] = np.float32(tau_safe)
            n_exit, k_err, u_cp = last_stats
            records.append(
                ClassCalibrationRecord(
                    class_id=c,
                    class_name=class_names[c],
                    is_critical=is_crit,
                    selected_threshold=tau_safe,
                    exit_enabled=True,
                    alpha_target=alpha_c,
                    delta_class=delta_class,
                    n_min_required=n_min,
                    n_cal_predicted=n_pred_c,
                    n_exit=n_exit,
                    k_errors=k_err,
                    empirical_risk=float(k_err) / float(n_exit),
                    cp_upper_bound=u_cp,
                    empirical_coverage_within_class=float(n_exit) / float(n_pred_c),
                    fallback_reason="Passed fixed-sequence Clopper-Pearson risk bound.",
                )
            )

    return thresholds, records

