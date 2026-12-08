"""
run_stage_d.py
Reproducible multi-seed Stage D experiment runner for:
  1. Statlog Shuttle (Real NASA spacecraft telemetry + real unseen OOD classes 2, 6, 7)
  2. UCI SECOM (Real imbalanced high-dimensional sensor fault benchmark)
  3. Controlled Nonlinear & Correlated FDIR (OOD + Gradual Drift Stress Benchmark)

Outputs raw audit arrays (*.npz) and full aggregated metrics (stage_d_summary.json)
into research/mr_cascade/results/ without touching Milestone 1.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

MR_ROOT = Path(__file__).resolve().parents[1]
if str(MR_ROOT) not in sys.path:
    sys.path.insert(0, str(MR_ROOT))

from datasets.loaders import (
    DatasetBundle,
    generate_controlled_nonlinear_fdir,
    load_statlog_shuttle,
    load_uci_secom,
)
from src.baselines import run_all_baselines
from src.cascade import MRCascadeClassifier, RouteFlag


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray],
    num_classes: int,
    nominal_classes: Sequence[int],
    critical_classes: Sequence[int],
) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).tolist()

    # Critical-fault False-Negative Rate: fraction of true critical faults predicted as nominal
    crit_mask = np.isin(y_true, critical_classes)
    nom_pred_mask = np.isin(y_pred, nominal_classes)
    if np.any(crit_mask):
        crit_fnr = float(np.sum(crit_mask & nom_pred_mask)) / float(np.sum(crit_mask))
        crit_recall_any_fault = 1.0 - crit_fnr
    else:
        crit_fnr = 0.0
        crit_recall_any_fault = 1.0

    # Per-class recall & FNR
    per_class_fnr: Dict[str, float] = {}
    for c in range(num_classes):
        cmask = y_true == c
        if np.any(cmask):
            per_class_fnr[str(c)] = float(np.sum(cmask & (y_pred != c))) / float(np.sum(cmask))
        else:
            per_class_fnr[str(c)] = 0.0

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if probs is not None and len(np.unique(y_true)) >= 2:
        try:
            if num_classes == 2:
                roc_auc = float(roc_auc_score(y_true, probs[:, 1]))
                pr_auc = float(average_precision_score(y_true, probs[:, 1]))
            else:
                y_bin = label_binarize(y_true, classes=list(range(num_classes)))
                roc_auc = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
                pr_auc = float(average_precision_score(y_bin, probs, average="macro"))
        except Exception:
            roc_auc = None
            pr_auc = None

    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "critical_fault_fnr": crit_fnr,
        "critical_fault_detection_rate": crit_recall_any_fault,
        "per_class_fnr": per_class_fnr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
    }


def evaluate_cascade_variant(
    name: str,
    model: MRCascadeClassifier,
    bundle: DatasetBundle,
    X_ood: Optional[np.ndarray],
    save_audit_path: Optional[Path] = None,
) -> Dict[str, Any]:
    res = model.predict_detailed(bundle.X_test)
    metrics = compute_classification_metrics(
        y_true=bundle.y_test,
        y_pred=res.predictions,
        probs=None,
        num_classes=len(bundle.class_names),
        nominal_classes=bundle.nominal_classes,
        critical_classes=bundle.critical_classes,
    )

    # Selective Stage-1 exit risk on locked test set
    fast_mask = res.route_flags == int(RouteFlag.ROUTE_FAST_EXIT)
    n_fast = int(np.sum(fast_mask))
    if n_fast > 0:
        fast_err = int(np.sum(res.predictions[fast_mask] != bundle.y_test[fast_mask]))
        fast_risk = float(fast_err) / float(n_fast)
        crit_mask = np.isin(bundle.y_test, bundle.critical_classes)
        nom_pred = np.isin(res.predictions, bundle.nominal_classes)
        fast_crit_fn = int(np.sum(fast_mask & crit_mask & nom_pred))
    else:
        fast_err = 0
        fast_risk = 0.0
        fast_crit_fn = 0

    ood_eval: Dict[str, Any] = {}
    if X_ood is not None and len(X_ood) > 0:
        ood_res = model.predict_detailed(X_ood)
        ood_esc = float(np.mean(ood_res.route_flags == int(RouteFlag.ROUTE_OOD_ESCALATED)))
        ood_fast_exit = float(np.mean(ood_res.route_flags == int(RouteFlag.ROUTE_FAST_EXIT)))
        ood_s2_total = float(np.mean(ood_res.stages == 2))
        ood_eval = {
            "n_ood": int(len(X_ood)),
            "ood_flag_rate": ood_esc,
            "ood_false_fast_exit_rate": ood_fast_exit,
            "ood_total_stage2_rate": ood_s2_total,
        }

    if save_audit_path is not None:
        save_audit_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_audit_path,
            y_test=bundle.y_test,
            predictions=res.predictions,
            stages=res.stages,
            route_flags=res.route_flags,
            margins=res.margins,
            ood_scores=res.ood_scores,
        )

    mem = model.memory_footprint_bytes()
    cal_summary = [
        {
            "class_id": r.class_id,
            "class_name": r.class_name,
            "exit_enabled": r.exit_enabled,
            "threshold": r.selected_threshold,
            "n_min": r.n_min_required,
            "n_pred_cal": r.n_cal_predicted,
            "n_exit_cal": r.n_exit,
            "k_err_cal": r.k_errors,
            "emp_risk_cal": r.empirical_risk,
            "cp_upper_cal": r.cp_upper_bound,
            "reason": r.fallback_reason,
        }
        for r in model.calibration_records
    ]

    return {
        "name": name,
        "metrics": metrics,
        "routing": {
            "fast_exit_coverage": res.fast_exit_rate,
            "stage2_invocation_rate": res.stage2_invocation_rate,
            "ood_escalation_rate": res.ood_escalation_rate,
            "n_fast_exit_test": n_fast,
            "fast_exit_errors_test": fast_err,
            "fast_exit_selective_risk_test": fast_risk,
            "fast_exit_critical_fn_count_test": fast_crit_fn,
            "rejected_count": res.rejected_count,
            "overflow_count": res.overflow_count,
        },
        "efficiency": {
            "avg_macs": res.avg_macs,
            "max_macs": res.max_macs,
            "stage1_macs": model.stage1_macs(),
            "stage2_macs": model.stage2_macs(),
            "python_latency_ms": res.latency_ms_total,
            "python_us_per_sample": res.us_per_sample,
            "memory": mem,
            "folding_enabled": model.use_folded_weights,
            "folding_max_rel_err": model.folding_max_rel_err,
        },
        "calibration_records": cal_summary,
        "ood_eval": ood_eval,
    }


def run_drift_sweep(
    model: MRCascadeClassifier,
    bundle: DatasetBundle,
) -> List[Dict[str, Any]]:
    """Controlled distribution drift test on locked test set: shift features by k * std_train."""
    stds = np.maximum(np.std(bundle.X_train, axis=0), 1e-6)
    drift_rows: List[Dict[str, Any]] = []
    for k_shift in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        X_drifted = bundle.X_test + (k_shift * stds[None, :])
        res = model.predict_detailed(X_drifted)
        m = compute_classification_metrics(
            bundle.y_test,
            res.predictions,
            None,
            len(bundle.class_names),
            bundle.nominal_classes,
            bundle.critical_classes,
        )
        fast_mask = res.route_flags == int(RouteFlag.ROUTE_FAST_EXIT)
        fast_risk = (
            float(np.mean(res.predictions[fast_mask] != bundle.y_test[fast_mask]))
            if np.any(fast_mask)
            else 0.0
        )
        drift_rows.append(
            {
                "shift_sigma": k_shift,
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "critical_fault_fnr": m["critical_fault_fnr"],
                "fast_exit_coverage": res.fast_exit_rate,
                "ood_escalation_rate": res.ood_escalation_rate,
                "stage2_invocation_rate": res.stage2_invocation_rate,
                "fast_exit_selective_risk": fast_risk,
            }
        )
    return drift_rows


def aggregate_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean/min/max/std across seeds for key metrics without hiding dispersion."""
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for run in runs:
        for item in run["entries"]:
            by_name.setdefault(item["name"], []).append(item)

    agg: Dict[str, Any] = {}
    for name, items in by_name.items():
        accs = [x["metrics"]["accuracy"] for x in items]
        f1s = [x["metrics"]["macro_f1"] for x in items]
        fnrs = [x["metrics"]["critical_fault_fnr"] for x in items]
        macs = [x["efficiency"]["avg_macs"] for x in items]
        s2rs = [x["routing"]["stage2_invocation_rate"] for x in items]
        covs = [x["routing"]["fast_exit_coverage"] for x in items]
        frisks = [x["routing"]["fast_exit_selective_risk_test"] for x in items]

        def stats(arr: List[float]) -> Dict[str, float]:
            return {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }

        agg[name] = {
            "accuracy": stats(accs),
            "macro_f1": stats(f1s),
            "critical_fault_fnr": stats(fnrs),
            "avg_macs": stats(macs),
            "stage2_invocation_rate": stats(s2rs),
            "fast_exit_coverage": stats(covs),
            "fast_exit_selective_risk": stats(frisks),
            "max_macs": items[0]["efficiency"]["max_macs"],
            "total_params_bytes": items[0]["efficiency"]["memory"]["total_params_bytes"],
            "scratch_bytes": items[0]["efficiency"]["memory"]["static_scratch_ram_bytes"],
        }
    return agg


def main() -> int:
    cfg_path = MR_ROOT / "configs" / "experiment_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    results_dir = MR_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    seeds = cfg["seeds"]
    cal_cfg = cfg["calibration"]
    ood_cfg = cfg["ood"]
    mlp_hidden = tuple(cfg["stage2_mlp"]["hidden_layer_sizes"])

    all_output: Dict[str, Any] = {
        "provenance": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "sklearn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "config": cfg,
        },
        "datasets": {},
    }

    dataset_specs = [
        ("statlog_shuttle", lambda s: load_statlog_shuttle(seed=s)),
        ("uci_secom", lambda s: (load_uci_secom(seed=s), None)),
        ("synthetic_nonlinear_fdir", lambda s: generate_controlled_nonlinear_fdir(seed=s)),
    ]

    for ds_key, loader_fn in dataset_specs:
        print(f"=== Running Dataset: {ds_key} ===")
        ds_runs: List[Dict[str, Any]] = []
        ablation_runs: List[Dict[str, Any]] = []
        drift_by_seed: List[Any] = []
        ds_meta: Optional[Dict[str, Any]] = None

        for seed in seeds:
            bundle, X_ood = loader_fn(seed)
            if ds_meta is None:
                ds_meta = {
                    "name": bundle.name,
                    "source": bundle.source,
                    "license": bundle.license_info,
                    "raw_shape": list(bundle.raw_shape),
                    "raw_missing_count": bundle.raw_missing_count,
                    "processed_num_features": int(bundle.X_train.shape[1]),
                    "class_names": bundle.class_names,
                    "train_counts": np.bincount(bundle.y_train, minlength=len(bundle.class_names)).tolist(),
                    "cal_counts": np.bincount(bundle.y_cal, minlength=len(bundle.class_names)).tolist(),
                    "test_counts": np.bincount(bundle.y_test, minlength=len(bundle.class_names)).tolist(),
                    "sha256": bundle.sha256,
                    "notes": bundle.notes,
                }

            # 1. Baselines
            base_outs = run_all_baselines(
                X_train=bundle.X_train,
                y_train=bundle.y_train,
                X_cal=bundle.X_cal,
                y_cal=bundle.y_cal,
                X_test=bundle.X_test,
                num_classes=len(bundle.class_names),
                seed=seed,
                mlp_hidden=mlp_hidden,
                symmetric_prob_threshold=cfg["symmetric_early_exit"]["prob_threshold"],
            )
            seed_entries: List[Dict[str, Any]] = []
            for b in base_outs:
                m = compute_classification_metrics(
                    bundle.y_test,
                    b.predictions,
                    b.probabilities,
                    len(bundle.class_names),
                    bundle.nominal_classes,
                    bundle.critical_classes,
                )
                seed_entries.append(
                    {
                        "name": b.name,
                        "metrics": m,
                        "routing": {
                            "fast_exit_coverage": 1.0 - b.stage2_invocation_rate if "Symmetric" in b.name else (1.0 if b.stage2_invocation_rate == 0.0 else 0.0),
                            "stage2_invocation_rate": b.stage2_invocation_rate,
                            "ood_escalation_rate": 0.0,
                            "fast_exit_selective_risk_test": 0.0,
                        },
                        "efficiency": {
                            "avg_macs": b.avg_macs,
                            "max_macs": b.max_macs,
                            "python_latency_ms": b.latency_ms_total,
                            "python_us_per_sample": b.us_per_sample,
                            "memory": {
                                "total_params_bytes": b.param_bytes,
                                "static_scratch_ram_bytes": b.scratch_bytes,
                                "dynamic_heap_bytes": 0,
                            },
                        },
                    }
                )

            # 2. Primary MR-Cascade variants (L2, Diag-Mahalanobis, PCA-Residual)
            common_kw = dict(
                num_classes=len(bundle.class_names),
                class_names=bundle.class_names,
                critical_classes=bundle.critical_classes,
                ood_quantile=ood_cfg["calibration_quantile"],
                pca_components=ood_cfg["pca_components"],
                phys_min=bundle.phys_min,
                phys_max=bundle.phys_max,
                stage2_hidden=mlp_hidden,
                fwer_delta=cal_cfg["fwer_delta"],
                alpha_nominal=cal_cfg["alpha_nominal"],
                alpha_fault=cal_cfg["alpha_fault"],
                disable_critical_fault_exit=cal_cfg["disable_critical_fault_exit"],
                grid_size=cal_cfg["grid_size"],
                float32_margin_eps=cal_cfg["float32_margin_eps"],
                seed=seed,
            )

            mrc_l2 = MRCascadeClassifier(ood_method="l2", **common_kw).fit(
                bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal
            )
            seed_entries.append(
                evaluate_cascade_variant(
                    "MR-Cascade(L2)",
                    mrc_l2,
                    bundle,
                    X_ood,
                    save_audit_path=results_dir / f"{ds_key}_seed{seed}_mrc_l2_audit.npz",
                )
            )

            mrc_dm = MRCascadeClassifier(ood_method="diag_mahalanobis", **common_kw).fit(
                bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal
            )
            seed_entries.append(evaluate_cascade_variant("MR-Cascade(DiagMahal)", mrc_dm, bundle, X_ood))

            mrc_pca = MRCascadeClassifier(ood_method="pca_residual", **common_kw).fit(
                bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal
            )
            seed_entries.append(evaluate_cascade_variant("MR-Cascade(PCA-Res)", mrc_pca, bundle, X_ood))

            ds_runs.append({"seed": seed, "entries": seed_entries})

            # 3. Controlled Ablations A1-A6 (plus A0 reference)
            abl_entries: List[Dict[str, Any]] = [
                evaluate_cascade_variant("A0_MR-Cascade_L2", mrc_l2, bundle, X_ood),
                evaluate_cascade_variant(
                    "A1_NoMarginGate",
                    MRCascadeClassifier(ood_method="l2", use_margin_gate=False, **common_kw).fit(
                        bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal
                    ),
                    bundle,
                    X_ood,
                ),
                evaluate_cascade_variant(
                    "A2_NoRiskCalib_Sym90",
                    MRCascadeClassifier(
                        ood_method="l2",
                        use_risk_calibration=False,
                        naive_prob_threshold=0.90,
                        **common_kw,
                    ).fit(bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal),
                    bundle,
                    X_ood,
                ),
                evaluate_cascade_variant(
                    "A3_NoOODGate",
                    MRCascadeClassifier(ood_method="none", **common_kw).fit(
                        bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal
                    ),
                    bundle,
                    X_ood,
                ),
                evaluate_cascade_variant(
                    "A4_NoStage2",
                    MRCascadeClassifier(ood_method="l2", stage2_kind="none", **common_kw).fit(
                        bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal
                    ),
                    bundle,
                    X_ood,
                ),
                evaluate_cascade_variant(
                    "A5_Stage2_DecisionTree",
                    MRCascadeClassifier(ood_method="l2", stage2_kind="decision_tree", **common_kw).fit(
                        bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal
                    ),
                    bundle,
                    X_ood,
                ),
                evaluate_cascade_variant(
                    "A6_OOD_Box",
                    MRCascadeClassifier(ood_method="box", **common_kw).fit(
                        bundle.X_train, bundle.y_train, bundle.X_cal, bundle.y_cal
                    ),
                    bundle,
                    X_ood,
                ),
            ]
            ablation_runs.append({"seed": seed, "entries": abl_entries})

            if ds_key == "synthetic_nonlinear_fdir":
                drift_by_seed.append({"seed": seed, "sweep": run_drift_sweep(mrc_l2, bundle)})

        all_output["datasets"][ds_key] = {
            "metadata": ds_meta,
            "runs": ds_runs,
            "aggregated": aggregate_runs(ds_runs),
            "ablation_runs": ablation_runs,
            "ablation_aggregated": aggregate_runs(ablation_runs),
            "drift_sweep": drift_by_seed,
        }

    out_json = results_dir / "stage_d_summary.json"
    out_json.write_text(json.dumps(all_output, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full Stage D experiment provenance to: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

