# Final Stage D Technical Report — `MR-Cascade` Python Reference Prototype

**Project:** ISRO RESPOND 2026 (`RES-VSSC-2026-019`) — OBC-ML Library  
**Date:** 2026-12-08  
**Scope:** Offline Python Reference Prototype, Baselines, Calibration, OOD, and Ablations across Real (`Statlog Shuttle`, `UCI SECOM`) and Controlled (`Nonlinear FDIR`) Datasets.

---

## 1. Acceptance Criteria Audit

| # | Criterion | Status | Evidence |
|---:|---|---|---|
| 1 | Reference implementation runs reproducibly | **PASS** | `run_stage_d.py` across 3 fixed seeds `[42, 101, 2026]` (`stage_d_summary.json` + 9 `.npz` audit logs) |
| 2 | Baseline comparisons completed | **PASS** | All 6 baselines (`DecisionTree`, `LogisticReg`, `GaussianNB`, `LinearSVM`, `CompactMLP`, `SymmetricEarlyExit`) evaluated (`baseline_results.md`) |
| 3 | Statistical calibration tests pass | **PASS** | Clopper–Pearson exact upper bound, $n_{\min}$, fixed-sequence & fallback verified (`test_mr_cascade.py`) |
| 4 | Routing logic passes unit tests | **PASS** | All 5 `RouteFlag` outcomes verified (`test_mr_cascade.py`) |
| 5 | Numerical edge cases tested | **PASS** | `NaN`, `±Inf`, `1e38` overflow, `FLT_MIN`, subnormals, `-0.0f`, `float32` vs `float64` MLP parity verified (`7/7` pytest pass) |
| 6 | Stage-2 invocation & coverage reported | **PASS** | Explicitly reported per dataset (`cascade_results.md`, `ablation_results.md`) |
| 7 | Full provenance recorded | **PASS** | Exact library versions, seeds, dataset SHA-256 hashes, config JSON recorded |
| 8 | Locked test set untouched during model/threshold tuning | **PASS** | Scaler, OOD, Stage 1/2 fit on `X_train`; $\tau_c$ tuned on `X_cal`; `test_zero_test_leakage_invariant` passes |
| 9 | Negative results documented | **PASS** | Documented `0.0%` coverage under linear Stage-1 + fixed-sequence trap, SECOM `n_pred < n_min` + MLP majority collapse, and `0.5σ` drift degradation |
| 10 | No Milestone 1 files modified | **PASS** | Zero files outside `research/mr_cascade/` and `research_roadmap.md` touched; M1 tests remain `13/13` passing |

---

## 2. Synthesis of Experimental Evidence

1. **What `MR-Cascade` Achieved (Accuracy & Safety First):**
   - Unlike `SymmetricEarlyExit(p>=0.90)` (which dropped Shuttle Macro F1 `0.9774 -> 0.9097`, increased critical FNR `3.6×`, and leaked `31.5%` of unseen Shuttle faults & `44.8%` of synthetic OOD faults), `MR-Cascade`'s Clopper–Pearson safety gate + OOD detector achieved **`0.0000` selective exit risk** and **`0.00%` OOD false fast-exit rate** on every dataset.
   - `DiagMahal` (`64.38%` on real Shuttle unseen faults) and `PCA-Residual` (`94.20%` on correlated/far FDIR OOD vs. `50.00%` for `Box`) empirically validated the `ood_detection_comparison.md` critique of hypercube envelopes.
2. **Where `MR-Cascade` Failed Its Efficiency Goal (Negative Findings):**
   - **Zero Compute Reduction (`0.0%` fast-exit coverage, `100%` Stage-2 invocation) across all 3 datasets**, adding `+4.1%` to `+5.8%` overhead MACs!
   - **Diagnosed Root Causes:**
     1. *Non-monotonic high-margin outliers (`statlog_shuttle`):* `5` outlier errors in the top `1%` (`q=0.99`) of linear logits broke downward fixed-sequence testing at `q=0.95`, even though `90%` of Shuttle nominal samples (`tau >= 2.482`) had only `0.184%` error!
     2. *Insufficient calibration counts & imbalance (`uci_secom`):* `n_pred_cal = 366 < n_min = 368` triggered fallback, and un-weighted MLP collapsed (`FNR = 1.0`).
     3. *Concentric overlap (`synthetic_nonlinear_fdir`):* Linear Stage 1 cannot isolate a pure high-margin region inside surrounding fault rings.

---

## 3. Final Stage D Recommendation

**Decision: B — Revise the algorithm before proceeding to Stage E or any C implementation.**

### Evidence-Backed Revisions Required Before Stage E
1. **Replace Top-Down Fixed-Sequence Calibration With Bonferroni-Corrected Interval / Best-Passing Grid Search (`G <= 10`) + Outlier-Tight OOD Gate:** Allow `MR-Cascade` to discover safe high-coverage bands (like `q=0.10`, `0.184%` risk on Shuttle) without being trapped by a handful of extreme-margin outliers at `q=0.99`, while strictly preserving family-wise Clopper–Pearson control at $\delta / (C \cdot G)$.
2. **Support Nonlinear / Tree / Quadratic Stage-1 Options:** Evaluate a shallow pruned **Decision Tree** (leaf-purity / sample-count calibrated) or **Gaussian NB** (quadratic margin) as Stage 1 for datasets where a linear hyperplane cannot isolate a nominal core (like `synthetic_nonlinear_fdir` and `statlog_shuttle`).
3. **Class-Weighted / Feature-Selected Stage 2 for High-Dimensional Imbalanced Data (`uci_secom`):** Add `class_weight='balanced'` (or focal/cost-sensitive loss) and Train-only variance/mutual-information screening when $D > 50$ so Stage 2 does not collapse to majority-class prediction (`FNR = 1.0`).

*(No portable C implementation has been written; Milestone 1 remains frozen and verified.)*

