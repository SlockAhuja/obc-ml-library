# `MR-Cascade` — Stage D Python Reference Prototype

**Project:** ISRO RESPOND 2026 (`RES-VSSC-2026-019`) — OBC-ML Library  
**Stage:** Stage D (Offline Python Reference Implementation & Controlled Baseline Comparison)  
**Isolation Notice:** Completely isolated inside `research/mr_cascade/`. Zero Milestone 1 (`src/`, `include/`, `transpiler/`, `tests/`) files were modified, and no portable C implementation has been written yet.

---

## Structure

- `configs/experiment_config.json`: Fixed hyperparameters, seeds (`[42, 101, 2026]`), 50/25/25 splits, Clopper–Pearson `fwer_delta=0.05`, `alpha_nominal=0.01`, `alpha_fault=0.02`.
- `datasets/loaders.py`: Reproducible cached loaders for **Statlog Shuttle** (NASA Space Shuttle telemetry), **UCI SECOM**, and **Controlled Nonlinear FDIR** with strict Train-only preprocessing.
- `src/calibration.py`: Exact Clopper–Pearson Binomial upper bounds, `n_min` calculation, and fixed-sequence FWER threshold selection with insufficient-sample & critical-fault fallbacks.
- `src/ood.py`: `box`, `l2`, `diag_mahalanobis`, `pca_residual`, and `none` OOD detectors (plus optional physical range guard when dataset metadata justifies it).
- `src/cascade.py`: Modified `MR-Cascade` reference implementation (`float32` runtime emulation, conditioning check on weight folding, 5 explicit routing flags, overflow/`NaN` guards).
- `src/baselines.py`: `DecisionTree`, `LogisticRegression`, `GaussianNB`, `LinearSVC`, `CompactMLP(32,16)`, and `SymmetricEarlyExit(p>=0.90)`.
- `experiments/run_stage_d.py`: Multi-seed experiment & ablation runner writing audit `.npz` files and `results/stage_d_summary.json`.
- `tests/test_mr_cascade.py`: Unit tests for Clopper–Pearson bounds, calibration fallbacks, routing flags, `NaN`/`±Inf`/overflow, ULP parity, zero test leakage, and OOD checks.
- `reports/`: All Stage D experimental and assessment reports.

---

## Reproducible Execution Commands

```powershell
# Run Stage D unit, calibration, and routing tests
pytest -v research/mr_cascade/tests

# Run full multi-seed Stage D experiments (3 datasets x 3 seeds + ablations + drift)
python research/mr_cascade/experiments/run_stage_d.py
```

---

## Stage D Key Findings & Decision

- **Test Suite:** `7/7` unit/numerical/routing tests passed.
- **Safety vs. Symmetric Early Exit:** `MR-Cascade` strictly enforced `0.0000` selective exit risk and preserved Stage-2 critical-fault FNR (`0.0015` on Statlog Shuttle vs. `0.0054` for `SymmetricEarlyExit(p>=0.90)`).
- **Critical Negative Finding:** Because of high-margin linear extrapolation outliers (`statlog_shuttle` top 1% had `4.35%` error while `q=0.10` had `0.184%` error!), small calibration counts (`uci_secom`, `n_pred=366 < n_min=368`), and non-linear nominal overlap (`synthetic_nonlinear_fdir`), linear Stage-1 `MR-Cascade` fell back to **`0.0%` fast-exit coverage** (`100%` Stage-2 escalation) across all 3 datasets!
- **Recommendation:** **B — Revise the algorithm** (address Stage-1 nonlinear/tree capability, outlier-aware calibration/Bonferroni grid vs. fixed-sequence trapping, and class-weighted Stage-2 training for high-dimensional imbalanced data) before advancing to Stage E or C implementation.

