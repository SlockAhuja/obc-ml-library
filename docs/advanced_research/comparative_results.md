# Comparative Results Ledger — Phase 7

> **Strict Integrity Notice:** All original-algorithm and M2–M6 comparative experiments are **`PENDING`**. No numbers are fabricated or extrapolated. Only previously verified Milestone 1 host measurements are recorded below as the baseline reference.

---

## 1. Verified Baseline Reference (Milestone 1 — Locked)

| Model | Dataset | Accuracy (Test) | C-vs-Python Parity | `.obcml` Size | Host Runtime RAM | Host Median Latency (5-Trial Warm Cache) | Target OBC Status |
|---|---|---:|---:|---:|---:|---:|---|
| **M1 Decision Tree** (`max_depth=3, 7 nodes`) | `telemetry_test` (`N=400`, trivial 2-way split) | `100.0%` | `400/400` (`100%`, `memcmp == 0`) | `160 B` | `144 B` (`0 B` heap) | `45.73 ns` (`min=43.93`, `mean=47.27`, `max=52.17 ns`) | `PENDING` |

*(Host Provenance: Windows, Python `3.12.10`, `pytest 9.1.1`, `MSBuild 18.8.2`, CMake `Release`, Windows SDK `10.0.28000.0`, `94/94` C assertions, `2/2` CTest, `11/11` pytest = `13` passed; GCC `16.1.0` freestanding verified. See `prior_art_overlap_matrix.md` Part B for reconciliation with pre-audit docs.)*

---

## 2. Classification Comparison Ledger — Tasks T2 & T3 (`PENDING`)

| Model / Variant | Task | Macro F1 | Critical Fault FNR | Nominal FPR | ROC-AUC | PR-AUC | Stage-1 Exit Rate | Median Host Latency | Avg MACs | RAM + ROM (B) | Parity vs Py |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree (M1) | T2 / T3 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `N/A` | `PENDING` | `0` | `PENDING` | `PENDING` |
| Logistic Regression (M3) | T2 / T3 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `N/A` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Gaussian Naive Bayes (M4) | T2 / T3 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `N/A` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Linear SVM (M5) | T2 / T3 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `N/A` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Small MLP (2–3 Layers, M6) | T2 / T3 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `0%` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Symmetric Early-Exit MLP | T2 / T3 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| **`MR-Cascade` (H1 Refined)** | T2 / T3 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

---

## 2B. Controlled Ablation & Stress-Regime Ledger (`PENDING`)

| Ablation / Stress Regime | Target Comparison | F1 / Accuracy | Critical Fault FNR | OOD False-Exit Rate | Exit Rate ($p_{\text{exit}}$) | Avg MACs | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **A0** `MR-Cascade (Full)` | Reference candidate | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| **A1** Without Margin Gate | Compute vs. risk isolation | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| **A2** Without Risk Calibration | Clopper–Pearson vs. naive global $\tau$ | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| **A3** Without OOD Detection | Impact on R3 OOD samples | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| **A4** Without Stage 2 | Value of Stage-2 escalation on R2 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| **A5** Alt Stage 2 (Deep DT / RBF) | FPU-less vs. MLP Stage 2 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| **A6** Alt OOD (`E_box` / $L_2^2$ / Diag-Mahal / PCA) | Correlated off-manifold sensitivity | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| **R6** Gradual Drift Sweep | Calibration decay under $\Delta\mu, \sigma$ shift | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

---

## 3. Regression Comparison Ledger — Task T4 (`PENDING`)

| Model / Variant | Task | MAE | RMSE | $R^2$ | Max Abs Error | C-vs-Python Max Error | Median Host Latency | RAM + ROM (B) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression (M2) | T4 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Small MLP Regressor (M6) | T4 | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

