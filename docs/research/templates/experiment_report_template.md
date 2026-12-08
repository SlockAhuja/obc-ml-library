# Experiment Report Template — OBC-ML Library (RES-VSSC-2026-019)

**Experiment ID:** `EXP-<ALGO>-<TASK>-<NNN>`  
**Date:** `YYYY-MM-DD`  
**Task Family:** `Classification` | `Regression` *(never mix metrics across families)*  
**Algorithm:** `<e.g., Linear Regression | Logistic Regression | Gaussian Naive Bayes | Linear SVM | Small NN>`

---

## 1. Provenance & Reproducibility

- **Random Seed(s):** `<seed>`
- **Dataset Source / Generator:** `<path or generator script + SHA-256>`
- **Split Sizes (Zero Leakage Enforced):**
  - Training: `<N_train>`
  - Validation: `<N_val>`
  - Locked Holdout Test: `<N_test>` *(evaluated once for final sign-off)*
- **Preprocessing Fit Scope:** `<e.g., StandardScaler fit on Training split only>`
- **Software Versions:** Python `<ver>`, NumPy `<ver>`, Scikit-learn `<ver>`, CMake `<ver>`, Compiler(s) `<MSVC/GCC ver>`

---

## 2. Implementation Variants Evaluated

| Variant ID | Precision / Method | Status | Rationale (Selected / Excluded) |
|---|---|---|---|
| `V1_PY_REF` | Python `float64` Reference | Golden Oracle | Offline ground-truth baseline |
| `V2_C_STD_F32` | Portable C99 `float32` | Candidate | Required onboard baseline |
| `V3_C_OPT_F32` | Optimized Portable C `float32` | Candidate / Excluded | `<e.g., offline scaling fold / argmax-only>` |
| `V4_C_FIXED` | Fixed-Point (`Q16.16` / `Q15`) | Candidate / Excluded | `<rationale>` |
| `V5_C_QUANT` | Quantized Params (`int8` / `int16`) | Candidate / Excluded | `<rationale>` |
| `V6_C_LUT` | LUT Activation / Transcendental | Candidate / Excluded | `<rationale>` |

---

## 3. Prediction Quality Results (Stage 1 Gate)

### 3A. Classification Metrics *(use for Classification tasks only; delete 3B)*
| Variant | Split | Accuracy | Macro Prec | Macro Rec | Macro F1 | ROC-AUC | PR-AUC | Critical Fault FNR | False-Alarm FPR | Gate Pass? |
|---|---|---|---|---|---|---|---|---|---|---|
| `V1_PY_REF` | Locked Test | | | | | | | | | |
| `V2_C_STD_F32` | Locked Test | | | | | | | | | |

**Confusion Matrix (`V2_C_STD_F32`, Locked Test):**
```
<Insert C x C confusion matrix>
```
**Critical FN / FP Analysis:** `<Explicit analysis of missed faults vs. false alarms>`

### 3B. Regression Metrics *(use for Regression tasks only; delete 3A)*
| Variant | Split | MAE | RMSE | $R^2$ | Max Absolute Error | Gate Pass? |
|---|---|---|---|---|---|---|
| `V1_PY_REF` | Locked Test | | | | | |
| `V2_C_STD_F32` | Locked Test | | | | | |

---

## 4. Numerical Reliability & Edge-Case Validation (Stage 2 Gate)

| Check | Result | Measured Value / Notes |
|---|---|---|
| Python-vs-C Class / Output Parity | | `<e.g., 100% or max_abs_err=...>` |
| `NaN` / `+Inf` / `-Inf` Input Rejection | | `OBCML_ERR_INVALID_INPUT` |
| Extreme Finite Values (`±FLT_MAX`, `FLT_MIN`, subnormals, `±0.0f`) | | `<pass/fail + overflow check>` |
| Boundary Probes (`±1 ULP` / near margin) | | `<pass/fail>` |
| Corrupt `.obcml` / CRC-32 / Null / Mismatch Guards | | `<pass/fail>` |
| Out-of-Distribution / Noise Perturbation Check | | `<observed degradation>` |

---

## 5. Resource & Performance Pareto Summary (Stages 3–5)

| Variant | Pipeline Mode | `.obcml` (B) | ROM `*_model.h` (B) | Runtime RAM (B) | Stack Est. (B) | Code `.text` (B) | Median Latency | Min / Max Latency | Throughput (inf/s) | Pareto Optimal? |
|---|---|---|---|---|---|---|---|---|---|---|
| `V2_C_STD_F32` | Sequential (`B=1`) | | | | | | | | | |

---

## 6. Selection Decision & Qualification Boundary

- **Selected Reference Variant:** `<Variant ID>`
- **6-Stage Gate Status:** Stage 1 (`PASS/FAIL`), Stage 2 (`PASS/FAIL`), Stage 3 (`PASS/FAIL`), Stage 4 (`HOST ONLY`), Stage 5 (`N/A on Host`), Stage 6 (`PENDING TARGET OBC`).
- **Disclaimer:** `<Explicitly confirm host-only verification; no MISRA/Ada83/flight claim>`

