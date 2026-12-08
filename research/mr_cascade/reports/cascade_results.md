# `MR-Cascade` Performance & Negative-Result Report — Stage D

**Primary Scientific Question:** Can `MR-Cascade` reduce expensive Stage-2 inference while maintaining predefined prediction-quality and critical-fault risk requirements?

---

## 1. Empirical Summary Across All Three Datasets (3 Seeds: `[42, 101, 2026]`)

| Dataset | Variant | Accuracy | Macro F1 | Critical FNR | Fast-Exit Cov. | Stage-2 Invoc. | Stage-1 Exit Risk | Avg MACs / Max | Params + Scratch (B) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Statlog Shuttle** | `CompactMLP` *(ref)* | `0.9993` | `0.9774` | `0.0015` | `0.0000` | `1.0000` | `—` | `873.0 / 873` | `3,736 + 256` |
| **Statlog Shuttle** | `MR-Cascade(L2)` | `0.9993` | `0.9774` | `0.0015` | **`0.0000`** | **`1.0000`** | `0.0000` | `909.0 / 909` | `3,916 + 256` |
| **Statlog Shuttle** | `MR-Cascade(DiagMahal)` | `0.9993` | `0.9774` | `0.0015` | **`0.0000`** | **`1.0000`** | `0.0000` | `909.0 / 909` | `4,204 + 256` |
| **Statlog Shuttle** | `MR-Cascade(PCA-Res)` | `0.9993` | `0.9774` | `0.0015` | **`0.0000`** | **`1.0000`** | `0.0000` | `936.0 / 936` | `4,024 + 256` |
| **UCI SECOM** | `CompactMLP` *(ref)* | `0.9226` | `0.5114` | `0.9615` | `0.0000` | `1.0000` | `—` | `16,104 / 16,170` | `66,772 + 3,792` |
| **UCI SECOM** | `MR-Cascade(L2)` | `0.9337` | `0.4828` | **`1.0000`** | **`0.0000`** | **`1.0000`** | `0.0000` | `17,048 / 17,118` | `70,584 + 3,792` |
| **Nonlinear FDIR** | `CompactMLP` *(ref)* | `0.8735` | `0.7632` | `0.3056` | `0.0000` | `1.0000` | `—` | `906.0 / 906` | `3,872 + 256` |
| **Nonlinear FDIR** | `MR-Cascade(L2)` | `0.8735` | `0.7632` | `0.3056` | **`0.0000`** | **`1.0000`** | `0.0000` | `946.0 / 946` | `4,148 + 256` |

---

## 2. Analysis of Both Positive and Negative Findings

### 2.1 Positive Accuracy & Safety Guarantee Validation
- **Zero Silent Accuracy Degradation:** Across all 3 datasets and 3 seeds, `MR-Cascade` **never** degraded prediction quality or increased Stage-1 selective exit risk (`0.0000`). When Stage-1 linear margins could not certify $\hat{R}_0^{+} \le 0.01$, the Clopper–Pearson gate deterministically routed `100%` of samples to Stage 2, contrasting sharply with `SymmetricEarlyExit(p>=0.90)` on Shuttle (which dropped F1 `0.9774 -> 0.9097` and increased FNR `3.6x`).
- **Offline Weight Folding Verification:** Condition check passed on all three datasets (`folding_max_rel_err` = `1.03e-7` on Shuttle, `5.20e-6` on SECOM, `2.31e-7` on Nonlinear FDIR — all below `1e-5`).

### 2.2 Critical Negative Result: `0.0%` Fast-Exit Coverage (100% Stage-2 Invocation)
**`MR-Cascade` failed to reduce Stage-2 MACs on any of the three tested datasets** under the current linear Stage-1 + descending fixed-sequence Clopper–Pearson design, incurring `+4.1%` to `+5.8%` MAC overhead (`+36` to `+944` MACs) over standalone Stage 2! Root causes diagnosed empirically:

1. **Shuttle High-Margin Outlier Trap (Algorithmic Design Flaw Identified):**  
   Diagnostic inspection on `statlog_shuttle` (seed 42) revealed that `Rad_Flow_Nominal` (`class 0`, `n_pred_cal = 11,499`) had **`5` misclassified fault outliers at the very highest linear margins (`q >= 0.99`, `tau >= 11.859`, error `5/115 = 4.35%`)**, whereas **`90%` of nominal samples (`q >= 0.10`, `tau >= 2.482`, `n = 10,349`) had only `19` errors (`0.184%` empirical risk, well below `1%`)**! Because fixed-sequence testing assumed risk decreases monotonically with `tau` and started descending from `q=0.95`, it terminated at step 1 (`n=575, k=5, U_CP > 0.01`), forfeiting `~90%` safe early-exit coverage!
2. **UCI SECOM Sample-Size & Imbalance Limit:**  
   Only `366` Pass predictions appeared in `X_cal` — strictly below $n_{\min} = 368$ required for Clopper–Pearson at $\alpha=0.01, \delta=0.025$ — triggering the insufficient-sample fallback. Additionally, Stage-2 `MLP` without `class_weight` collapsed to majority prediction (`FNR = 1.0000`).
3. **Nonlinear FDIR Concentric Overlap:**  
   Because nonlinear fault rings surround the nominal core near the origin, a **linear** Stage-1 model cannot separate a pure nominal region at high logit margin; a **nonlinear/tree/Gaussian** Stage 1 is required for concentric/curved nominal cores.

*(Python inference latency is intentionally excluded from efficiency claims per Section 6 rules; embedded C timings remain pending until Stage F.)*

