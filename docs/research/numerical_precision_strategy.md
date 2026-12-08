# Numerical Precision & Implementation Comparison Strategy

**Purpose:** Define which numerical representations and implementation variants will be evaluated for each algorithm, how numerical error is measured against a trusted `float64` Python reference, and why specific variants are selected or excluded.

---

## 1. Implementation Alternatives Evaluated

For each algorithm, we evaluate the applicable subset of these 10 implementation alternatives:

1. **Standard Portable C (`float32`):** Clean C99 freestanding implementation using `obcml_real_t` (`float`), prioritizing readability, MISRA-readiness, and zero UB.
2. **Optimized Portable C (`float32`):** Algorithmic/algebraic simplifications that preserve accuracy while reducing runtime math (e.g., offline folding of standardization $(\mathbf{x}-\boldsymbol{\mu})/\boldsymbol{\sigma}$ into linear weights; precomputed Gaussian NB constant terms; argmax-only Logistic Regression avoiding `exp()`).
3. **`float32` Arithmetic:** IEEE-754 single-precision default onboard scalar representation.
4. **`float64` Reference Calculations:** Offline Python/NumPy/Scikit-learn `float64` golden oracle (and optional C `double` diagnostic mode on host to isolate `float32` rounding vs. algorithmic bugs).
5. **Fixed-Point Arithmetic (Q15 / Q31 / Q16.16):** Integer-only deterministic arithmetic for FPU-less OBCs using `int32_t`/`int64_t` accumulators with explicit saturation.
6. **Quantized Model Parameters (`int8` / `int16` weights):** Symmetric per-tensor or per-row weight quantization with `float32` or power-of-two dequantization scales to cut PROM/SRAM footprint.
7. **Lookup-Table (LUT) Methods:** Piecewise-linear or indexed LUT approximations for transcendental activations (`exp`, `sigmoid`, `tanh`) avoiding `<math.h>` `libm` dependency.
8. **Processor-Specific Assembly:** Target-specific FPU/SIMD/MAC kernels (e.g., SPARC V8, ARM Cortex-R/M DSP, RISC-V); **excluded from host phase** until target VSSC OBC ISA is confirmed.
9. **Batched Inference:** Processing $B > 1$ feature vectors per call to amortize outer loop / model-header checks and exploit cache locality.
10. **Parallel Inference:** Multi-core / RTOS task partitioning or vector lanes; **evaluated separately for latency vs. throughput** (see `performance_optimization_strategy.md`).

---

## 2. Applicability Matrix & Selection/Exclusion Rationale

| Implementation Variant | Decision Tree (M1) | Linear Reg. (M2) | Logistic Reg. (M3) | Naive Bayes (M4) | Linear SVM (M5) | Small NN (M6) | Rationale |
|---|---|---|---|---|---|---|---|
| Standard Portable C (`float32`) | **Selected (Baseline)** | **Required** | **Required** | **Required** | **Required** | **Required** | Mandatory portable baseline across all algorithms. |
| Optimized Portable C (`float32`) | Deferred (flat table already $O(h)$) | Fold feature scaling offline | **Required** (score-only argmax avoids `exp`) | **Required** (offline log-prior & constant fold) | Fold scaling + OvR score argmax | Loop-ordered MAC + fused bias/ReLU | High accuracy preservation with large compute reduction. |
| `float64` Onboard | **Excluded** (floor-`float32` exact for DT) | Host oracle only | Host oracle only | Host oracle only | Host oracle only | Host oracle only | Doubles parameter RAM/Flash and lacks HW FPU on many OBCs; retained offline as golden oracle. |
| Fixed-Point (Q16.16 / Q15) | **Excluded** (comparisons work directly on scaled ints if needed) | Candidate (M2+) | Candidate (M3+) | High overflow risk in $\sum \Delta^2/\sigma^2$ | Candidate (M5+) | Candidate (M6+) | Crucial fallback if target OBC has no FPU; requires strict dynamic-range clipping analysis. |
| Quantized Params (`int8`/`int16`) | **Excluded** (thresholds need full dynamic range) | Low benefit (tiny $D$) | Low benefit unless $C \cdot D$ large | Risky (precision loss on small $\sigma^2$) | Low benefit | **Strong Candidate** | Multi-layer NN dense matrices dominate Flash/RAM; `int8` cuts weight storage ~4×. |
| Lookup Table (LUT) | **Excluded** (no transcendentals) | **Excluded** | Probability mode only | **Excluded** (constants precomputed) | **Excluded** | **Strong Candidate** (`tanh`/`sigmoid`) | Eliminates `<math.h>` `expf`/`tanhf` dependency while preserving bounded error. |
| Processor Assembly | Deferred | Deferred | Deferred | Deferred | Deferred | Deferred | Cannot be designed or verified without confirmed target OBC ISA. |
| Batched / Parallel | Evaluated in pipeline study | Evaluated | Evaluated | Evaluated | Evaluated | Evaluated | Separated into `performance_optimization_strategy.md`. |

---

## 3. Numerical Reliability Rules & Error Budgets

1. **Exactness & Tolerance Targets (vs. `float64` Python Reference):**
   - **Decision Tree:** `0` prediction mismatches (`100%` parity) via `float64_to_floor_float32()` (already proven and enforced in M1).
   - **Linear / Logistic / SVM / Naive Bayes (`float32` C):**
     - Continuous scores/outputs: target max absolute error $\le 10^{-5} \cdot \max(1, |\hat{y}|)$ under well-conditioned inputs; any score near a decision boundary ($\text{margin} < 10^{-5}$) is flagged in validation reports.
     - Discrete predicted class agreement: target $\ge 99.9\%$ (ideally $100\%$) on locked test set.
   - **Quantized / Fixed-Point / LUT Variants:** Never accepted if classification F1 drops below task accuracy threshold or if regression RMSE/MAE degrades beyond the project tolerance gate.
2. **Accumulation Stability:**
   - For dot products $\sum_{j=0}^{D-1} w_j x_j$ with $D > 64$ or mixed magnitudes, test `float32` accumulation vs. compensated (Kahan) or `float64` reference to detect catastrophic cancellation.
   - Fold offline standardization $\tilde{x}_j = (x_j - \mu_j)/\sigma_j$ into weights offline where numerically safe, or clamp $\sigma_j \ge \epsilon_{\text{min}}$ to prevent division by zero.
3. **Mandatory Non-Finite & Boundary Guards:**
   - Every C inference entry point must validate inputs with `obcml_validate_features()` (`NaN`, `±Inf` rejected with `OBCML_ERR_INVALID_INPUT`) before arithmetic.
   - Transpiled weights/biases/variances must be validated finite at load time; zero or negative variances in Naive Bayes must be rejected with `OBCML_ERR_INVALID_MODEL`.

