# Model & Implementation Selection Policy

**Core Rule:** Never automatically select the fastest algorithm or implementation variant. Every candidate must pass strict prediction-quality and numerical-reliability gates before memory, latency, or power optimizations are compared.

---

## 1. Mandatory Six-Stage Selection Hierarchy

Candidates for any onboard ML task are filtered strictly in this order:

1. **Stage 1 — Prediction-Quality Gate (Primary):**
   - Must meet task accuracy / F1 / ROC-AUC / PR-AUC and maximum allowable **False-Negative Rate** (classification) or MAE / RMSE / $R^2$ / Max Absolute Error (regression) on the **Validation Set** and be verified once on the **Locked Holdout Test Set**.
   - Any candidate violating accuracy or critical FN limits is **disqualified**, regardless of speed or memory footprint.
2. **Stage 2 — Numerical Reliability & Safety Gate:**
   - Must match the Python `float64` reference within approved error bounds on the locked test set, boundary probes, and extreme-value tests.
   - Must pass 100% of `NaN`/`±Inf`, invalid-dimension, null-pointer, and corrupt-model CRC/bounds rejection tests.
3. **Stage 3 — Memory & Storage Constraint Gate:**
   - Must fit within the allocated OBC static SRAM (model handle + scratch buffers + stack frame) and PROM/Flash budget (`.obcml` or `*_model.h` + `.text`) with **zero dynamic heap allocation**.
4. **Stage 4 — Execution Latency & Throughput Optimization:**
   - Among candidates passing Stages 1–3, optimize WCET latency (sequential mode) and/or throughput (batched/pipelined mode) to fit comfortably within the OBC minor-frame execution budget with deterministic margin.
5. **Stage 5 — Power & Energy Evaluation:**
   - Evaluate energy per inference and peak power/current draw when target hardware instrumentation is available (avoiding multi-core/high-power paths unless required by Stage 4).
6. **Stage 6 — Target Hardware Validation:**
   - Re-verify Stages 1–5 on the actual VSSC target processor/compiler (and formal MISRA C / Ada83 toolchains) prior to any flight integration claim.

---

## 2. Pareto Frontier Analysis & Reference Retention

### 2.1 Multi-Objective Pareto Selection
Among implementations that pass **Stages 1, 2, and 3**, construct Pareto comparisons across:
- **Axis 1 (Quality):** Locked-test F1 / FN-rate (classification) or RMSE / MaxAbsErr (regression).
- **Axis 2 (Footprint):** Total RAM + ROM bytes.
- **Axis 3 (Compute Cost):** Median & worst-case latency (or cycle/MAC count).

An implementation $A$ **dominates** $B$ only if $A$ is at least as good as $B$ on all objectives and strictly better on at least one. Only **non-dominated (Pareto-optimal)** variants are recommended for deployment options (e.g., *High-Accuracy Float32* vs. *Compact Quantized/Fixed-Point* when memory-bound).

### 2.2 Mandatory Reference Retention
For every algorithm implemented in `obc-ml-library`:
1. The **Python `float64` Scikit-learn/NumPy model** is retained as the offline golden oracle.
2. The **Standard Portable C99 `float32` implementation** is retained as the runtime correctness baseline.
3. Any optimized, quantized, fixed-point, LUT, or assembly variant must continuously run regression parity checks against both baselines before merging.

