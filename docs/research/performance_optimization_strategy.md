# Performance Optimization & Multi-Pipeline Strategy

**Guiding Rule:** Performance optimization is strictly subordinate to accuracy and numerical reliability. No optimization may alter predictions beyond the approved numerical error budget or compromise determinism, bounded memory, or MISRA/Ada83 portability.

---

## 1. Compiler-Safe Portable C Optimizations

Prior to any processor-specific assembly, investigate portable C99 optimizations:

1. **Offline Algebraic Folding:**
   - Fold feature standardization $(\mathbf{x} - \boldsymbol{\mu}) / \boldsymbol{\sigma}$ into linear weights/biases offline: $\tilde{w}_j = w_j / \sigma_j$, $\tilde{b} = b - \sum_j w_j \mu_j / \sigma_j$ (subject to conditioning validation!).
   - Precompute Gaussian Naive Bayes log-prior and $\sum \log(2\pi\sigma_{c,j}^2)$ constants offline so runtime evaluates only $-\frac{1}{2}\sum (x_j - \mu_{c,j})^2 \cdot \text{inv\_var}_{c,j}$.
   - Use argmax over linear scores in Logistic Regression / MLP classification when calibrated probabilities are not requested, eliminating `exp()`.
2. **Memory Layout & Cache Locality:**
   - Contiguous row-major weight matrices matching sequential inner loops (`w[c * D + j]`) to maximize sequential burst access and minimize pointer indirection.
   - `const` / `.rodata` placement (`*_model.h`) to keep weights in Flash/PROM rather than precious OBC SRAM.
3. **Zero-Branch / Bounded-Loop Kernels:**
   - Fixed upper bounds on every loop (`num_features`, `num_classes`, `num_nodes`) enabling static WCET analysis and compiler unrolling when beneficial.

---

## 2. Multi-Pipeline Execution Investigation

Every algorithm family will be analyzed across five execution pipelines, explicitly separating **single-sample latency** from **aggregate throughput**:

| Pipeline Mode | Description | Single-Sample Latency Impact | Throughput Impact | Memory, Scheduling, Power & Reliability Trade-offs |
|---|---|---|---|---|
| **1. Sequential Single-Sample** *(Default OBC Mode)* | Run one inference immediately upon telemetry frame arrival (`N=1`). | **Lowest / Minimal Jitter** (zero queueing wait). | Baseline ($1 / T_{\text{sample}}$). | Minimal RAM (1 feature vector); deterministic RTOS minor-frame execution; simplest WCET proof. |
| **2. Batched Inference** ($B > 1$) | Buffer $B$ telemetry frames and execute `predict_batch(X[B, D])`. | **Worse** for early samples (must wait $B \cdot \Delta t_{\text{sample}}$ for batch fill). | **Higher** (amortizes model load/validation & improves weight reuse in cache/registers). | Requires $B \cdot D \cdot 4$ B input buffer + $B \cdot 4$ B output buffer; introduces frame buffering delay unacceptable for fast closed-loop control. |
| **3. Parallel Inference** (SMP / Vector / Multi-Task) | Split features, classes, or batch rows across cores or SIMD lanes. | **Does NOT automatically improve** single-sample latency (thread wakeup/barrier overhead often exceeds a $50\text{ ns}$–$10\,\mu\text{s}$ inference!). | Higher only for large models (e.g. multi-layer NN) or large batches ($B \gg 1$). | Adds synchronization primitives, cache coherency/bus contention, extra stack per thread, higher peak power draw, and harder DO-178C/MISRA/RTOS WCET certification. Most rad-hard OBCs are single-core or asymmetric lockstep. |
| **4. Pipelined Input Processing** | Overlap sensor acquisition / CRC check / feature scaling of frame $k+1$ with inference of frame $k$. | Latency per frame unchanged, **pipeline fill = 1 cycle**. | Up to ~2× frame rate if I/O & compute balance. | Requires double-buffered feature arrays ($2 \cdot D \cdot 4$ B) and strict producer-consumer synchronization (ISR/DMA -> task). |
| **5. Multi-Model Inference** | Execute multiple onboard models sequentially or round-robin (e.g., Anomaly DT + Thermal LinReg + Attitude NN). | Total cycle latency = $\sum_m T_m$ (sequential) or staggered across minor frames. | Determined by minor-frame budget. | Requires total static RAM = $\sum_m \text{Model}_m$ (if simultaneous) or shared scratch ping-pong buffer reused sequentially across models! |

---

## 3. Target-Specific Optimization Policy

- **Host Phase:** Evaluate portable C optimizations, algebraic folding, LUTs, and batching vs. sequential pipelines without adding non-portable intrinsics.
- **Target Phase (Deferred until VSSC OBC Confirmation):** Introduce processor-specific assembly (e.g., SPARC V8/LEON3 or ARM Cortex-R FPU/DSP MACs) behind clean `src/platform/<obc>/` abstractions **only** after portable C baseline passes accuracy and memory gates and target profiling proves a genuine WCET bottleneck.

