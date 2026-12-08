# Research Decision Record — Phases 1 & 2

**Project:** ISRO RESPOND 2026 (`RES-VSSC-2026-019`)  
**Date:** 2026-12-08  
**Author Role:** Lead Research Architect & Verification Engineer  

---

## Part A: Phase 1 — Independent Inspection of Existing Project

### 1. What Is Already Implemented
- Freestanding-friendly C99 core ([memory_utils.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/core/memory_utils.c), [numeric_utils.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/core/numeric_utils.c), [model_loader.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/core/model_loader.c)) with IEEE 802.3 CRC-32, byte-level little-endian readers, and IEEE-754 finiteness validation.
- Iterative zero-allocation Decision Tree classifier ([decision_tree.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/decision_tree.c)) supporting `.obcml` buffer loading and `*_model.h` static ROM binding.
- Python transpiler (`transpiler/model_converter.py`, `decision_tree_converter.py`, `model_validator.py`) with exact `float64 -> floor(float32)` threshold conversion.
- Host I/O and high-resolution timer (`src/platform/host/`), CMake/CTest build, C unit tests, Python parity tests, and benchmark harness.
- Planned C header stubs for M2–M6 (`linear_regression.h`, `logistic_regression.h`, `naive_bayes.h`, `linear_svm.h`, `neural_network.h`), audit suite (`docs/audit/`), and research strategy suite (`docs/research/`).

### 2. What Has Been Independently Verified (Actual Test Results) vs. Documentation Claims

| Item | Claim / Source | Independent Verification Status |
|---|---|---|
| CMake + MSVC `19.51` (`Release`, `/W4 /WX`) & GCC `16.1.0` (`-ffreestanding -std=c99`) | `README.md`, `final_audit_report.md` | **VERIFIED** (0 warnings, both builds pass) |
| CTest (`2/2`), C unit assertions (`94/94`), Pytest (`11/11`) | `final_audit_report.md`, `development_log.md` | **VERIFIED** (`13` test cases + `94` C assertions passed) |
| Python-vs-C & Binary-vs-ROM parity (`400/400`, `memcmp == 0`) | `obcml_dt_demo.exe` | **VERIFIED** |
| Model storage (`160 B` `.obcml`) & host footprint (`144 B` struct + nodes, `0 B` heap) | `measure_memory.py`, `bench_decision_tree.c` | **VERIFIED on 64-bit Windows host** (`24 B` 32-bit handle is an estimate) |
| Host latency (`45.73 ns` 5-trial median, `43.93–52.17 ns`) | `bench_decision_tree.c` | **VERIFIED as host warm L1-cache timing only** (NOT OBC WCET) |
| Big-endian (SPARC V8/LEON3), Ada83 compilation, MISRA C static analysis, M2–M6 runtime, target OBC power/WCET | `architecture.md`, `requirements.md` | **UNVERIFIED / PENDING** |

### 3. Conflicts & Documentation Gaps Found During Inspection
1. **Stale Metric Drift in `README.md` & `docs/algorithms/decision_tree.md`:** Both still list pre-audit test counts (`50` C assertions, `8` pytest cases, single-trial `45.83 ns` / `458.257 ms`) whereas post-audit verified runs recorded `94` C assertions, `11` pytest cases, and 5-trial median `45.73 ns`. *(Left untouched per Milestone 1 protection rules; recommended for a future main-docs sync.)*
2. **Filename Mismatch in `docs/validation_strategy.md`:** Line 17 cites `tests/python/test_cross_validation.py`, whereas the actual test module is `tests/python/test_transpiler_and_c_parity.py`.
3. **Loop Bound Description Mismatch in `docs/architecture.md`:** Line 62 states traversal is bounded by `model->num_nodes` while normally terminating within `model->max_depth + 1`; `decision_tree.c` enforces `num_nodes` strictly as the loop bound and validates `max_depth < num_nodes`.
4. **Header CRC Gap (`BIN-01`):** `OBCML v1` CRC-32 covers payload bytes only, leaving header fields (`num_features`, `num_classes`, `flags`) unprotected (`OBCML v2` proposed separately).
5. **Trivial M1 Benchmark Dataset:** The synthetic telemetry dataset yields `100%` test accuracy on a depth-3, 7-node tree (`1,200/400` 2-way split), which cannot differentiate expressive non-linear or uncertainty-aware methods.

---

## Part B: Phase 2 — Weighted Decision Matrix & Direction Selection

### Evaluation Criteria & Weights (Total = 100%)

| Criterion | Weight | Scoring Scale (1 = Poor, 5 = Excellent) |
|---|---:|---|
| 1. Relevance to `RES-VSSC-2026-019` | 12% | Direct alignment with spaceborne OBC ML inference |
| 2. Prediction Accuracy & Reliability | 18% | Preservation of quality, calibration, and critical fault FNR |
| 3. Compatibility with Constrained OBCs (C99/MISRA/Ada83) | 15% | Determinism, zero heap, bounded stack/WCET, no `libm` |
| 4. Potential Original Technical Contribution | 12% | Defensible research gap beyond standard engineering |
| 5. RAM, Flash & Compute Efficiency | 12% | Savings on typical OBC workloads within strict bounds |
| 6. Mathematical Feasibility & Analytical Rigor | 10% | Tractable error/risk bounds without heuristic guesswork |
| 7. Energy Implications | 6% | Reduction in average MACs/memory fetches |
| 8. Implementation Complexity & Verification Risk | 6% | Clean testability on desktop + future Ada83/MISRA path |
| 9. Experimental Reproducibility | 4% | Deterministic seeds, Python-vs-C parity |
| 10. Prior-Art Differentiation & Team Feasibility | 5% | Room for distinct contribution within project timeline |

### Weighted Scoring Matrix

| Direction | Rel (12%) | Acc/Rel (18%) | OBC/Port (15%) | Contrib (12%) | Mem/Comp (12%) | Math (10%) | Energy (6%) | Impl (6%) | Repro (4%) | PriorArt/Feas (5%) | **Weighted Score (/5.00)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Accuracy-Aware Adaptive Inference** | 5 | 5 | 4 | 5 | 4 | 5 | 4 | 4 | 5 | 4 | **4.59** |
| **2. Hybrid Lightweight ML Architectures** | 5 | 4 | 5 | 4 | 4 | 4 | 4 | 4 | 5 | 4 | **4.32** |
| **3. Computation-Efficient Prediction Methods** | 4 | 4 | 5 | 2 | 5 | 4 | 4 | 5 | 5 | 3 | **4.05** |
| **4. Adaptive Numerical Precision** | 4 | 3 | 2 | 4 | 4 | 3 | 4 | 2 | 4 | 3 | **3.25** |
| **5. Resource-Aware Model Execution (OS/Sched)** | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 | 3 | **3.04** |

### Score Justification & Selection

1. **PRIMARY DIRECTION — Accuracy-Aware Adaptive Inference (`4.59 / 5.00`):**
   - *Why Selected:* Directly obeys the non-negotiable accuracy-first rule: easy/nominal telemetry frames exit through a lightweight verified Stage-1 classifier **only** when calibrated margin/risk bounds guarantee fidelity, while boundary or fault-ambiguous samples escalate deterministically to Stage 2. Bounded two-stage WCET ($T_1 + T_2$) preserves C99/MISRA/Ada83 determinism while reducing average compute and energy.
2. **SECONDARY DIRECTION — Hybrid Lightweight ML Architectures (`4.32 / 5.00`):**
   - *Why Secondary:* Provides the structural foundation for Stage 1 + Stage 2 pairing (e.g., Linear/Gaussian/Tree Stage 1 + compact 2–3 layer MLP Stage 2) and yields standalone hybrid baselines if adaptive gating thresholds are disabled.
3. **FALLBACK DIRECTION — Computation-Efficient Prediction Methods (`4.05 / 5.00`):**
   - *Why Fallback:* Algebraic scaling folding, precomputed Gaussian NB constants, argmax-only Logistic Regression, and piecewise-linear LUTs carry low mathematical risk and immediately benefit Milestones 2–6 even on tasks where adaptive routing offers minimal benefit.
4. **Why Directions 4 & 5 Are Deprioritized:**
   - **Adaptive Numerical Precision (`3.25`):** Target VSSC OBC FPU/fixed-point ISA is unconfirmed; dynamic precision switching adds verification complexity for MISRA C / Ada83 and risks numerical instability in small-variance/ill-conditioned regimes.
   - **Resource-Aware OS Execution (`3.04`):** RTOS scheduling, core count, and minor-frame budgets are unknown until VSSC hardware specs arrive; evaluating scheduling overheads without target hardware invites speculative claims.

---

## Part C: Critical Review Decision (Post-Refinement)

**Decision: Option B — Retain `MR-Cascade` as Primary Candidate with Significant Modifications.**

**Evidence & Reasoning:**
- **Why NOT Reject (Option C):** The core motivation—avoiding unnecessary full-network computation on clear nominal telemetry while protecting safety-critical fault accuracy under bounded static memory—remains strongly supported by literature gaps (`BranchyNet` 2016, `Bolukbasi et al.` 2017, `Han et al.` 2021) and spacecraft telemetry duty cycles.
- **Why NOT Retain Unmodified (Option A):** Critical audit (`docs/advanced_research/critical_mathematical_review.md` through `prior_art_overlap_matrix.md`) identified five substantive deficiencies in the initial draft that must be corrected before Stage D implementation:
  1. *Uncalibrated Margin Confusion:* The softmax inequality $p_{\max} \ge [1+(C-1)e^{-m}]^{-1}$ cannot establish posterior confidence or accuracy (`critical_mathematical_review.md`).
  2. *Informal Calibration:* Replaced with Clopper–Pearson exact Binomial upper bounds, fixed-sequence FWER control across $C$ classes, $n_{\min}$ insufficient-sample fallback ($\tau_c = +\infty$), and `float32` parity calibration (`statistical_calibration_design.md`).
  3. *Axis-Aligned OOD Weakness:* Hypercube envelope suffers dimensional tail inflation and misses correlated off-manifold anomalies; upgraded to physical sanity bounds + standardized $L_2^2$ / diagonal Mahalanobis / low-rank residual comparison (`ood_detection_comparison.md`).
  4. *Overstated WCET Claim:* `T1 + T2` is an arithmetic complexity model, not a verified WCET without target ISA, wait-states, and compiler analysis (`wcet_and_memory_analysis.md`).
  5. *Prior-Art Overlap:* `US10489634B2` and `Geifman & El-Yaniv (2017)` require strict empirical differentiation via controlled ablations (`ablation_study_plan.md`, `prior_art_overlap_matrix.md`), with zero novelty claims prior to experimental proof.
- **M1 Consistency Provenance:** Reconciled pre-audit `README.md`/`decision_tree.md` numbers (`50` C / `8` pytest / `45.83 ns`) against the verified 2026-12-08 Windows host run (`94` C assertions, `2/2` CTest, `11/11` pytest = `13` test cases, `45.73 ns` 5-trial median) in `prior_art_overlap_matrix.md`.

