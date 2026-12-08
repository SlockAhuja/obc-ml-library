# Engineering Development Log — OBC-ML Library (RES-VSSC-2026-019)

## 2026-12-08 — Milestone 1: Foundation & Decision Tree Classifier

### Completed Tasks
1. Created modular repository layout (`include/obcml/`, `src/core/`, `src/algorithms/`, `src/platform/host/`, `transpiler/`, `models/`, `examples/`, `tests/`, `benchmarks/`, `docs/`).
2. Authored system architecture, software requirements, mathematical foundations, binary model format (`OBCML v1`), validation strategy, and Decision Tree algorithm dossier.
3. Implemented freestanding C99 core utilities (`memory_utils.c`, `numeric_utils.c`, `model_loader.c`) with zero heap allocation, explicit IEEE-754 finiteness checks, endian-safe deserialization, and IEEE 802.3 CRC-32 verification.
4. Implemented iterative Decision Tree classifier (`decision_tree.c`) with static-header (`obcml_dt_init_static`) and binary-buffer (`obcml_dt_load_from_buffer`) support plus bounded loop cycle protection.
5. Implemented Python transpiler (`model_converter.py`, `decision_tree_converter.py`, `model_validator.py`) exporting `.obcml` binaries, `*_model.h` static C headers, and `.json` metadata.
6. Generated reproducible spacecraft telemetry health dataset (`1,600` samples, `6` features, `4` classes), trained `DecisionTreeClassifier`, and verified `100%` prediction parity across Scikit-learn, Python `.obcml` decoder, C binary loader, and C static ROM header.
7. Built and verified under MSVC `19.51` (`/W4 /WX`) via CMake/CTest and GCC `16.1.0` (`-ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic`), plus `pytest` (`8/8` passed) and C unit tests (`50/50` assertions passed).
8. Completed independent technical audit (`docs/audit/`), fixed audit-identified host/core edge defects (QPC timer precision, `max_depth` validation, CSV `NaN` row handling, `NULL` guards in read helpers, multi-trial benchmark dispersion), and expanded test coverage to `94` C assertions and `11` Python tests.

### Windows Host Verification Record (2026-12-08)
- **Environment:**
  - OS: Windows
  - Python: `3.12.10` (`pytest 9.1.1`)
  - Build Toolchain: `CMake` (`Release` configuration), `MSBuild 18.8.2`, Windows SDK `10.0.28000.0`
- **Verification Results:**
  - CMake configuration: **SUCCESS**
  - Release build: **SUCCESS**
  - CTest: **`2/2` passed** (`decision_tree_c_unit_tests` with `94/94` C assertions, `decision_tree_end_to_end_demo`)
  - Python tests (`pytest`): **`11/11` passed**
  - Total test cases reported: **`13` passed** (`2` CTest + `11` pytest)
- **Operational Note:** An initial build/test command failure occurred because commands were invoked from the parent workspace directory rather than inside `obc-ml-library/`. Running from `obc-ml-library/` resolved the failure immediately; **no source-code correction was needed** for that issue.
- **Scope Boundary:** This verification establishes host-based Windows execution only; it does **not** establish MISRA C compliance, Ada83 compatibility, or target ISRO OBC verification.

### Accuracy-First & Performance-Optimized Research Framework (2026-12-08)
- Authored formal research methodology and reusable templates under `docs/research/`:
  - `algorithm_comparison_strategy.md` (classification vs. regression taxonomy across all 6 algorithms)
  - `numerical_precision_strategy.md` (portable C, algebraic optimizations, `float32`, `float64` oracle, fixed-point, quantization, LUTs, assembly, batching, parallelism)
  - `accuracy_validation_framework.md` (3-way train/val/locked-test split, anti-leakage, FN/FP critical fault metrics, regression error bounds, adversarial & boundary tests)
  - `performance_optimization_strategy.md` (sequential, batched, parallel, pipelined, and multi-model pipelines)
  - `benchmarking_methodology.md` (multi-trial dispersion, memory/stack/code breakdown, host vs. target separation)
  - `model_selection_policy.md` (6-stage hierarchical gate & Pareto frontier selection)
  - Reusable templates under `docs/research/templates/` (`experiment_report_template.md`, `benchmark_record_template.md`)
- **Milestone 1 Protection:** M1 Decision Tree implementation remains frozen and unmodified as the reference baseline.

### Key Technical Decisions
- **Dual Representation (`.obcml` + `*_model.h`):** Supports both buffer-loaded telecommand/file models and zero-I/O `.rodata` compile-time arrays.
- **`float64 -> floor(float32)` Threshold Quantization:** Guarantees exact split parity with Scikit-learn for every finite `float32` input without needing `double` arithmetic onboard.
- **No Heap Allocation in Core Runtime:** Caller provides fixed `obcml_dt_node_t[]` storage (or `const` ROM array), keeping dynamic memory usage at `0` bytes.
- **Reject Non-Finite Inputs:** `NaN`/`Inf` features return `OBCML_ERR_INVALID_INPUT` rather than silently evaluating `NaN <= threshold` as false.

### Unresolved Questions (Pending VSSC OBC Specification)
1. Target OBC processor architecture and endianness (e.g., SPARC V8 / LEON3, PowerPC, ARM Cortex-R, RISC-V).
2. Availability of hardware IEEE-754 FPU vs fixed-point / software floating-point constraints.
3. Target Ada83 compiler toolchain and specific MISRA C edition (`MISRA C:2012` vs `C:2023`) + static analysis toolset.
4. Available SRAM / PROM budget and target maximum inference WCET per control cycle.

### Next Milestones
- **Milestone 2:** Linear Regression (`linear_regression.c`, transpiler support, unit & parity tests, benchmarks).
- **Milestone 3:** Logistic Regression (`logistic_regression.c` with argmax fast-path and optional probability mode).
- **Milestone 4:** Gaussian Naive Bayes (`naive_bayes.c` with offline precomputed log-variance constants).
- **Milestone 5:** Linear SVM (`linear_svm.c`).
- **Milestone 6:** Small Neural Network (2–3 dense layers with static ping-pong activation buffers).
- **Future Hardening:** MISRA C static analysis pass, Ada83 specification/body implementation, and target OBC assembly optimization.



---

## Core Library Completion Update (Milestones 2–6, Unified Transpiler & Embedded Readiness) — 2026-12-08

### Summary of Completed Core Engineering Work
1. **OBCML v2 Container Upgrade (Backward-Compatible with v1):**
   - Extended `include/obcml/obcml.h`, `src/core/model_loader.c`, and `transpiler/model_converter.py` with `OBCML_FORMAT_VERSION_V2` (`header_crc32` at offset `0x1C..0x1F` protecting bytes `[0x00..0x1B]`, plus reserved `flags` bit enforcement), while retaining full `OBCML v1` compatibility for Milestone 1 Decision Tree artifacts (`telemetry_dt`).
   - Added freestanding IEEE-754 `obcml_expf`, `obcml_sigmoidf`, `obcml_tanhf`, and max-shifted `obcml_softmax` in `src/core/numeric_utils.c` with zero `<math.h>` / `libm` dependency.
2. **Algorithms Implemented & Verified (M2–M6):**
   - **M2 Linear Regression:** `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` (`linear_regression.h` / `.c`, converter, C unit suite, Python-vs-C parity).
   - **M3 Logistic Regression:** Binary & multiclass `LogisticRegression` with `predict` and freestanding `predict_proba`.
   - **M4 Linear SVM:** Binary & OvR multiclass `LinearSVC` plus binary `SVC(kernel='linear')`, rejecting multiclass OvO / non-linear kernels.
   - **M5 Gaussian Naive Bayes:** Precomputed class log constants and inverse variances for division/log-free inference (`predict` and `predict_proba`).
   - **M6 Small Neural Network:** 1–4 dense layer feedforward MLP (`MLPClassifier` / `MLPRegressor`, width <= 256, `LINEAR/RELU/TANH/SIGMOID/SOFTMAX`) using caller-owned ping-pong scratch buffers.
3. **Unified Offline Transpiler & Validation:**
   - Added `transpiler/unified_transpiler.py` with auto-detection, strict configuration/bounds checks, `.obcml` + `*_model.h` + `.json` + `*_conversion_report.json` output, CLI interface, and C-runtime parity verification.
   - Verified static-header (`*_model.h`) compilation with GCC (`-std=c99 -O2 -Wall -Wextra -Werror`) and binary-vs-static parity across M2–M6.
4. **Freestanding Build, Benchmarking & Documentation Suite:**
   - Verified standalone GCC `-ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic` build across all 9 runtime translation units (`15,588 B .text`, `1,024 B .data`, `0 B .bss`).
   - Added `benchmarks/execution_time/run_all_benchmarks.py` (5-trial host latency + footprint + locked-split parity across M1–M6) and complete M1–M6 engineering documentation under `docs/algorithm_specifications/`, `docs/model_format.md`, `docs/transpiler_specification.md`, `docs/embedded_portability.md`, `docs/ada83_porting_plan.md`, `docs/misra_compliance_plan.md`, `docs/validation_strategy.md`, `docs/benchmarking_methodology.md`, and `docs/core_completion_report.md`.
5. **Boundaries Preserved:**
   - Milestone 1 `decision_tree.c` inference logic and `research/mr_cascade/` experimental results were left untouched.
   - Formal MISRA C compliance, Ada83 compiler verification, and target spacecraft OBC hardware execution are explicitly recorded as **pending** external toolchain/hardware availability.
