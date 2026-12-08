# OBC-ML — Complete Project Guide & Technical Reference

**Project:** OBC-ML — Lightweight Machine Learning Library for Onboard Computers  
**ISRO RESPOND Basket 2026 Problem Code:** `RES-VSSC-2026-019`  
**Research Centre:** Vikram Sarabhai Space Centre (VSSC), Thiruvananthapuram  
**Research Area:** Machine Learning, System Software and Microprocessors  
**Core Release Baseline:** `v1.0.0-core` (2026-12-08)

---

## Table of Contents
1. [Chapter 1 — Project Overview](#chapter-1--project-overview)
2. [Chapter 2 — Problem Statement and Requirements](#chapter-2--problem-statement-and-requirements)
3. [Chapter 3 — Complete System Architecture](#chapter-3--complete-system-architecture)
4. [Chapter 4 — Six Machine Learning Algorithms](#chapter-4--six-machine-learning-algorithms)
5. [Chapter 5 — Unified Transpiler & Binary Container Formats](#chapter-5--unified-transpiler--binary-container-formats)
6. [Chapter 6 — Embedded C99 Inference Runtime](#chapter-6--embedded-c99-inference-runtime)
7. [Chapter 7 — Testing and Validation](#chapter-7--testing-and-validation)
8. [Chapter 8 — Performance Benchmarking](#chapter-8--performance-benchmarking)
9. [Chapter 9 — Freestanding Compilation & Section Footprint](#chapter-9--freestanding-compilation--section-footprint)
10. [Chapter 10 — MISRA C and Ada83 Portability Strategy](#chapter-10--misra-c-and-ada83-portability-strategy)
11. [Chapter 11 — Current Limitations](#chapter-11--current-limitations)
12. [Chapter 12 — Separate Advanced Research Track: MR-Cascade](#chapter-12--separate-advanced-research-track-mr-cascade)
13. [Chapter 13 — Future Roadmap](#chapter-13--future-roadmap)
14. [Chapter 14 — Repository Guide & Reproduction Commands](#chapter-14--repository-guide--reproduction-commands)
15. [Chapter 15 — Final Project Status](#chapter-15--final-project-status)

---

## Chapter 1 — Project Overview

### 1.1 What Is OBC-ML?
**OBC-ML** (`obc-ml-library`) is a lightweight, dependency-independent Machine Learning (ML) inference library and offline transpilation toolchain engineered specifically for resource-constrained **Onboard Computers (OBCs)** aboard launch vehicles and spacecraft. It separates heavy model training (performed on ground workstations in Python/Scikit-learn) from deterministic, fixed-memory model execution onboard flight processors in portable **freestanding C99**.

### 1.2 Why Is It Being Developed?
Modern launch-vehicle and satellite subsystems generate high-rate sensor streams covering attitude control, propulsion pressure/temperature curves, power bus voltages, thermal telemetry, and actuator health. Executing classical fault detection, isolation, and recovery (**FDIR**), telemetry state classification, and parametric regression onboard enables sub-millisecond response times without waiting for ground-station visibility windows or downlinking raw high-bandwidth telemetry.

### 1.3 Why Conventional ML Frameworks Are Unsuitable for OBCs
Standard desktop ML ecosystems—such as Scikit-learn, PyTorch, TensorFlow, ONNX Runtime, and SciPy—cannot run inside spacecraft flight software because they rely on:
- **Dynamic Heap Allocation (`malloc`/`new`):** Flight software coding standards forbid unbounded heap allocation due to memory fragmentation and non-deterministic allocation latency.
- **Large Runtime Footprints:** Python interpreters, NumPy, and BLAS shared libraries consume tens to hundreds of megabytes of RAM/ROM, whereas embedded OBC SRAM and EEPROM/Flash budgets are often measured in kilobytes to a few megabytes.
- **OS & Math Library Dependencies:** Desktop engines expect POSIX threads, dynamic linking, file systems, and full C standard math (`libm`), none of which exist identically in bare-metal or RTOS-hosted flight partitions.
- **Non-Deterministic Execution & Unverified Integrity:** Standard pickle files (`*.pkl`) execute arbitrary Python bytecode on load, offer no bit-flip integrity verification (CRC), and provide no static worst-case loop guarantees.

### 1.4 Connection to ISRO RESPOND Basket 2026 (`RES-VSSC-2026-019`)
The Vikram Sarabhai Space Centre (**VSSC**, Thiruvananthapuram) proposed `RES-VSSC-2026-019` (*"Machine Learning (ML) Library for Onboard Computers"*) under the ISRO RESPOND Basket 2026 call. OBC-ML establishes the verified C99 core baseline (`v1.0.0-core`) addressing all core algorithmic and transpilation requirements of that problem statement while maintaining strict engineering discipline regarding unverified hardware and compliance gates.

---

## Chapter 2 — Problem Statement and Requirements

### 2.1 Official Problem Description (`RES-VSSC-2026-019`)
The problem statement targets an independent, lightweight onboard ML library supporting:
1. Execution of pretrained traditional ML algorithms (**Decision Trees, Linear Regression, Logistic Regression, Linear SVM, Gaussian Naive Bayes**) and **small neural networks (~2–3 layers)**.
2. A custom **transpiler** converting pretrained models from standard ML frameworks into lightweight onboard-compatible data structures.
3. Low memory footprint, deterministic execution, numerical reliability, portability, and zero dependence on external ML libraries inside the onboard inference engine.
4. Eventual readiness for **MISRA C**, **Ada83**, and **processor-specific assembly optimizations**.

### 2.2 Official ISRO Requirements vs. Engineering Implementation Choices

| Requirement Dimension | Official ISRO Problem Requirement | OBC-ML Engineering Choice (`v1.0.0-core`) |
| --- | --- | --- |
| **Algorithm Scope** | Traditional ML (DT, LinReg, LogReg, SVM, NB) + ~2–3 layer NNs | Implemented all 6 families (M1–M6) supporting 11 Scikit-learn estimators; MLP supports 1–4 dense layers (up to 3 hidden layers, width <= 256) |
| **Zero External Runtime Deps** | No external ML libraries onboard | Freestanding C99 (`<stdint.h>`, `<stddef.h>`, `<float.h>` only); custom `obcml_expf`, `obcml_tanhf`, `obcml_sigmoidf`, `obcml_softmax` without `<math.h>` |
| **Model Transpilation** | Convert pretrained models to onboard structures | `unified_transpiler.py` emitting CRC-32 `OBCML v1/v2` binary blobs + flash-ready static `*_model.h` C headers |
| **Memory Discipline** | Low memory consumption | Zero `malloc`/`free`; caller-supplied fixed arrays / ROM static structs and ping-pong scratch (`<= 2 KiB` max for MLP) |
| **Integrity & Safety** | Numerical reliability & embedded safety | Byte-wise LE unpacking, IEEE-754 finiteness checks, IEEE CRC-32 payload (`v1`/`v2`) and header (`v2`) checksums |
| **MISRA C / Ada83 / Assembly** | Target Ada83, MISRA C, processor assembly support | Core C99 adheres to static/bounded subset + formal prep plans documented (`ada83_porting_plan.md`, `misra_compliance_plan.md`); actual compliance & assembly remain pending target hardware |

---

## Chapter 3 — Complete System Architecture

OBC-ML enforces a strict **Ground vs. Onboard** operational split so complex model fitting never touches flight software:

```text
[ GROUND / EARTH SEGMENT (Python + Scikit-learn) ]
  Dataset (Train / Val / Locked Test)
        │
        ▼
  Scikit-learn Model Training (float64)
        │
        ▼
  unified_transpiler.py
   ├─ Auto-detect estimator & check topology/bounds
   ├─ Precompute constants (NB log-constants, inverse variances)
   ├─ Convert parameters to IEEE-754 float32 (DT threshold floor protection)
   └─ Emit:  (a) <name>.obcml (v1 or v2 binary, CRC-32 protected)
             (b) <name>_model.h (Static C99 ROM array + <name>_init())
             (c) <name>.json & <name>_conversion_report.json

======================= Telemetry Upload / ROM Flash Link =======================

[ ONBOARD / SPACECRAFT SEGMENT (Freestanding C99, Zero Heap) ]
  Raw .obcml byte buffer OR static *_model.h flash struct
        │
        ▼
  obcml_*_load_from_buffer() / obcml_*_init_static()
   ├─ Verify magic ("OBCM"), version (1/2), algo_id, payload size
   ├─ Verify header_crc32 (v2) & payload_crc32 (v1 & v2)
   └─ Validate parameter finiteness, indices, variances > 0, bounds
        │
        ▼
  obcml_*_predict() / obcml_*_predict_proba() / obcml_*_forward()
   └─ Bounded iterative execution -> scalar value, class index [0..C-1], or probabilities
```

### Key Architectural Guarantees
1. **Unidirectional Ground-to-Flight Flow:** Python, NumPy, Scikit-learn, and file parsing (`src/platform/host/`) never enter the core flight static library (`obcml`).
2. **Dual Deployment Modes:** Mission software can either compile model weights directly into read-only flash/ROM (`*_model.h`) or load updated `.obcml` parameter tables into pre-allocated SRAM buffers cleanly validated by CRC-32 before execution.
3. **Separation of Experimental Research:** Experimental two-stage research (`research/mr_cascade/`) resides outside `src/`, `include/`, and `transpiler/` so the core flight library stays compact, clean, and deterministic.

---

## Chapter 4 — Six Machine Learning Algorithms

All six algorithms share unified status codes (`obcml_status_t`), `OBCML_MAX_CLASSES` / feature guards, non-finite input rejection, zero heap allocation, and bounded loops.

### 4.1 Decision Tree (`OBCML_ALGO_DECISION_TREE = 1`) — Milestone 1
- **Concept & Math:** Recursively partitions feature space $\mathbb{R}^D$ via orthogonal splits. Starting from `root_index` ($i = 0$), internal nodes ($f_i \ge 0$) branch iteratively via $x_{f_i} \le \theta_i \implies L_i$, else $R_i$, until reaching a leaf ($f_i = -1$) returning $c_i \in \{0,\dots,C-1\}$.
- **Supported Input:** `sklearn.tree.DecisionTreeClassifier` with contiguous labels $[0 \dots C-1]$.
- **Representation:** Flat node array of `16`-byte `obcml_dt_node_t` records (`threshold`, `left_child`, `right_child`, `feature_index`, `class_label`).
- **Transpiler Protection (`float64 -> float32`):** Uses `floor_float32_preserving_le(threshold)` (`np.nextafter` downward if float32 rounding pushes a threshold up) so samples satisfying `(float32)x <= f64_threshold` do not flip branch near split boundaries.
- **C Inference:** Iterative bounded loop `for (steps = 0; steps <= max_depth; ++steps)` — **zero call-stack recursion**; detects malformed cycles via loop exhaustion (`OBCML_ERR_INVALID_MODEL`).
- **Worked Numerical Example:** Telemetry sample `[0.42, -1.10, 3.80, ...]`: Root tests $x_2 \le 2.50$; since $3.80 > 2.50$, traversal steps to right child `index=2`, tests $x_0 \le 0.50$ ($0.42 \le 0.50 \implies$ leaf class `1`, Minor Fault).
- **Complexity:** $O(d_{\max})$ time, `32 B` handle (64-bit) + `16 * num_nodes` B RAM (`decision_tree.o`: `1,304 B .text`).
- **Testing:** `decision_tree_c_unit_tests`, `decision_tree_end_to_end_demo`, boundary probes (exact threshold $\pm 10^{-5}$), depth-0 constant trees, and `telemetry_dt` parity.

### 4.2 Linear Regression (`OBCML_ALGO_LINEAR_REGRESSION = 2`) — Milestone 2
- **Concept & Math:** Predicts continuous physical quantities (e.g., thermal drift, propellant estimate):
  $$\hat{y}(\mathbf{x}) = b + \sum_{j=0}^{D-1} w_j x_j$$
- **Supported Input:** `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` (`1D coef_`, $1 \le D \le 32767$; multi-target rejected).
- **Representation:** Payload stores scalar `intercept` (`f32`) + `weights[D]` (`f32`).
- **C Inference:** Accumulates in `double acc = (double)model->intercept` before casting back to `float` (`obcml_real_t`), preventing catastrophic cancellation on large feature sums.
- **Worked Numerical Example:** With $b = 1.5$, $\mathbf{w} = [2.0, -0.5]$ and $\mathbf{x} = [3.0, 4.0]$: $\hat{y} = 1.5 + (2.0\times 3.0) + (-0.5\times 4.0) = 5.5$.
- **Complexity:** $O(D)$ MACs, $4(1+D)$ B payload (`linear_regression.o`: `1,060 B .text`).
- **Testing:** `linear_regression_c_unit_tests`, `LinearRegression` & `Ridge` parity (max relative error `3.52e-6`), multi-target rejection.

### 4.3 Logistic Regression (`OBCML_ALGO_LOGISTIC_REGRESSION = 3`) — Milestone 3
- **Concept & Math:** Linear log-odds model.
  - Binary ($C=2$): 1 weight row produces logit $z = b_0 + \mathbf{w}_0 \cdot \mathbf{x}$; $\hat{y} = \mathbb{I}[z > 0]$, $P(y=1|\mathbf{x}) = \sigma(z) = 1/(1 + e^{-z})$.
  - Multiclass ($C \ge 3$): $C$ rows produce logits $z_c = b_c + \mathbf{w}_c \cdot \mathbf{x}$; $\hat{y} = \arg\max_c z_c$, probabilities via max-shifted `obcml_softmax`.
- **Supported Input:** `sklearn.linear_model.LogisticRegression` ($1 \le D \le 32767$, $2 \le C \le 256$).
- **Representation:** `rows = (C == 2) ? 1 : C`; payload = `biases[rows]` + row-major `weights[rows * D]`.
- **C Inference:** `obcml_logreg_predict` avoids all exponentials cleanly via logit comparison; `obcml_logreg_predict_proba` evaluates freestanding `obcml_sigmoidf` / `obcml_softmax`.
- **Complexity:** $O(D)$ binary / $O(CD)$ multiclass (`logistic_regression.o`: `2,600 B .text`).
- **Testing:** C unit tests + `C = 2, 3, 5` class and probability parity against Scikit-learn.

### 4.4 Linear SVM (`OBCML_ALGO_LINEAR_SVM = 5`) — Milestone 4
- **Concept & Math:** Maximum-margin separating hyperplanes $s_r(\mathbf{x}) = b_r + \mathbf{w}_r \cdot \mathbf{x}$. Binary predicts $\mathbb{I}[s_0(\mathbf{x}) > 0]$; multiclass One-vs-Rest predicts $\arg\max_r s_r(\mathbf{x})$.
- **Supported Input:** `LinearSVC` (binary & multiclass OvR) and binary `SVC(kernel='linear')` (transpiler explicitly rejects multiclass OvO `SVC` and kernel SVMs `rbf`/`poly`/`sigmoid`).
- **Representation & Inference:** Matches Logistic Regression binary layout (`biases[rows] + weights[rows * D]`), exposing `obcml_lsvm_decision_function` and `obcml_lsvm_predict` using pure multiply-accumulate (zero transcendentals).
- **Complexity:** $O(D)$ binary / $O(CD)$ multiclass (`linear_svm.o`: `1,544 B .text`).
- **Testing:** Binary `LinearSVC`, binary `SVC(kernel='linear')`, 4-class `LinearSVC`, and multiclass `SVC` OvO rejection.

### 4.5 Gaussian Naive Bayes (`OBCML_ALGO_NAIVE_BAYES = 4`) — Milestone 5
- **Concept & Math:** Assumes conditional feature independence $\mathcal{N}(\mu_{c,j}, \sigma^2_{c,j})$. Standard inference computes:
  $$\ell_c(\mathbf{x}) = \ln P(y=c) - \frac{1}{2}\sum_{j=0}^{D-1} \ln(2\pi\sigma^2_{c,j}) - \frac{1}{2}\sum_{j=0}^{D-1} \frac{(x_j - \mu_{c,j})^2}{\sigma^2_{c,j}}$$
- **Transpiler Optimization:** To eliminate all runtime $\ln(\cdot)$ and division instructions onboard, the transpiler precomputes both `class_log_constants[c]` and `inv_variances[c, j] = 1.0 / var_[c, j]`.
- **Runtime Safeguard:** Zero variance (`var <= 0`) on constant training features is regularized by Scikit-learn `var_smoothing` and rejected if non-finite or `<= 0.0f` during both transpilation and `obcml_nb_validate`.
- **Complexity:** $O(C \cdot D)$ multiply/subtract operations for `predict`; `predict_proba` uses max-shifted `obcml_softmax` (`naive_bayes.o`: `1,788 B .text`).
- **Testing:** `naive_bayes_c_unit_tests`, `C = 2, 4` Python-vs-C parity, and constant-feature zero-variance test.

### 4.6 Small Neural Network (`OBCML_ALGO_NEURAL_NETWORK = 6`) — Milestone 6
- **Concept & Math:** Compact dense feedforward multilayer perceptron (MLP) evaluating $1 \le L \le 4$ weight layers (matching the `~2–3` hidden layer requirement plus output layer):
  $$\mathbf{h}^{(l)} = \phi_l\left(W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right), \quad \phi_l \in \{\text{LINEAR}, \text{RELU}, \text{TANH}, \text{SIGMOID}, \text{SOFTMAX}\}$$
- **Supported Input:** `MLPClassifier` and `MLPRegressor` with `identity`, `relu`, `tanh`, `logistic` activations, $1 \le L \le 4$, max width $\le 256$. Deeper/wider topologies are rejected.
- **Zero-Allocation Ping-Pong Execution:** Rather than `malloc`-ing intermediate layer activation arrays, `obcml_nn_forward` alternates between two caller-supplied buffers `scratch_a` and `scratch_b` of size `scratch_cap >= max(in_dim, out_dim)`. Emitted static headers define `<NAME>_SCRATCH_CAP` at compile time.
- **Benchmark Architecture (`6 -> 16 -> 8 -> 4`):** Contains $6\times 16 + 16\times 8 + 8\times 4 = 256$ MACs (`obcml_nn_mac_count`), `284` total trainable floats, and requires just $2 \times 16 \times 4 = 128\text{ B}$ of caller scratch.
- **Complexity:** $O(\sum_l \text{in}_l \cdot \text{out}_l)$ (`neural_network.o`: `3,156 B .text`).
- **Testing:** Binary & 3/4-class `MLPClassifier` (`relu`, `tanh`, `logistic`), `MLPRegressor`, caller scratch capacity failure checks, and >4-layer rejection.

---

## Chapter 5 — Unified Transpiler & Binary Container Formats

### 5.1 Unified Offline Transpiler (`transpiler/unified_transpiler.py`)
`unified_transpiler.py` provides a single CLI and Python API accepting any of the **11 supported Scikit-learn estimator classes** (`DecisionTreeClassifier`, `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`, `LinearSVC`, `SVC`, `GaussianNB`, `MLPClassifier`, `MLPRegressor`), dispatching validation, emitting `.obcml`, `*_model.h`, `.json`, and `*_conversion_report.json`, and running optional C-runtime validation.

**Explicit Scope Limit:** OBC-ML does **not** claim universal Scikit-learn, TensorFlow, or PyTorch support. Ensembles (`RandomForest*`, `GradientBoosting*`), non-linear kernel SVMs, multiclass OvO `SVC`, non-Gaussian NB, multi-target regressors, and deep/convolutional/recurrent networks raise explicit `TypeError`/`ValueError` errors.

### 5.2 Binary Formats (`OBCML v1` and `OBCML v2`)
Both versions share a 32-byte little-endian header starting with ASCII `"OBCM"`:

| Offset | Size | Field | `OBCML v1` (M1 Default) | `OBCML v2` (M2–M6 Default) |
| --- | ---: | --- | --- | --- |
| `0x00..0x03` | 4 B | `magic` | `"OBCM"` | `"OBCM"` |
| `0x04..0x05` | 2 B | `format_version` | `1` | `2` |
| `0x06..0x07` | 2 B | `algorithm_id` | `1..6` | `1..6` |
| `0x08..0x0B` | 4 B | `num_features` | $D \ge 1$ | $D \ge 1$ |
| `0x0C..0x0F` | 4 B | `num_classes` | $C$ (`1` for regression) | $C$ (`1` for regression) |
| `0x10..0x13` | 4 B | `payload_size` | Must equal `buf_len - 32` | Must equal `buf_len - 32` |
| `0x14..0x17` | 4 B | `payload_crc32` | IEEE CRC-32 over `[0x20..end]` | IEEE CRC-32 over `[0x20..end]` |
| `0x18..0x1B` | 4 B | `flags` | Bit 0 = `FLOAT32 (0x1)` | Bit 0 = `FLOAT32 (0x1)`; bits `1..31 == 0` |
| `0x1C..0x1F` | 4 B | `reserved / header_crc32` | Reserved (`0`) | **IEEE CRC-32 over `[0x00..0x1B]`** |

**Why `OBCML v2` Matters:** During Milestone 1 audit (`BIN-01`), inspection showed `v1` protected only the payload, leaving `num_features`, `num_classes`, and `flags` unprotected in the header. `v2` adds `header_crc32` over `[0x00..0x1B]` and validates reserved flag bits before parsing payload bytes, while preserving 100% `v1` backward compatibility for M1 `telemetry_dt` artifacts.

### 5.3 Static C ROM Headers (`*_model.h`)
For flash-only systems without file loading, every transpiler run also writes `<name>_model.h` defining `static const` weight/node arrays in ROM and a `static inline obcml_status_t <name>_init(...)` wrapper binding directly to `obcml_*_init_static(...)`.

---

## Chapter 6 — Embedded C99 Inference Runtime

1. **Freestanding C99 Compliance:** Zero inclusion of `<stdio.h>`, `<stdlib.h>`, `<string.h>` heap functions, or `<math.h>`. Core utilities rely only on `<stddef.h>`, `<stdint.h>`, and `<float.h>`.
2. **Freestanding Math (`numeric_utils.c`):** Implements IEEE-754 bit-level finiteness validation (`obcml_is_finite_f32` via exponent bits `(u & 0x7F800000U) != 0x7F800000U`), range-reduced degree-5 polynomial `obcml_expf(x)` ($\ln 2$ split decomposition + $2^k$ exponent bit assembly clamped at `[-88, +88]`), `obcml_sigmoidf(x)`, `obcml_tanhf(x)`, and max-shifted `obcml_softmax(...)` to eliminate overflow during softmax exponentiation.
3. **Bounded Deterministic Loops:** Every tree traversal, dot product, and MLP layer executes with compile-time/load-validated loop bounds; zero recursion or dynamic stacks.
4. **Validation & Defensive APIs:** Null pointer checks (`OBCML_ERR_NULL_PTR`), non-finite feature checks (`OBCML_ERR_INVALID_INPUT`), capacity bounds (`OBCML_ERR_CAPACITY`), and structural integrity (`OBCML_ERR_INVALID_MODEL`) protect every entry point.

---

## Chapter 7 — Testing and Validation

All checks below were executed cleanly from the repository root (`obc-ml-library`) on **2026-12-08**:

| Verification Suite | Scope | Command | Result |
| --- | --- | --- | --- |
| **C99 Unit & Fault Tests** | M1–M6 unit math, CRC bit-flips, truncation, `NaN`/`Inf`, M1 demo | `ctest --test-dir build -C Release --output-on-failure` | **7/7 Passed** (`0.58s`) |
| **Python & C Parity Tests** | M1–M6 sklearn-vs-C predictions, CLI, unsupported error, GCC static headers | `python -m pytest -v tests/python` | **33/33 Passed** (`15.37s`) |
| **GCC Freestanding Compile** | All 9 core + algorithm `.c` files (`-ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic`) | `gcc ... -c src/core/*.c src/algorithms/*.c` | **0 Warnings / 0 Errors** |
| **MR-Cascade Research Tests** | Isolated calibration, routing, ULP parity, leakage & OOD tests | `python -m pytest -v research/mr_cascade/tests` | **7/7 Passed** (`14.46s`) |

Every single test (`telemetry_dt` static vs binary, all M2–M6 static headers compiled by GCC vs `obcml_eval_cli.exe` binary execution, CRC corruption rejection, and all boundary probes) passed without skipped assertions.

---

## Chapter 8 — Performance Benchmarking

Benchmarks evaluate compiled C Release binaries (`obcml_dt_bench.exe` and `obcml_eval_cli.exe`) on a locked 200-sample synthetic test split (`60/20/20` train/val/test, $D=6$, classification $C=4$), running `5` independent outer trials of `10,000` inferences each via Windows `QueryPerformanceCounter`.

### Table 8.1 — Documented Host Baseline Run & Archived Phase 5 Confirmation Run

| Algorithm | Documented Median Host Latency | Archived Phase 5 Median Latency | Model Binary Size (`.obcml`) | Runtime Handle + Params RAM | C vs. Python Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| **Decision Tree** (`depth=5`, 63 nodes) | **48.43 ns** | 55.55 ns | **1,056 B** | 1,040 B | Agreement = `1.0` (`0/293` mismatches) |
| **Linear Regression** ($D=6$) | **53.18 ns** | 60.86 ns | **60 B** | 40 B | Max Rel Error = `3.52e-6` |
| **Logistic Regression** ($D=6, C=4$) | **81.81 ns** | 94.07 ns | **144 B** | 136 B | Agreement = `1.0` |
| **Linear SVM** ($D=6, C=4$) | **84.60 ns** | 93.80 ns | **144 B** | 136 B | Agreement = `1.0` |
| **Gaussian Naive Bayes** ($D=6, C=4$) | **95.29 ns** | 96.21 ns | **240 B** | 240 B | Agreement = `1.0` |
| **Neural Network** (`6->16->8->4`) | **459.59 ns** | 540.84 ns | **1,224 B** | 1,256 B | Agreement = `1.0` |

*Storage Compression (`measure_memory.py`):* On the M1 `telemetry_dt` demo model (`7` nodes, `depth=3`), `.obcml` consumes **`160 B`** compared to **`1,814 B`** for Scikit-learn pickle (`11.34x` reduction) with `0 B` dynamic heap allocation.

> **Critical Interpretation Warning:** All nanosecond timings above were measured on an **AMD Ryzen 7 5800U Windows 11 desktop host**. Desktop dynamic frequency boost, deep caches, and out-of-order pipelines differ drastically from radiation-hardened OBC processors (e.g., LEON3/SPARC, Cortex-R). **These numbers are NOT flight OBC measurements, NOT processor-independent timing guarantees, and NOT verified WCET.** Notice how normal OS scheduling/power variations shifted median host times between the two recorded runs (`48.43 -> 55.55 ns`, `459.59 -> 540.84 ns`), proving why host measurements cannot substitute for target-cycle analysis.

---

## Chapter 9 — Freestanding Compilation & Section Footprint

Compiling all nine core and algorithm modules standalone with `gcc -ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic` (`GCC 16.1.0`) yielded the following ELF/COFF object sizes (`size`):

| Object Module | `.text` (B) | `.data` (B) | `.bss` (B) | Total (B) | Responsibility |
| --- | ---: | ---: | ---: | ---: | --- |
| `memory_utils.o` | 960 | 0 | 0 | 960 | Byte-wise LE unpacking & helpers |
| `model_loader.o` | 1,124 | 1,024 | 0 | 2,148 | Header validation + 256-entry CRC-32 LUT |
| `numeric_utils.o` | 2,052 | 0 | 0 | 2,052 | Freestanding `expf`/`sigmoidf`/`tanhf`/`softmax` |
| `decision_tree.o` | 1,304 | 0 | 0 | 1,304 | Iterative Decision Tree classifier |
| `linear_regression.o` | 1,060 | 0 | 0 | 1,060 | Scalar linear/Ridge/Lasso/ElasticNet regressor |
| `logistic_regression.o` | 2,600 | 0 | 0 | 2,600 | Binary & multiclass LR + `predict_proba` |
| `linear_svm.o` | 1,544 | 0 | 0 | 1,544 | Binary & OvR multiclass Linear SVM |
| `naive_bayes.o` | 1,788 | 0 | 0 | 1,788 | Gaussian Naive Bayes (`predict` + `predict_proba`) |
| `neural_network.o` | 3,156 | 0 | 0 | 3,156 | Dense MLP (`1–4` layers) with caller ping-pong scratch |
| **Combined Runtime Total** | **15,588** | **1,024** | **0** | **16,612** | **~15.2 KiB code + 1.0 KiB CRC LUT, 0 B `.bss`** |

**What These Figures Include and Exclude:** They represent the exact compiled machine code and static lookup table sizes for the entire 6-algorithm runtime on x86_64 host GCC. They **exclude** target-specific startup CRT code, RTOS wrappers, application-owned `model_storage` parameter arrays, host-only I/O (`host_io.c`, `host_timer.c`), and target ISA instruction density differences (SPARC/ARM Thumb-2 sizes will differ upon cross-compilation).

---

## Chapter 10 — MISRA C and Ada83 Portability Strategy

- **MISRA C Preparation (`docs/misra_compliance_plan.md`):** The C99 codebase avoids `malloc`/`free`, VLAs, recursion, and `<math.h>`/`<stdio.h>` in core modules, passing `-Wall -Wextra -Werror -pedantic` cleanly. Specific anticipated audit topics—such as `memcpy`/IEEE bit-inspection in `numeric_utils.c`, multiple early returns (Advisory Rule 15.5), and caller-bounded stack buffers—are catalogued alongside a `cppcheck --addon=misra` template configuration. **Formal MISRA C static analysis has NOT yet been run and compliance is NOT claimed.**
- **Ada83 Porting Strategy (`docs/ada83_porting_plan.md`):** Draft `.ads` specifications (`OBCML_Types`, `OBCML_Decision_Tree`, discriminated record handles, `in out Real_Array` caller scratch) map cleanly onto the existing API contracts. Key Ada83 constraints—specifically absence of Ada95 modular `Unsigned_32` bitwise types for runtime CRC-32 and absence of Ada95 elementary math packages—motivate generating Ada ROM packages directly from `unified_transpiler.py` alongside pure Ada83 polynomial transcendentals. **No Ada83 compiler build has been verified yet.**
- **Processor Assembly Optimization:** Deferred until VSSC identifies the concrete target OBC ISA (e.g., LEON3/SPARC or Cortex-R) so MAC loops (`dot`, `gemv`) can be vector/DSP-tuned cleanly behind clean C fallbacks.

---

## Chapter 11 — Current Limitations

Honest engineering reporting requires stating exact boundaries clearly:
1. **No Confirmed Flight OBC Hardware Specification:** Target CPU ISA, FPU availability (hard IEEE-754 float vs soft-float/fixed-point), clock rate, cache size, and SRAM/Flash partition sizes remain unconfirmed.
2. **No Target Processor Execution Measurements or Verified WCET:** Only Windows host timings exist; target cross-compiler benchmarks and static WCET bounds remain unmeasured.
3. **No Formal MISRA C Static Analysis Verification:** Compliance plan exists, but checker tool verification is pending.
4. **No Ada83 Compiler Verification:** Package designs exist, but Ada83 source implementation and compilation are pending.
5. **No Hardware-in-the-Loop or Flight Validation:** Core readiness on Windows desktop does **not** constitute spaceflight qualification.
6. **Limited Model Scope:** Tree ensembles, kernel SVMs, deep CNNs/RNNs, and >4-layer neural networks are intentionally out of scope.

---

## Chapter 12 — Separate Advanced Research Track: `MR-Cascade`

Contained strictly inside `research/mr_cascade/` (and documented across `docs/advanced_research/`), **MR-Cascade** (*Margin-and-Risk-Calibrated Two-Stage Hybrid Cascade*) investigates whether a cheap linear Stage-1 classifier paired with statistical calibration and an OOD gate can safely fast-exit nominal samples without harming critical-fault recall on Stage 2 (`CompactMLP`).

- **Design:** Stage 1 evaluates a fast linear classifier with an OOD detector (`DiagMahal`, `PCA-Residual`, `L2`, `Box`) and selects class margin thresholds $\tau_c$ using exact **Clopper–Pearson binomial upper bounds** and fixed-sequence FWER control (`alpha_nominal=0.01`, `alpha_fault=0.02`, `fwer_delta=0.05`) strictly on calibration data (`X_cal`), keeping `X_test` locked.
- **What Stage D Achieved (Safety Verified):** Across `Statlog Shuttle` (NASA Shuttle telemetry), `UCI SECOM`, and `Nonlinear FDIR`, `MR-Cascade` enforced **`0.0000` selective exit risk** and **`0.00%` OOD false fast-exit rate**, avoiding the failure mode of heuristic `SymmetricEarlyExit(p>=0.90)` (which dropped Shuttle Macro F1 `0.9774 -> 0.9097` and suffered `3.6x` higher critical FNR).
- **Critical Negative Experimental Findings (Preserved Honestly):** On all three evaluated datasets, **Stage-1 fast-exit coverage collapsed to `0.0%` (`100%` Stage-2 escalation, adding `+4.1%` to `+5.8%` MAC overhead)** due to three diagnosed mechanisms:
  1. Top-down fixed-sequence testing trapped calibration at `q=0.99` due to 5 extreme-margin linear outliers (`4.35%` error) on Shuttle even though `90%` of samples had only `0.184%` error;
  2. Insufficient fault calibration samples on `uci_secom` (`n_pred = 366 < n_min = 368`) + un-weighted MLP collapse (`FNR = 1.0`);
  3. Non-linear concentric boundary geometry (`synthetic_nonlinear_fdir`) that a linear hyperplane cannot isolate safely.
- **Current Research Verdict (`Decision B`):** **Revise the research algorithm** (nonlinear/tree Stage 1, Bonferroni grid search, class-weighted Stage 2) before considering Stage E or any C implementation. It is **strictly isolated** from the verified core library (`M1–M6`).

---

## Chapter 13 — Future Roadmap

1. **Freeze Verified Core Baseline (`v1.0.0-core`):** Lock M1–M6 APIs, `OBCML v1/v2` wire specs, and unified transpiler contracts.
2. **Formal MISRA C Static Analysis:** Execute PC-lint Plus / Helix QAC / `cppcheck --addon=misra` over `include/obcml/`, `src/core/`, and `src/algorithms/`, resolving or documenting deviations.
3. **Ada83 Porting & Compiler Verification:** Implement Ada83 packages + static `.adb` ROM backend cleanly under `GNAT -gnat83` or target vendor compiler.
4. **Confirm Target OBC Architecture & Toolchain:** Finalize LEON/SPARC, ARM Cortex-R, or indigenous OBC target specifications with VSSC.
5. **Processor-Specific Assembly Optimization:** Optimize inner `dot`/`gemv` MAC kernels for target DSP/FPU/pipeline architecture behind clean C fallback flags.
6. **Target Memory & Timing Measurements (WCET):** Measure ROM/RAM `.map`/`.su` footprints and cycle-accurate/ISS or hardware worst-case execution times.
7. **Hardware-in-the-Loop (HIL) Validation:** Execute closed-loop telemetry/fault-injection streams on representative engineering-model hardware.
8. **Space-Grade Qualification Planning:** Plan DO-178C / ECSS verification artifacts subject to programme feasibility and VSSC approvals.
9. **Continue MR-Cascade Research Independently:** Iterate on revised nonlinear Stage-1 cascade experiments without destabilizing the flight baseline.

---

## Chapter 14 — Repository Guide & Reproduction Commands

### Top-Level Structure
- `include/obcml/` — Public C99 APIs (`obcml.h`, `decision_tree.h`, `linear_regression.h`, `logistic_regression.h`, `linear_svm.h`, `naive_bayes.h`, `neural_network.h`).
- `src/core/` & `src/algorithms/` — Freestanding C99 runtime (zero OS/math/heap deps).
- `src/platform/host/` — Host file I/O & Windows timer utilities.
- `transpiler/` — Unified offline transpiler (`unified_transpiler.py`) & M1–M6 converters.
- `models/` & `examples/` — Telemetry CSV splits, exported M1 `telemetry_dt` assets, and C end-to-end demo.
- `tests/c/` & `tests/python/` — Comprehensive CTest unit suites + pytest parity & static-header suites.
- `benchmarks/` — Execution-time & memory measurement harnesses.
- `docs/` & `reports/` — Technical specs, audit logs, project guide (`.md`/`.pdf`), and raw verification/benchmark logs.
- `research/mr_cascade/` — Isolated experimental cascade prototype, datasets, and reports.

### Verified Reproduction Commands (Windows PowerShell, from Repository Root)
```powershell
# 1. Install offline Python dev/transpiler dependencies
python -m pip install -r requirements-dev.txt

# 2. Configure and build C99 library, tests, demo, and benchmark tools
cmake -S . -B build
cmake --build build --config Release

# 3. Run C unit tests & M1 end-to-end demo (7/7)
ctest --test-dir build -C Release --output-on-failure

# 4. Run Python parity, transpiler, corruption & GCC static-header tests (33/33)
python -m pytest -v tests/python

# 5. Run isolated MR-Cascade research regression tests (7/7)
python -m pytest -v research/mr_cascade/tests

# 6. Run cross-algorithm host benchmarks & memory comparison
python benchmarks/execution_time/run_all_benchmarks.py
python benchmarks/memory_usage/measure_memory.py

# 7. Convert any supported Scikit-learn pickle model offline
python transpiler/unified_transpiler.py path/to/model.pkl output_dir my_model
```

---

## Chapter 15 — Final Project Status

| Area | Status | Notes |
| --- | --- | --- |
| **Core M1–M6 Algorithms** | **Complete** | Decision Tree, LinReg, LogReg, Linear SVM, Gaussian NB, Neural Network |
| **Unified Offline Transpiler** | **Complete** | Auto-detects 11 sklearn estimators, emits `.obcml v1/v2` + `*_model.h` + JSON |
| **C/Python Parity** | **Verified on host** | `33/33` pytest parity tests + `7/7` CTest suites passing |
| **Static-Header Parity** | **Verified on host** | M1 (`obcml_dt_demo`) + M2–M6 (`gcc -Werror` static compilation parity) |
| **Freestanding GCC Build** | **Verified on host** | `15,588 B .text`, `1,024 B .data`, `0 B .bss` (`0` warnings) |
| **MISRA C Analysis** | **Pending** | Plan prepared; formal checker scan not yet executed |
| **Ada83 Compiler Verification** | **Pending** | Package design drafted; Ada83 compilation not yet executed |
| **Target OBC Integration** | **Pending** | Awaiting target processor ISA, compiler, and memory specification |
| **Target WCET** | **Pending** | Host latencies cannot serve as target OBC execution bounds |
| **Flight Validation** | **Pending** | Hardware-in-the-loop and qualification tests required |

**Final Engineering Principle:** Completion of the core C99 inference library and offline transpiler establishes a verified software foundation, **not** flight readiness. Flight qualification begins only once target OBC hardware, formal MISRA C / Ada83 verification, and cycle-accurate target testing are completed.
