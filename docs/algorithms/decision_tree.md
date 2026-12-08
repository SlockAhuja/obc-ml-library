# Algorithm Dossier: Decision Tree Classifier (Milestone 1)

## 1. Mathematical Formulation

Given an input feature vector $\mathbf{x} = (x_0, \dots, x_{D-1}) \in \mathbb{R}^D$, a binary axis-aligned decision tree $T = (V, E)$ with node set $V = \{0, \dots, N-1\}$ and root $r = 0$ maps $\mathbf{x}$ to a discrete class $\hat{y} \in \{0, \dots, C-1\}$.

Each internal node $v \in V$ evaluates a single feature $j_v \in \{0, \dots, D-1\}$ against scalar threshold $\tau_v \in \mathbb{R}$:
$$
\text{next}(v, \mathbf{x}) =
\begin{cases}
l_v & \text{if } x_{j_v} \le \tau_v, \\
r_v & \text{if } x_{j_v} > \tau_v.
\end{cases}
$$
Traversal terminates at a leaf node $v_k$ and returns $\hat{y} = \hat{y}_{v_k}$.

---

## 2. Input / Output Specification

- **Inputs:**
  - `model`: Pointer to validated `obcml_dt_model_t`
  - `features`: Array of `num_features` finite IEEE-754 `float` values (`obcml_real_t`)
  - `num_features`: `uint32_t` matching `model->num_features`
- **Outputs:**
  - `out_class`: `int32_t` predicted class label in `[0, model->num_classes - 1]`
  - Return status `obcml_status_t`: `OBCML_OK` on success, or explicit negative error code (`OBCML_ERR_NULL_POINTER`, `OBCML_ERR_FEATURE_MISMATCH`, `OBCML_ERR_INVALID_INPUT`, `OBCML_ERR_INVALID_MODEL`, `OBCML_ERR_CYCLE_DETECTED`).

---

## 3. Model Representation

- **Node Record (`obcml_dt_node_t`, 16 bytes):**
  - `threshold` (`float`, 4 B)
  - `left_child` (`int32_t`, 4 B; `-1` for leaf)
  - `right_child` (`int32_t`, 4 B; `-1` for leaf)
  - `feature_index` (`int16_t`, 2 B; `-1` for leaf)
  - `class_label` (`int16_t`, 2 B; `-1` for internal node)
- **Wire Representation (`.obcml`):**
  - 32-byte `OBCML v1` header with IEEE 802.3 CRC-32 over payload
  - 16-byte Decision Tree sub-header (`num_nodes`, `max_depth`, `root_index`, `reserved`)
  - `16 * num_nodes` bytes of little-endian node records
- **ROM Representation (`*_model.h`):**
  - `static const obcml_dt_node_t` array + inline initializer `*_init()`.

### Exact `float64 -> float32` Threshold Conversion
Scikit-learn casts feature vectors `X` to `float32` while storing `tree_.threshold` as `float64`. In `transpiler/decision_tree_converter.py`, `float64_to_floor_float32()` converts each `float64` split threshold $\tau_{64}$ to the largest `float32` value $\tau_{32} \le \tau_{64}$, preserving exact inequality equivalence $x_{32} \le \tau_{32} \iff (\text{float64})x_{32} \le \tau_{64}$ for all finite `float32` inputs.

---

## 4. Implementation Explanation

Implemented in [decision_tree.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/decision_tree.c):
- **Validation (`obcml_dt_validate`):** Runs at load/init time; verifies non-null pointers, index ranges, leaf/internal node invariants, finite thresholds, and absence of direct self-loops.
- **Inference (`obcml_dt_predict`):** Validates inputs (`obcml_validate_features` rejects `NaN`/`Inf` before branching), then executes a bounded `for (step = 0U; step < model->num_nodes; ++step)` iterative walk from `root_index`, returning `OBCML_ERR_CYCLE_DETECTED` if no leaf is reached within `num_nodes` steps.

---

## 5. Complexity Analysis

- **Time Complexity (Inference):**
  - Average / Best / Worst Case: $\mathcal{O}(h)$ where $h \le \text{max\_depth}$ is the path length from root to leaf.
  - Bounded Worst-Case Step Guard: Loop executes at most $N = \text{num\_nodes}$ iterations even on unvalidated corrupted graphs.
  - Feature Validation Overhead: $\mathcal{O}(D)$ where $D = \text{num\_features}$ (single pass checking IEEE-754 exponent bits).
- **Space Complexity:**
  - Dynamic Heap: $\mathcal{O}(1)$ — zero heap allocations.
  - Static / Caller Buffer: $\mathcal{O}(N)$ (`16 * N` bytes for node table + `sizeof(obcml_dt_model_t)`).

---

## 6. Memory Analysis (Observed — Telemetry Model)

Model: `models/converted/telemetry_dt.obcml` ($D = 6$ features, $C = 4$ classes, $N = 7$ nodes, $\text{max\_depth} = 3$).

- **`.obcml` Binary File Size:** `160` bytes (`32 B` header + `16 B` sub-header + `112 B` node table) vs `1,814` bytes for Scikit-learn `pickle` (`11.34x` smaller).
- **Runtime Data Footprint:** `144` bytes on 64-bit Windows host (`32 B` `obcml_dt_model_t` + `112 B` node table); `136` bytes estimated for 32-bit target (`24 B` struct + `112 B` nodes).
- **Compiled Freestanding Object Sizes (`gcc 16.1.0 -ffreestanding -std=c99 -O2` on x86_64):**
  - `memory_utils.o`: `960 B` `.text`
  - `numeric_utils.o`: `316 B` `.text`
  - `model_loader.o`: `964 B` `.text`, `1024 B` `.data`
  - `decision_tree.o`: `1304 B` `.text`

---

## 7. Testing & Benchmark Results (Observed)

### Host Environment
- **OS:** Windows 11 (`AMD64`)
- **Compilers Verified:**
  - MSVC `19.51.36248.0` (Visual Studio 18 2026 generator, `Release`, `/W4 /WX`)
  - GCC `16.1.0` (`C:\msys64\ucrt64\bin\gcc.exe`, `-ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic`)
- **Python:** `3.12.10` (`scikit-learn 1.9.0`, `numpy 2.5.4`, `pytest 9.1.1`)

### Observed Results
- **C Unit & Boundary Tests (`obcml_dt_test.exe`):** `50` assertions run, `0` failed (both MSVC and GCC builds).
- **CTest (`ctest -C Release`):** `2 / 2` tests passed (`decision_tree_c_unit_tests`, `decision_tree_end_to_end_demo`).
- **Pytest (`tests/python/test_transpiler_and_c_parity.py`):** `8 / 8` tests passed, verifying `100%` agreement between Scikit-learn, Python `.obcml` evaluator, and compiled C runtime across depths `1, 3, 5, 8` plus ULP boundary probes.
- **End-to-End Demo (`obcml_dt_demo.exe`):** `400 / 400` test vectors matched Scikit-learn (`mismatches=0`) and `400 / 400` matched between `.obcml` binary load and static ROM header `telemetry_dt_model.h`.
- **Execution Time (`obcml_dt_bench.exe`, `25,000` passes × `400` samples = `10,000,000` inferences):**
  - Total elapsed time: `458.257 ms`
  - Average latency: `45.83 ns / inference`
  - Throughput: `21,821,835 inferences / sec`

---

## 8. Known Limitations

1. **Axis-Aligned Numeric Splits Only:** Supports numerical continuous features only; categorical string encoding must be performed offline prior to inference.
2. **Feature & Class Index Bounds:** `int16_t` encoding limits `num_features` and `num_classes` to `<= 32,767` and assumes contiguous integer class labels `0 .. num_classes - 1`.
3. **Single-Precision IEEE-754 Float (`float32`):** Requires target CPU/toolchain support for 32-bit IEEE-754 `float` (either hardware FPU or compiler soft-float library).
4. **Static Topology Inspection:** `obcml_dt_validate()` checks node bounds and direct self-loops at load time; multi-node cycles in manually crafted invalid trees are bounded at inference time via `OBCML_ERR_CYCLE_DETECTED` rather than rejected via DFS/visited bitset at load time (to avoid needing auxiliary visited memory proportional to `num_nodes`).
5. **Not Yet Certified:** Neither MISRA C static analysis nor Ada83 compilation nor target OBC hardware benchmarking has been performed yet.

