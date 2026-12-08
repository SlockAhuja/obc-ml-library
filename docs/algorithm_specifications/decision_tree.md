# Decision Tree Specification (`OBCML_ALGO_DECISION_TREE = 1`)

## 1. Mathematical Formulation
A Decision Tree Classifier partitions the input feature space $\mathbb{R}^D$ through axis-aligned binary threshold comparisons along a path from the root node ($i = 0$) to a leaf node:
- Internal node ($f_i \ge 0$):
  $$\text{next}(i, \mathbf{x}) = \begin{cases} L_i & \text{if } x_{f_i} \le \theta_i \\ R_i & \text{otherwise} \end{cases}$$
- Leaf node ($f_i = -1$, $L_i = -1$, $R_i = -1$): returns class index $\hat{y} = c_i \in \{0, \dots, C-1\}$.

## 2. Supported Scikit-learn Configurations
- Estimator: `sklearn.tree.DecisionTreeClassifier`
- Class labels: contiguous integers $[0, 1, \dots, C-1]$.
- Non-finite split thresholds, empty node tables, or corrupted node indices are rejected during conversion and runtime validation (`obcml_dt_validate`).

## 3. C99 Inference Workflow & API
Header: [decision_tree.h](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/include/obcml/decision_tree.h)
Implementation: [decision_tree.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/decision_tree.c)
- Iterative traversal (`for (steps = 0U; steps <= model->max_depth; ++steps)`) — zero recursion, bounded loop count.
- `obcml_dt_init_static(...)`, `obcml_dt_load_from_buffer(...)`, `obcml_dt_validate(...)`, `obcml_dt_predict(...)`, `obcml_dt_memory_footprint(...)`.
- Preserves Milestone 1 `OBCML v1` container format by default (`format_version = 1`).

## 4. Complexity & Memory Footprint
- **Time Complexity:** $O(d_{\max})$ comparisons worst-case ($d_{\max} = \text{max\_depth}$).
- **Space Complexity:** `sizeof(obcml_dt_model_t) + num_nodes * 16` bytes (`obcml_dt_node_t` is 16 bytes on wire and in memory). Zero heap allocation; `O(1)` stack depth.
- **Compiled Object Size (GCC `-ffreestanding -std=c99 -O2`):** `decision_tree.o` `.text = 1,304 B`, `.data = 0 B`, `.bss = 0 B`.

## 5. Observed Host Verification & Benchmark Evidence
- **C Unit Tests (`decision_tree_c_unit_tests` + `decision_tree_end_to_end_demo`):** Passed via CTest.
- **Python vs C Parity:** Verified in [test_transpiler_and_c_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_transpiler_and_c_parity.py) (including boundary probes, depth-0 constant trees, extreme values, and `telemetry_dt`).
- **Host Benchmark (`run_all_benchmarks.py`, 4-class telemetry-style synthetic split, `max_depth=5`, 63 nodes):** Binary `1,056 B`, Runtime `1,040 B`, Windows host median latency `48.43 ns` (min `47.63 ns`, max `54.19 ns`). Host timing only; not valid for target OBC hardware.

## 6. Known Limitations
- Axis-aligned splits only; classification only (`DecisionTreeRegressor` not yet added).
- Contiguous class labels `[0..C-1]` required.
- Threshold `float64` -> `float32` truncation uses conservative float32 floor handling to preserve `<=` split semantics.

