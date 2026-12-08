# Linear SVM Specification (`OBCML_ALGO_LINEAR_SVM = 5`)

## 1. Mathematical Formulation
Given weight matrix $W \in \mathbb{R}^{R \times D}$ and bias vector $\mathbf{b} \in \mathbb{R}^R$ with $R = 1$ (if $C = 2$) or $R = C$ (if $C \ge 3$, One-vs-Rest):
$$s_r(\mathbf{x}) = b_r + \sum_{j=0}^{D-1} W_{r,j} x_j$$
- Binary ($C = 2$): $\hat{y} = \mathbb{I}[s_0(\mathbf{x}) > 0]$.
- Multiclass OvR ($C \ge 3$): $\hat{y} = \arg\max_{r \in \{0,\dots,C-1\}} s_r(\mathbf{x})$.

## 2. Supported Scikit-learn Configurations
- Estimators: `sklearn.svm.LinearSVC` (binary and OvR multiclass) and binary `sklearn.svm.SVC(kernel='linear')` (`decision_function_shape` / binary linear hyperplane extracted from dual coefficients).
- Multiclass `SVC(kernel='linear')` (which uses pairwise One-vs-One) and non-linear kernels (`rbf`, `poly`, `sigmoid`) are explicitly rejected at transpilation time.
- Bounds: `num_features` in `[1, 32767]`, `num_classes` in `[2, 256]`, contiguous labels `[0..C-1]`.

## 3. C99 Inference Workflow & API
Header: [linear_svm.h](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/include/obcml/linear_svm.h)
Implementation: [linear_svm.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/linear_svm.c)
- `obcml_lsvm_validate(...)`, `obcml_lsvm_init_static(...)`, `obcml_lsvm_load_from_buffer(...)`, `obcml_lsvm_decision_function(...)`, `obcml_lsvm_predict(...)`, `obcml_lsvm_memory_footprint(...)`.
- Binary payload (`OBCML v2`): `biases[rows]` followed by row-major `weights[rows * num_features]`.

## 4. Complexity & Memory Footprint
- **Time Complexity:** $O(D)$ for binary, $O(C \cdot D)$ for $C \ge 3$ (integer/float MAC only — zero transcendentals).
- **Space Complexity:** `sizeof(obcml_lsvm_model_t) + rows * (D + 1) * 4` bytes. Zero heap allocation.
- **Compiled Object Size (GCC `-ffreestanding -std=c99 -O2`):** `linear_svm.o` `.text = 1,544 B`, `.data = 0 B`, `.bss = 0 B`.

## 5. Observed Host Verification & Benchmark Evidence
- **C Unit Tests (`linear_svm_c_unit_tests`):** Passed via CTest.
- **Python vs C Parity:** Passed for binary `LinearSVC`, binary `SVC(kernel='linear')`, 4-class `LinearSVC`, and multiclass `SVC` OvO rejection in [test_linear_svm_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_linear_svm_parity.py). Static header compilation + binary parity verified in `test_unified_transpiler.py`.
- **Host Benchmark (`run_all_benchmarks.py`, $D=6, C=4$):** Binary `144 B`, Runtime `136 B`, C vs Python agreement `1.0`, Windows host median latency `84.60 ns` (min `81.23 ns`, max `97.73 ns`). Host timing only.

## 6. Known Limitations
- Outputs raw decision margins (or class argmax), not calibrated probabilities.
- Multiclass One-vs-One `SVC` and kernelized SVMs require an extension if needed later.

