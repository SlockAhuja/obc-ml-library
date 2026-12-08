# Logistic Regression Specification (`OBCML_ALGO_LOGISTIC_REGRESSION = 3`)

## 1. Mathematical Formulation
Let $D = \text{num\_features}$ and $C = \text{num\_classes} \ge 2$.
- **Binary case ($C = 2$):** A single weight row $\mathbf{w}_0 \in \mathbb{R}^D$ and bias $b_0 \in \mathbb{R}$ produce logit $z = b_0 + \mathbf{w}_0 \cdot \mathbf{x}$.
  - Predicted class: $\hat{y} = \mathbb{I}[z > 0]$.
  - Calibrated probabilities (`obcml_logreg_predict_proba`): $P(y=1|\mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}$, $P(y=0|\mathbf{x}) = 1 - \sigma(z)$, evaluated using freestanding `obcml_sigmoidf(z)`.
- **Multiclass case ($C \ge 3$):** $C$ weight rows produce logits $z_c = b_c + \mathbf{w}_c \cdot \mathbf{x}$.
  - Predicted class: $\hat{y} = \arg\max_c z_c$ (can bypass exponentials cleanly in `obcml_logreg_predict`).
  - Probabilities (`obcml_logreg_predict_proba`): max-shifted `obcml_softmax(logits, C, out_probs)`.

## 2. Supported Scikit-learn Configurations
- Estimator: `sklearn.linear_model.LogisticRegression` (binary `coef_.shape == (1, D)` and multinomial/OvR `coef_.shape == (C, D)`).
- Bounds: `num_features` in `[1, 32767]`, `num_classes` in `[2, 256]`, contiguous integer labels `[0..C-1]`.

## 3. C99 Inference Workflow & API
Header: [logistic_regression.h](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/include/obcml/logistic_regression.h)
Implementation: [logistic_regression.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/logistic_regression.c)
- `obcml_logreg_validate(...)`, `obcml_logreg_init_static(...)`, `obcml_logreg_load_from_buffer(...)`, `obcml_logreg_predict(...)`, `obcml_logreg_predict_proba(...)`, `obcml_logreg_memory_footprint(...)`.
- Binary payload (`OBCML v2`): `biases[rows]` followed by row-major `weights[rows * num_features]`, where `rows = (num_classes == 2) ? 1 : num_classes`.
- Zero `<math.h>` dependency: `obcml_sigmoidf` and `obcml_softmax` are implemented via polynomial/range-reduction IEEE-754 `obcml_expf` in `numeric_utils.c`.

## 4. Complexity & Memory Footprint
- **Time Complexity:** $O(D)$ for binary, $O(C \cdot D)$ for $C \ge 3$. `predict_proba` adds $O(C)$ `expf` evaluations.
- **Space Complexity:** `sizeof(obcml_logreg_model_t) + rows * (D + 1) * 4` bytes. Zero heap allocation; logit stack buffer bounded by `OBCML_LOGREG_MAX_CLASSES = 256`.
- **Compiled Object Size (GCC `-ffreestanding -std=c99 -O2`):** `logistic_regression.o` `.text = 2,600 B`, `.data = 0 B`, `.bss = 0 B`.

## 5. Observed Host Verification & Benchmark Evidence
- **C Unit Tests (`logistic_regression_c_unit_tests`):** Passed via CTest.
- **Python vs C Parity:** Passed for `C = 2, 3, 5` (including class prediction and probability parity) in [test_logistic_regression_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_logistic_regression_parity.py). Static header compilation + binary parity verified in `test_unified_transpiler.py`.
- **Host Benchmark (`run_all_benchmarks.py`, $D=6, C=4$):** Binary `144 B`, Runtime `136 B`, C vs Python agreement `1.0`, Windows host median latency `81.81 ns` (min `81.08 ns`, max `83.12 ns`). Host timing only.

## 6. Known Limitations
- Linear decision boundaries only.
- Float32 probability differences near decision margins can be $O(10^{-7})$–$O(10^{-5})$ relative to Python float64.

