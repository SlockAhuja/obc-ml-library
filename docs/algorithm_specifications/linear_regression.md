# Linear Regression Specification (`OBCML_ALGO_LINEAR_REGRESSION = 2`)

## 1. Mathematical Formulation
Given weight vector $\mathbf{w} \in \mathbb{R}^D$, scalar bias $b \in \mathbb{R}$, and input vector $\mathbf{x} \in \mathbb{R}^D$:
$$\hat{y}(\mathbf{x}) = b + \sum_{j=0}^{D-1} w_j x_j$$
Accumulation in [linear_regression.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/linear_regression.c) uses double precision (`double acc`) internally before narrowing to `obcml_real_t` (`float`) to reduce catastrophic cancellation for high-$D$ dot products.

## 2. Supported Scikit-learn Configurations
- Estimators: `sklearn.linear_model.LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`.
- Single-target regression (`coef_.ndim == 1`, `num_features` in `[1, 32767]`).
- Multi-target regression (`coef_.ndim > 1`) is explicitly rejected at transpilation time.

## 3. C99 Inference Workflow & API
Header: [linear_regression.h](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/include/obcml/linear_regression.h)
- `obcml_linreg_validate(...)`, `obcml_linreg_init_static(...)`, `obcml_linreg_load_from_buffer(...)`, `obcml_linreg_predict(...)`, `obcml_linreg_memory_footprint(...)`.
- Binary payload (`OBCML v2`, `num_classes = 1`): `intercept` (float32, 4 B) followed by `weights[num_features]` (`4 * num_features` B).

## 4. Complexity & Memory Footprint
- **Time Complexity:** $O(D)$ multiply-accumulate operations ($D = \text{num\_features}$).
- **Space Complexity:** `sizeof(obcml_linreg_model_t) + num_features * sizeof(obcml_real_t)` bytes. Zero heap allocation; `O(1)` stack space.
- **Compiled Object Size (GCC `-ffreestanding -std=c99 -O2`):** `linear_regression.o` `.text = 1,060 B`, `.data = 0 B`, `.bss = 0 B`.

## 5. Observed Host Verification & Benchmark Evidence
- **C Unit Tests (`linear_regression_c_unit_tests`):** Passed via CTest.
- **Python vs C Parity:** Passed for `LinearRegression` and `Ridge`, plus multi-target rejection in [test_linear_regression_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_linear_regression_parity.py). Static header compilation + binary parity verified in [test_unified_transpiler.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_unified_transpiler.py).
- **Host Benchmark (`run_all_benchmarks.py`, $D=6$):** Binary `60 B`, Runtime `40 B`, max relative error vs sklearn `3.52e-6`, Windows host median latency `53.18 ns` (min `51.47 ns`, max `67.30 ns`). Host timing only.

## 6. Known Limitations
- Single scalar output only (`OBCML_LINREG_MAX_FEATURES = 32767`).
- Non-finite inputs (`NaN`, `Inf`) return `OBCML_ERR_INVALID_INPUT`.

