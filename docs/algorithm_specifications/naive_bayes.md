# Gaussian Naive Bayes Specification (`OBCML_ALGO_NAIVE_BAYES = 4`)

## 1. Mathematical Formulation
For class $c \in \{0,\dots,C-1\}$ with prior $P(y=c)$, feature means $\mu_{c,j}$, and feature variances $\sigma^2_{c,j} > 0$, the unnormalized log-posterior is:
$$\ell_c(\mathbf{x}) = \underbrace{\left[\ln P(y=c) - \frac{1}{2}\sum_{j=0}^{D-1} \ln(2\pi \sigma^2_{c,j})\right]}_{\text{class\_log\_constant}_c} - \frac{1}{2}\sum_{j=0}^{D-1} \text{inv\_var}_{c,j} (x_j - \mu_{c,j})^2$$
where $\text{class\_log\_constant}_c$ and $\text{inv\_var}_{c,j} = 1 / \sigma^2_{c,j}$ are precomputed offline during transpilation, eliminating all runtime divisions and logarithms!
- Prediction (`obcml_nb_predict`): $\hat{y} = \arg\max_c \ell_c(\mathbf{x})$.
- Probabilities (`obcml_nb_predict_proba`): max-shifted `obcml_softmax(scores, C, out_probs)`.

## 2. Supported Scikit-learn Configurations
- Estimator: `sklearn.naive_bayes.GaussianNB`.
- Constant features / zero variance handled by scikit-learn `var_smoothing` and validated strictly $> 0.0\text{f}$ (`inv_variances > 0.0f` and finite at both transpilation and C load time).
- Bounds: `num_features` in `[1, 32767]`, `num_classes` in `[2, 256]`, contiguous integer labels `[0..C-1]`.

## 3. C99 Inference Workflow & API
Header: [naive_bayes.h](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/include/obcml/naive_bayes.h)
Implementation: [naive_bayes.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/naive_bayes.c)
- `obcml_nb_validate(...)`, `obcml_nb_init_static(...)`, `obcml_nb_load_from_buffer(...)`, `obcml_nb_predict(...)`, `obcml_nb_predict_proba(...)`, `obcml_nb_memory_footprint(...)`.
- Binary payload (`OBCML v2`): `class_log_constants[C]` + `means[C*D]` + `inv_variances[C*D]` (all IEEE-754 float32).

## 4. Complexity & Memory Footprint
- **Time Complexity:** $O(C \cdot D)$ multiplications/subtractions for `predict`; `predict_proba` adds $O(C)$ `expf` evaluations.
- **Space Complexity:** `sizeof(obcml_nb_model_t) + C * (1 + 2 * D) * 4` bytes. Zero heap allocation.
- **Compiled Object Size (GCC `-ffreestanding -std=c99 -O2`):** `naive_bayes.o` `.text = 1,788 B`, `.data = 0 B`, `.bss = 0 B`.

## 5. Observed Host Verification & Benchmark Evidence
- **C Unit Tests (`naive_bayes_c_unit_tests`):** Passed via CTest.
- **Python vs C Parity:** Passed for `C = 2, 4` and constant-feature zero-variance safeguards in [test_naive_bayes_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_naive_bayes_parity.py). Static header compilation + binary parity verified in `test_unified_transpiler.py`.
- **Host Benchmark (`run_all_benchmarks.py`, $D=6, C=4$):** Binary `240 B`, Runtime `240 B`, C vs Python agreement `1.0`, Windows host median latency `95.29 ns` (min `92.53 ns`, max `107.48 ns`). Host timing only.

## 6. Known Limitations
- Conditional independence assumption between features given class.
- Only `GaussianNB` is currently implemented (categorical/multinomial Naive Bayes excluded from current scope).

