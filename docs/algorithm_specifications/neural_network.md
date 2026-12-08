# Small Neural Network (MLP) Specification (`OBCML_ALGO_NEURAL_NETWORK = 6`)

## 1. Mathematical Formulation
An $L$-layer dense feedforward network ($1 \le L \le 4$) computes layer-by-layer affine maps with element-wise activations:
$$\mathbf{h}^{(0)} = \mathbf{x}, \qquad \mathbf{h}^{(l)} = \phi_l\left(W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right), \quad l = 1, \dots, L$$
Supported activations (`obcml_activation_t`): `OBCML_ACT_LINEAR (0)`, `OBCML_ACT_RELU (1)`, `OBCML_ACT_TANH (2)`, `OBCML_ACT_SIGMOID (3)`, `OBCML_ACT_SOFTMAX (4)` (evaluated via freestanding `obcml_tanhf`, `obcml_sigmoidf`, and max-shifted `obcml_softmax` without `<math.h>`).
- **Binary Classification (`MLPClassifier`, $C=2$):** Single output unit (`out_dim = 1`) with `SIGMOID` output (`y_hat = (out[0] > 0.5f) ? 1 : 0`).
- **Multiclass Classification (`MLPClassifier`, $C \ge 3$):** `out_dim = C` with `SOFTMAX` output (`y_hat = argmax out[0..C-1]`).
- **Regression (`MLPRegressor`):** Single output unit (`task_kind = 1`, `out_dim = 1`, `LINEAR` output).

## 2. Supported Scikit-learn Configurations
- Estimators: `sklearn.neural_network.MLPClassifier`, `sklearn.neural_network.MLPRegressor`.
- Hidden activations: `'identity'`, `'relu'`, `'tanh'`, `'logistic'`.
- Topology constraints: $1 \le L \le 4$ weight layers (up to 3 hidden layers + 1 output layer), max width $256$ per layer (`OBCML_NN_MAX_LAYERS = 4`, `OBCML_NN_MAX_WIDTH = 256`, `OBCML_NN_MAX_FEATURES = 256`). Larger architectures are explicitly rejected.

## 3. C99 Inference Workflow & API
Header: [neural_network.h](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/include/obcml/neural_network.h)
Implementation: [neural_network.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/neural_network.c)
- Ping-pong caller-owned scratch buffers (`scratch_a`, `scratch_b`, capacity `>= max(in_dim, out_dim)`) eliminate all dynamic allocation (`*_model.h` defines `<PREFIX>_SCRATCH_CAP`).
- `obcml_nn_validate(...)`, `obcml_nn_init_static(...)`, `obcml_nn_load_from_buffer(...)`, `obcml_nn_forward(...)`, `obcml_nn_predict(...)`, `obcml_nn_predict_regress(...)`, `obcml_nn_mac_count(...)`, `obcml_nn_memory_footprint(...)`.
- Binary payload (`OBCML v2`): `num_layers` (u32), `task_kind` (u32), `layers[L]` descriptors (`in_dim, out_dim, act, reserved` = 16 B each), followed sequentially per layer by `biases[out_dim]` and row-major `weights[out_dim * in_dim]`.

## 4. Complexity & Memory Footprint
- **Time Complexity:** $\sum_{l=1}^L \text{in}_l \cdot \text{out}_l$ MACs (`obcml_nn_mac_count`) plus $\sum_{l=1}^L \text{out}_l$ activation evaluations.
- **Space Complexity:** Persistent parameters = `4 * sum(out_l * (in_l + 1))` B + layer structs; deterministic caller scratch = `2 * max_width * 4` B (`<= 2,048 B` worst-case at max width 256).
- **Compiled Object Size (GCC `-ffreestanding -std=c99 -O2`):** `neural_network.o` `.text = 3,156 B`, `.data = 0 B`, `.bss = 0 B`.

## 5. Observed Host Verification & Benchmark Evidence
- **C Unit Tests (`neural_network_c_unit_tests`):** Passed via CTest (2–3 layer ReLU/Tanh/Sigmoid/Softmax + Regressor + caller scratch bounds checks).
- **Python vs C Parity:** Passed for binary & 3–4 class MLPs (`relu`, `tanh`, `logistic`), `MLPRegressor`, and too-deep (>4 layers) rejection in [test_neural_network_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_neural_network_parity.py). Static header compilation + binary parity verified in `test_unified_transpiler.py`.
- **Host Benchmark (`run_all_benchmarks.py`, 6->16->8->4 MLP):** Binary `1,224 B`, Runtime `1,256 B`, C vs Python agreement `1.0`, Windows host median latency `459.59 ns` (min `455.48 ns`, max `463.51 ns`). Host timing only.

## 6. Known Limitations
- Only dense feedforward MLPs up to 4 layers and width 256 (per project target of 2–3 layer small neural networks).
- Freestanding `obcml_tanhf` / `obcml_sigmoidf` are polynomial-range-reduced `float32` approximations; probabilities may differ by $O(10^{-6})$–$O(10^{-5})$ from CPython `libm` float64.

