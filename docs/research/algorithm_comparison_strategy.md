# Algorithm Comparison Strategy — OBC-ML Library (RES-VSSC-2026-019)

**Methodology Principle:** Prediction correctness, numerical reliability, and generalization take strict priority over execution speed. Algorithms are compared strictly within their respective task family (**Classification** vs. **Regression**); regression metrics and classification metrics are never compared as interchangeable.

---

## 1. Task Taxonomy & Evaluation Discipline

| Task Family | Representative OBC Use Cases | Supported Algorithms | Primary Metrics |
|---|---|---|---|
| **Classification** (Discrete Mode / Fault / Anomaly) | Subsystem health state (`NOMINAL`, `THERMAL_WARNING`, `POWER_FAULT`, `ATTITUDE_ANOMALY`), fault isolation, mode transitions | Decision Tree (M1 baseline), Logistic Regression (M3), Gaussian Naive Bayes (M4), Linear SVM (M5), Small Neural Network (2–3 layers, M6) | Accuracy, Macro/Weighted F1, Precision, Recall, Confusion Matrix, ROC-AUC, PR-AUC, False-Negative Rate on critical fault classes |
| **Regression** (Continuous State Estimation) | Thermal drift estimation, battery SoC/voltage residual prediction, sensor bias compensation | Linear Regression (M2), Small Neural Network (2–3 layers, M6) | MAE, RMSE, $R^2$, Maximum Absolute Error ($\max |y - \hat{y}|$) |

---

## 2. Structural & Embedded Comparison Across All Six Algorithms

Let $D$ = `num_features`, $C$ = `num_classes`, $N$ = `num_nodes` (Decision Tree), and $L$ = `num_layers` with layer widths $d_0=D, d_1, \dots, d_L$ (Neural Network).

| Algorithm | Task | Decision Boundary / Model Form | Parameter Count | Inference Time Complexity | Scratch RAM Needed | Scaling / Normalization Sensitivity | Embedded & WCET Characteristics |
|---|---|---|---|---|---|---|---|
| **Decision Tree** *(M1 Baseline)* | Classification | Axis-aligned orthogonal partitions | $N$ nodes (`16 B/node`) | $\mathcal{O}(h)$, $h \le \text{max\_depth}$ (bounded by $N$) | $0$ bytes | Scale-invariant (monotonic transforms preserve splits) | Comparison-only (no `exp`/`sqrt`/MACs); trivial Ada83 mapping; can overfit without depth pruning |
| **Linear Regression** *(M2)* | Regression | Affine hyperplane $\mathbf{w}^\top\mathbf{x}+b$ | $D + 1$ scalars | $\mathcal{O}(D)$ MACs | $0$ bytes | Sensitive to feature scale if regularized; unscaled raw features change weight conditioning | Ultra-low latency, single dot product; fails on non-linear physical relationships |
| **Logistic Regression** *(M3)* | Classification | Linear hyperplane(s) + sigmoid / softmax | $C \cdot (D + 1)$ (or $D+1$ binary) | $\mathcal{O}(C \cdot D)$ MACs (+ optional `exp`) | $0$ bytes (or $C$ floats for probs) | **High** (requires offline standardization $\mu,\sigma$ folded or stored) | Argmax class inference avoids `exp()` completely; calibrated probabilities require safe `exp()` |
| **Gaussian Naive Bayes** *(M4)* | Classification | Quadratic diagonal Gaussian log-likelihood | $C + 2 C D$ (priors, means, inv-vars) | $\mathcal{O}(C \cdot D)$ | $0$ bytes | Moderate (variance floor `var_smoothing` required to avoid division by zero) | Offline precomputation of $\log P(y=c) - \frac{1}{2}\sum\log(2\pi\sigma^2)$ eliminates `log()`/`exp()`/`sqrt()` at runtime |
| **Linear SVM** *(M5)* | Classification | Maximum-margin linear hyperplane(s) | $C_{\text{cls}} \cdot (D + 1)$ | $\mathcal{O}(C_{\text{cls}} \cdot D)$ | $0$ bytes | **High** (feature scaling critical for margin geometry) | Pure linear MACs + argmax/sign; OvR ($C$ hyperplanes) simpler than OvO ($\frac{C(C-1)}{2}$) for embedded code |
| **Small Neural Network** *(M6, 2–3 layers)* | Classif. or Regress. | Composition of affine + non-linear activations ($\text{ReLU}/\tanh$) | $\sum_{l=1}^{L} (d_{l-1}+1)d_l$ | $\mathcal{O}(\sum_{l=1}^{L} d_{l-1} d_l)$ | $2 \cdot \max_l d_l$ floats (ping-pong buffers) | **High** (requires offline feature standardization) | Expressive non-linear boundaries; highest MAC/RAM demand; requires static ping-pong buffers & bounded activation ops |

---

## 3. Experimental Comparison Protocol

To ensure fair, apples-to-apples scientific comparison across stages:

1. **Classification Benchmark Suite:**
   - **Task C1 (Baseline — Locked Telemetry Dataset):** 6-feature, 4-class spacecraft health telemetry (`1,600` samples; M1 frozen baseline uses `train=1,200`, `test=400`; for M3–M6 model selection studies, a 3-way `train / val / locked test` split is enforced).
   - **Task C2 (Non-Linear / Correlated Stress Task):** Synthetic multi-class dataset with correlated/oblique boundaries where axis-aligned Decision Trees require deep trees while Linear/Logistic/SVM vs. 2–3 layer MLP expose accuracy-vs-footprint trade-offs.
   - **Task C3 (Imbalanced Safety-Critical Fault Task):** Class imbalance stressing **False-Negative Rate (FNR)** on fault classes alongside PR-AUC and ROC-AUC.
2. **Regression Benchmark Suite (M2 & M6):**
   - **Task R1 (Linear / Near-Linear Telemetry Estimation):** E.g., solar-array/thermal steady-state estimation where Linear Regression serves as the interpretable baseline.
   - **Task R2 (Non-Linear Regression Stress Task):** Curved sensor calibration / thermal coupling where Linear Regression underfits and 2–3 layer Neural Network demonstrates justified non-linear gain.

---

## 4. Baseline Protection Rule

Milestone 1 (`DecisionTreeClassifier`, `src/algorithms/decision_tree.c`, `transpiler/decision_tree_converter.py`) is treated as the **frozen reference baseline**. Any shared refactoring (e.g., unified preprocessing or OBCML v2 framing) must preserve 100% pass rate on all existing M1 CTest (`2/2`), C unit (`94/94` assertions), and pytest (`11/11`) regression checks.

