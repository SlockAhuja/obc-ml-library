# Mathematical Foundations

This document captures the mathematical formulations for the algorithms planned in `obc-ml-library`. Detailed numerical/implementation notes for each completed algorithm are maintained in `docs/algorithms/`.

---

## 1. Decision Tree Classifier (Milestone 1 — Implemented)

Given an input feature vector $\mathbf{x} = (x_0, x_1, \dots, x_{D-1}) \in \mathbb{R}^D$, a binary axis-aligned decision tree represents a recursive partition of $\mathbb{R}^D$ as a rooted directed acyclic graph (tree) $T = (V, E)$ with node set $V = \{0, 1, \dots, N-1\}$ and root $r = 0$.

Each node $v \in V$ is either:
- **Internal node:** parameterized by feature index $j_v \in \{0, \dots, D-1\}$, scalar threshold $\tau_v \in \mathbb{R}$, left child $l_v \in V$, and right child $r_v \in V$. The routing decision is:
  $$
  \text{next}(v, \mathbf{x}) =
  \begin{cases}
  l_v & \text{if } x_{j_v} \le \tau_v, \\
  r_v & \text{if } x_{j_v} > \tau_v.
  \end{cases}
  $$
- **Leaf node:** parameterized by predicted class label $\hat{y}_v \in \{0, \dots, C-1\}$.

Inference evaluates a deterministic path $v_0, v_1, \dots, v_k$ starting at $v_0 = r$ until reaching a leaf $v_k$, returning $\hat{y} = \hat{y}_{v_k}$.

### Numerical Precision Considerations
- Scikit-learn stores `tree_.threshold` as IEEE-754 `float64` while casting input features $\mathbf{x}$ to `float32` (`np.float32`) during `predict()`.
- Our embedded runtime uses explicit 32-bit IEEE-754 `float` (`obcml_real_t`) for both features and thresholds, halving node storage size.
- Non-finite inputs (`NaN`, `±Inf`) are explicitly rejected prior to traversal because IEEE-754 `NaN <= tau` evaluates to `false`, which would otherwise silently route corrupted sensor telemetry down the right branch.

---

## 2. Planned Formulations (Milestones 2–6)

- **Linear Regression (M2):** $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$
- **Logistic Regression (M3):** Binary $\sigma(\mathbf{w}^\top \mathbf{x} + b)$ or multi-class $\arg\max_c (\mathbf{w}_c^\top \mathbf{x} + b_c)$ (avoiding `exp()` during argmax inference when probabilities are not needed)
- **Gaussian Naive Bayes (M4):** $\hat{y} = \arg\max_c \left[ \log P(y=c) - \frac{1}{2} \sum_{j=0}^{D-1} \left( \log(2\pi \sigma_{c,j}^2) + \frac{(x_j - \mu_{c,j})^2}{\sigma_{c,j}^2} \right) \right]$ with precomputed constant terms offline
- **Linear SVM (M5):** Binary $\text{sign}(\mathbf{w}^\top \mathbf{x} + b)$ or One-vs-Rest / One-vs-One multi-class decision scores
- **Small Neural Network, 2–3 Layers (M6):** Sequential dense layers $\mathbf{h}^{(l)} = \phi^{(l)}(\mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)})$ using fixed static scratchping buffers (ping-pong activation arrays, no heap allocation).

