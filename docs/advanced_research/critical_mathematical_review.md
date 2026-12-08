# Critical Mathematical Review — `MR-Cascade`

**Scope:** Rigorous examination of the Stage-1 logit-margin inequality $p_{\max} \ge \frac{1}{1 + (C-1)e^{-m}}$, its exact algebraic meaning, hidden assumptions, and what it can and cannot guarantee for onboard safety.

---

## 1. Derivation and Exact Scope of the Softmax Margin Lower Bound

Let $\mathbf{z} = (z_0, \dots, z_{C-1}) \in \mathbb{R}^C$ be real-valued logits with top-1 index $\hat{y}_1 = \arg\max_c z_c$, maximum logit $z_{\max} = z_{\hat{y}_1}$, and runner-up logit $z_{\text{2nd}} = \max_{c \ne \hat{y}_1} z_c$. Define the margin $m = z_{\max} - z_{\text{2nd}} \ge 0$.

The standard softmax functional assigns:
$$
p_{\max}(\mathbf{z}) = \frac{e^{z_{\max}}}{\sum_{c=0}^{C-1} e^{z_c}} = \frac{1}{1 + \sum_{c \ne \hat{y}_1} e^{z_c - z_{\max}}}.
$$
Since $z_c \le z_{\text{2nd}}$ for every $c \ne \hat{y}_1$, we have $z_c - z_{\max} \le z_{\text{2nd}} - z_{\max} = -m$, and by monotonicity of $\exp(\cdot)$:
$$
\sum_{c \ne \hat{y}_1} e^{z_c - z_{\max}} \le (C - 1) e^{-m} \implies p_{\max}(\mathbf{z}) \ge \frac{1}{1 + (C - 1) e^{-m}}.
$$

### What This Inequality DOES Establish
1. **Exact Algebraic Bound Without `exp()`:** For any fixed logit vector $\mathbf{z}$, thresholding $m \ge \tau$ guarantees the internal softmax functional $p_{\max}(\mathbf{z})$ is at least $[1 + (C-1)e^{-\tau}]^{-1}$, avoiding runtime `exp()`/`log()` calls and overflow/underflow.
2. **Tightness:** Equality holds when all $C - 1$ non-winning logits tie at $z_{\text{2nd}}$; for $C = 2$, it is an exact identity $p_{\max} = (1 + e^{-m})^{-1}$.

### What This Inequality DOES NOT Establish (Critical Distinctions)
1. **Does NOT Equal True Posterior Confidence $\mathbb{P}(Y = \hat{y}_1 \mid \mathbf{x})$:**
   - The softmax output of an arbitrary linear or neural model is **uncalibrated** in general. Scaling all weights $(\tilde{\mathbf{W}}_1, \tilde{\mathbf{b}}_1)$ by any constant $\beta > 1$ multiplies $m(\mathbf{x})$ by $\beta$ without changing the decision boundary or true error rate—driving the bound arbitrarily close to $1$ even on wrong predictions!
2. **Does NOT Guarantee Classification Correctness:**
   - A linear Stage-1 model trained on a non-linearly separable problem (e.g., curved fault manifolds or XOR-like telemetry interactions) can assign arbitrarily large margin $m(\mathbf{x}) \gg 0$ to misclassified points far on the wrong side of a linear hyperplane!
3. **Does NOT Protect Against Model Misspecification or Covariate Shift:**
   - Extrapolating $\tilde{\mathbf{W}}_1 \mathbf{x} + \tilde{\mathbf{b}}_1$ far outside the training distribution increases $\|\mathbf{x}\|$, which linearly inflates $m(\mathbf{x}) \propto \|\mathbf{x}\|$ precisely where predictions are *least* reliable.
4. **Does NOT Account for Asymmetric Fault Cost or Class Imbalance:**
   - Uncalibrated logistic/SVM margins shift toward the majority (`NOMINAL`) class unless calibrated via per-class thresholds $\tau_c$ on a disjoint calibration set.

---

## 2. Identified Deficiencies in the Initial `MR-Cascade` Draft

| Gap ID | Deficiency in Initial Formulation | Required Mathematical Modification |
|---|---|---|
| `MREV-01` | Softmax lower bound risked being conflated with statistical confidence | Explicitly restrict $m(\mathbf{x})$ to an **uncalibrated ranking/routing score**; all probabilistic error guarantees must come exclusively from finite-sample empirical calibration (`statistical_calibration_design.md`). |
| `MREV-02` | Stage-1 folding $\tilde{W}_{1,c,j} = W_{1,c,j}/\sigma_j$ omits conditioning checks | Mandate condition-number / cancellation check comparing folded `float32` vs unfolded `float64` logits; fall back to explicit $(\mathbf{x}-\boldsymbol{\mu})\odot\mathbf{s}$ when folding introduces $> 10^{-5}$ relative drift. |
| `MREV-03` | `float32` Wilkinson bound $\gamma_D \|\mathbf{w}\|_1 \kappa$ ignored input perturbations near $\tau_c$ | Enforce calibration-to-runtime safety margin $\tau_c^{\text{C}} = \tau_c^{\text{cal}} + \epsilon_{\text{f32}}$ (or calibrate directly on simulated `float32` C-equivalent margins!). |
| `MREV-04` | Stage-2 calibration oracle check conflated agreement with Stage 2 vs. ground truth $Y$ | Define selective risk strictly against **ground-truth labels $Y$** (and Stage-2 disagreement separately as fidelity), never trusting Stage 2 blindly when Stage 2 itself errs. |
| `MREV-05` | Stage-1 choices fixed prematurely to linear logits only | Allow Stage-1 to be evaluated across Linear/Logistic, Gaussian NB, or shallow Decision Tree (though linear/NB provide continuous margins natively; DT needs leaf purity/margin). |

