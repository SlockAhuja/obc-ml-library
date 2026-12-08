# Mathematical Formulation — Margin-and-Risk-Calibrated Two-Stage Hybrid Cascade (`MR-Cascade`)

**Selected Candidate:** Hypothesis H1 (`MR-Cascade`)  
**Target Implementation Standard:** Freestanding C99 (`float32` / `obcml_real_t`), structured for future MISRA C & Ada83 adaptation.  
**Note:** Target OBC processor/ISA is **not assumed**; complexity and memory are parameterized analytically.

---

## 1. Formal Problem Definition

Let $\mathcal{X} \subset \mathbb{R}^D$ denote the finite $D$-dimensional telemetry feature space and $\mathcal{Y} = \{0, 1, \dots, C-1\}$ denote $C \ge 2$ discrete health/mode classes, partitioned into:
- **Nominal / Benign Class(es)** $\mathcal{Y}_{\text{nom}}$ (e.g., `0 = NOMINAL`)
- **Safety-Critical Fault Classes** $\mathcal{Y}_{\text{crit}} = \mathcal{Y} \setminus \mathcal{Y}_{\text{nom}}$

Given an asymmetric loss matrix $L(y, \hat{y}) \ge 0$ (where missing a critical fault $y \in \mathcal{Y}_{\text{crit}}, \hat{y} \in \mathcal{Y}_{\text{nom}}$ incurs penalty $L_{\text{FN}} \gg L_{\text{FP}}$), our objective is to construct a two-stage predictor $F(\mathbf{x})$ that minimizes expected onboard computation cost $\mathbb{E}[\mathcal{C}(\mathbf{x})]$ subject to:
1. Bounded worst-case execution cost $\max_{\mathbf{x}} \mathcal{C}(\mathbf{x}) \le C_{\text{WCET}}$,
2. Selective critical-error parity: Stage-1 early exits must not violate a calibrated risk tolerance $\alpha_c$ relative to the Stage-2 oracle on validation/calibration data.

---

## 2. Mathematical Notation & Model Components

### 2.1 Offline Standardization Folding (Conditioned Linear Stage 1)
To avoid runtime scaling division while keeping inputs well-conditioned, let $(\mu_j, \sigma_j)$ be the training-split mean and clamped standard deviation ($\sigma_j \ge \epsilon_\sigma > 0$) of feature $j$. Let $\tilde{x}_j = (x_j - \mu_j) / \sigma_j$.

For Stage-1 linear logits $\mathbf{z}^{(1)} = \mathbf{W}_1 \tilde{\mathbf{x}} + \mathbf{b}_1$, fold $(\boldsymbol{\mu}, \boldsymbol{\sigma})$ offline:
$$
\tilde{W}_{1,c,j} = \frac{W_{1,c,j}}{\sigma_j}, \qquad \tilde{b}_{1,c} = b_{1,c} - \sum_{j=0}^{D-1} \frac{W_{1,c,j} \mu_j}{\sigma_j}.
$$
Then $\mathbf{z}^{(1)}(\mathbf{x}) = \tilde{\mathbf{W}}_1 \mathbf{x} + \tilde{\mathbf{b}}_1$ is exact up to `float32` rounding (verified against unfolded `float64` reference; if condition check fails due to extreme $\mu_j / \sigma_j$ cancellation, explicit runtime scaling $\tilde{x}_j = (x_j - \mu_j)\cdot s_j$ with $s_j = 1/\sigma_j$ is retained!).

### 2.2 Stage-1 Predictor, Margin & In-Distribution Envelope
Given finite input $\mathbf{x} \in \mathbb{R}^D$:
1. **Stage-1 Logits:**
   $$z^{(1)}_c(\mathbf{x}) = \tilde{b}_{1,c} + \sum_{j=0}^{D-1} \tilde{W}_{1,c,j} x_j, \qquad c \in \{0, \dots, C-1\}.$$
2. **Stage-1 Top-2 Scores & Margin:** Let
   $$\hat{y}_1 = \arg\max_{c} z^{(1)}_c(\mathbf{x}), \qquad z_{\max}^{(1)} = z^{(1)}_{\hat{y}_1}, \qquad z_{\text{2nd}}^{(1)} = \max_{c \ne \hat{y}_1} z^{(1)}_c.$$
   The **logit margin** (eliminating `exp()` and `log()` completely) is:
   $$m(\mathbf{x}) = z_{\max}^{(1)} - z_{\text{2nd}}^{(1)} \ge 0.$$
   *(Algebraic Note: This inequality establishes an exact lower bound on the uncalibrated softmax functional $p_{\max}(\mathbf{z}) \ge [1 + (C-1)e^{-m(\mathbf{x})}]^{-1}$ without calling `exp()`. As shown in `critical_mathematical_review.md`, it does **not** establish calibrated posterior probability $\mathbb{P}(Y=\hat{y}_1\mid\mathbf{x})$ or classification correctness; statistical risk bounds rely solely on `statistical_calibration_design.md`.)*
3. **Physical Range + Statistical OOD Gate (Refined):** To prevent high-margin extrapolation on corrupted or out-of-distribution inputs without hypercube corner bloat (`ood_detection_comparison.md`), combine a physical sensor-range check with a standardized distance check over scaled features $\tilde{\mathbf{x}}$:
   $$
   E_{\text{phys}}(\mathbf{x}) = \prod_{j=0}^{D-1} \mathbb{I}\!\left(l_{\text{phys},j} \le x_j \le u_{\text{phys},j}\right), \qquad d_{\text{OOD}}(\mathbf{x}) = \sum_{j=0}^{D-1} \tilde{x}_j^2 \le \tau_{\text{OOD}},
   $$
   *(with per-class diagonal Mahalanobis and low-rank PCA residual evaluated as explicit ablations in `ablation_study_plan.md`)*. Any sample failing $E_{\text{phys}}(\mathbf{x}) = 1$ or $d_{\text{OOD}}(\mathbf{x}) \le \tau_{\text{OOD}}$ is **forced to Stage 2** with an `OBCML_ROUTE_OOD_ESCALATED` telemetry flag.

### 2.3 Per-Class Asymmetric Risk-Calibrated Exit Gate
Let $\boldsymbol{\tau} = (\tau_0, \tau_1, \dots, \tau_{C-1}) \in (\mathbb{R}_{\ge 0} \cup \{+\infty\})^C$ be per-class exit thresholds (encoded in `float32` with sentinel `< 0.0f` or `+FLT_MAX` disabling early exit for class $c$).
$$
g(\mathbf{x}) =
\begin{cases}
1 \text{ (Exit at Stage 1)} & \text{if } E(\mathbf{x}) = 1 \text{ and } m(\mathbf{x}) \ge \tau_{\hat{y}_1}, \\
0 \text{ (Escalate to Stage 2)} & \text{otherwise.}
\end{cases}
$$

### 2.4 Stage-2 Compact Neural Network Refiner
If $g(\mathbf{x}) = 0$, evaluate an $L$-layer ($L \in \{2, 3\}$) dense network with ReLU hidden activations (avoiding transcendental `tanh`/`sigmoid` in the baseline variant):
$$\mathbf{h}^{(0)} = (\mathbf{x} - \boldsymbol{\mu}) \odot \mathbf{s}, \qquad \mathbf{h}^{(l)} = \text{ReLU}\!\left(\mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right) \quad (l = 1, \dots, L-1),$$
$$\mathbf{z}^{(2)} = \mathbf{W}^{(L)} \mathbf{h}^{(L-1)} + \mathbf{b}^{(L)}, \qquad \hat{y}_2 = \arg\max_{c} z^{(2)}_c.$$

---

## 3. Offline Calibration Objective (Fixed-Sequence Clopper–Pearson Risk Control)

Let $\mathcal{D}_{\text{cal}} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n_{\text{cal}}}$ be the **held-out calibration split** (strictly disjoint from training and locked holdout test sets). See [statistical_calibration_design.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/statistical_calibration_design.md) for full derivations.

For each class $c \in \mathcal{Y}$ and candidate threshold $\tau$ in a pre-specified descending quantile grid $\tau^{(1)} > \dots > \tau^{(G)}$, let $n_c(\tau)$ be the number of calibration samples satisfying $\hat{y}_1(\mathbf{x}_i) = c$, $E_{\text{phys}}(\mathbf{x}_i) = 1$, $d_{\text{OOD}}(\mathbf{x}_i) \le \tau_{\text{OOD}}$, and $m_{\text{f32}}(\mathbf{x}_i) \ge \tau$, and let $k_c(\tau)$ be the count of those samples with $y_i \ne c$.

Using the exact **Clopper–Pearson** one-sided upper confidence limit $U_{\text{CP}}(k_c, n_c; \delta/C)$ at per-class level $\delta/C$ (fixed-sequence testing controlling global FWER $\le \delta$ across all $C$ classes) and minimum sample requirement $n_{\min} \ge \lceil \ln(\delta/C) / \ln(1 - \alpha_c) \rceil$:
- Walk downward $j = 1, 2, \dots, G$ until the **first** threshold failing $n_c(\tau^{(j)}) \ge n_{\min}$ OR $U_{\text{CP}} \le \alpha_c$.
- Select $\tau_c^* = \tau^{(j-1)} + \epsilon_{\text{f32}}$ (or sentinel `-1.0f` / $+\infty$ disabling Stage-1 exit for class $c$ if $j=1$ fails or for critical fault classes $\mathcal{Y}_{\text{crit}}$).

---

## 4. Onboard Inference Pseudocode (C99 / MISRA / Ada83 Ready)

```text
FUNCTION obcml_mrcascade_predict(model, x[0..D-1], scratch_a, scratch_b, out_class, out_stage, out_route):
    ASSERT model != NULL, x != NULL, out_class != NULL
    ASSERT num_features == model.D
    IF NOT all_finite(x, D):
        IF out_route != NULL: *out_route <- ROUTE_REJECTED
        RETURN ERR_INVALID_INPUT

    // 1. Physical range sanity guard, standardization, and L2^2 OOD distance
    phys_ok <- 1
    d_ood <- 0.0f
    FOR j = 0 TO D - 1:
        IF x[j] < model.phys_min[j] OR x[j] > model.phys_max[j]:
            phys_ok <- 0
        z_j <- (x[j] - model.mean[j]) * model.inv_std[j]
        IF NOT is_finite(z_j):
            IF out_route != NULL: *out_route <- ROUTE_OVERFLOW
            RETURN ERR_INVALID_INPUT
        scratch_a[j] <- z_j
        d_ood <- d_ood + z_j * z_j

    ood_ok <- (phys_ok == 1 AND is_finite(d_ood) AND d_ood <= model.tau_ood) ? 1 : 0

    // 2. Stage-1 linear logits and top-2 margin (no exp() or log())
    best_c <- 0
    best_z <- model.s1_bias[0] + dot(model.s1_weights[0], scratch_a, D)
    IF NOT is_finite(best_z):
        IF out_route != NULL: *out_route <- ROUTE_OVERFLOW
        RETURN ERR_INVALID_INPUT
    second_z <- 0.0f
    has_second <- 0
    FOR c = 1 TO C - 1:
        acc <- model.s1_bias[c] + dot(model.s1_weights[c], scratch_a, D)
        IF NOT is_finite(acc):
            IF out_route != NULL: *out_route <- ROUTE_OVERFLOW
            RETURN ERR_INVALID_INPUT
        IF acc > best_z:
            second_z <- best_z
            best_z <- acc
            best_c <- c
            has_second <- 1
        ELSE IF has_second == 0 OR acc > second_z:
            second_z <- acc
            has_second <- 1

    margin <- best_z - second_z
    IF NOT is_finite(margin):
        IF out_route != NULL: *out_route <- ROUTE_OVERFLOW
        RETURN ERR_INVALID_INPUT
    tau <- model.exit_thresh[best_c]

    // 3. Risk Gate + OOD Gate (tau < 0 or !is_finite(tau) disables Stage-1 exit for class best_c)
    IF ood_ok == 1 AND is_finite(tau) AND tau >= 0.0f AND margin >= tau:
        *out_class <- best_c
        IF out_stage != NULL: *out_stage <- 1
        IF out_route != NULL: *out_route <- ROUTE_FAST_EXIT
        RETURN OK

    // 4. Stage-2 dense layers (reusing static ping-pong scratch_a / scratch_b)
    cur_in <- scratch_a
    cur_out <- scratch_b
    FOR l = 0 TO model.num_layers - 1:
        in_dim <- model.layers[l].in_dim
        out_dim <- model.layers[l].out_dim
        FOR o = 0 TO out_dim - 1:
            acc <- model.layers[l].bias[o]
            FOR i = 0 TO in_dim - 1:
                acc <- acc + model.layers[l].weights[o * in_dim + i] * cur_in[i]
            IF NOT is_finite(acc):
                IF out_route != NULL: *out_route <- ROUTE_OVERFLOW
                RETURN ERR_INVALID_INPUT
            IF model.layers[l].activation == RELU AND acc < 0.0f:
                acc <- 0.0f
            cur_out[o] <- acc
        swap(cur_in, cur_out)

    *out_class <- argmax(cur_in, C)
    IF out_stage != NULL: *out_stage <- 2
    IF out_route != NULL:
        *out_route <- (ood_ok == 0) ? ROUTE_OOD_ESCALATED : ROUTE_LOW_MARGIN
    RETURN OK
```

---

## 5. Complexity, WCET, and Numerical Error Bounds

### 5.1 Computational Complexity & Analytical Upper Bound (Not a Verified WCET)
- **Stage-1 + OOD MACs:** $(C + 2)D$ multiply-adds + range/margin comparisons.
- **Stage-2 MACs:** $\sum_{l=1}^{L} d_{l-1} d_l$ multiply-adds (with $d_0 = D, d_L = C$).
- **Expected Cost:** $\mathbb{E}[\text{MACs}] = (C + 2)D + (1 - p_{\text{exit}}) \sum_{l=1}^{L} d_{l-1} d_l$, where $p_{\text{exit}} = \mathbb{P}(S_1(\mathbf{X}) = 1)$.
- **Analytical Operation Bound (NOT Verified WCET):** Worst-case path executes validation, scaling, OOD check, Stage 1, gating, and Stage 2. As detailed in [wcet_and_memory_analysis.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/wcet_and_memory_analysis.md), converting operation counts into a verified WCET requires confirmed target OBC ISA, FPU/soft-float cycle timings, memory wait-states, cache/branch state, and static WCET/board measurement.

### 5.2 Memory Complexity
- **Parameter Storage (ROM / `.obcml`):** $4 \cdot [2 D + C(D + 2) + \sum_{l=1}^{L}(d_{l-1} + 1) d_l]$ bytes (plus envelope bounds $8 D$ bytes).
- **Dynamic Heap Allocation:** **0 bytes**.
- **Static Scratch RAM:** $2 \cdot \max(D, \max_l d_l) \cdot 4$ bytes (`scratch_a`, `scratch_b` ping-pong arrays).

### 5.3 Numerical Error & Unproven Assumptions
- **Exact Softmax-to-Margin Bound (Proven):** $p_{\hat{y}_1} \ge [1 + (C-1)e^{-m(\mathbf{x})}]^{-1}$ holds analytically for any real logits.
- **Finite-Sample Risk Calibration Assumption (Explicitly Marked Open):** Empirical upper confidence bounds $\hat{R}_c^{+}(\tau_c; \delta)$ assume i.i.d. exchangeability between $\mathcal{D}_{\text{cal}}$ and operational orbital telemetry. **Under non-stationary sensor drift or radiation-induced bias outside `[env_min, env_max]`**, the envelope check forces Stage-2 execution, but drift *inside* the envelope is not bounded by static calibration alone (open question for online telemetry drift monitoring).
- **Floating-Point Error Bound:** For standardized inputs $|\tilde{x}_j| \le \kappa$ and `float32` unit roundoff $u = 2^{-24} \approx 5.96 \times 10^{-8}$, standard Wilkinson inner-product forward error satisfies $|\text{fl}(\mathbf{w}^\top \tilde{\mathbf{x}}) - \mathbf{w}^\top \tilde{\mathbf{x}}| \le \gamma_D \|\mathbf{w}\|_1 \kappa$ where $\gamma_D \approx D u / (1 - D u)$ (for $D \le 128$, $\gamma_D < 10^{-5}$). If `float32` margin error $\Delta m$ pushes $m(\mathbf{x})$ within $2 \Delta m$ of $\tau_c$, a safety margin $\tau_c + \epsilon_{\text{f32}}$ prevents `float32` vs `float64` early-exit flips.

