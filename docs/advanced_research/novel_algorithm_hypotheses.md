# Original Algorithm Hypotheses — Phase 4

**Constraint:** None of the candidates below are claimed to be novel, patentable, or superior prior to experimental validation and prior-art clearance.

---

## Candidate Hypothesis 1 (SELECTED PRIMARY): Margin-and-Risk-Calibrated Two-Stage Hybrid Cascade (`MR-Cascade`)

1. **Proposed Method:** A deterministic two-stage hybrid inference architecture pairing a low-cost **Stage-1 Linear/Gaussian Gate** (or compact linear-score classifier) with a **Stage-2 Compact 2–3 Layer MLP**, governed by **asymmetric class-conditional margin/confidence gates** calibrated offline on a held-out calibration/validation split.
2. **Problem Addressed:** Eliminates wasted full-network MACs on high-confidence nominal telemetry while preventing premature erroneous early exits on safety-critical fault boundaries and strictly bounding worst-case latency ($T_{\text{WCET}} = T_1 + T_2$).
3. **Mathematical Foundation:** Stage 1 produces class logits $\mathbf{z}^{(1)}(\mathbf{x}) \in \mathbb{R}^C$ and top-1 predicted class $\hat{y}_1$ with decision margin $m(\mathbf{x}) = z^{(1)}_{\hat{y}_1} - \max_{c \ne \hat{y}_1} z^{(1)}_c$ (plus optional out-of-distribution norm/Mahalanobis guard). Sample exits at Stage 1 **iff** $m(\mathbf{x}) \ge \tau_{\hat{y}_1}$ and $\mathbf{x}$ lies within the calibrated in-distribution envelope; otherwise Stage 2 evaluates $\mathbf{z}^{(2)}(\mathbf{x})$ using static ping-pong buffers.
4. **Algorithmic Workflow:** Validate input finiteness $\rightarrow$ evaluate Stage 1 ($\mathcal{O}(C D)$) $\rightarrow$ check per-class calibrated margin $\tau_{\hat{y}_1}$ & envelope check $\rightarrow$ return $\hat{y}_1$ if safe, else evaluate Stage 2 dense layers ($\mathcal{O}(\sum d_{l-1}d_l)$) $\rightarrow$ return $\hat{y}_2$.
5. **Computational Complexity:** Best/Nominal case $\mathcal{O}(C D)$; Worst case $\mathcal{O}(C D + \sum_{l=1}^L d_{l-1} d_l)$ (strictly bounded, no loops of unbounded length).
6. **Memory Complexity:** Parameters = Stage-1 weights + Stage-2 weights + $C$ scalar thresholds $\tau_c$; Scratch RAM = $\max(C, 2 \cdot \max_l d_l)$ floats (shared static buffers, zero heap).
7. **Expected Accuracy Implications:** Matches Stage-2 accuracy on hard/fault samples while avoiding over-parameterization errors on clear nominal samples; tunable per-class false-negative control.
8. **Potential Numerical Errors:** `float32` accumulation drift in dot products if features are unscaled (mitigated by offline scaling fold); `exp()` overflow if probabilities were used (avoided by operating directly on logit margins!).
9. **Potential Failure Conditions:** Covariate/sensor drift shifting inputs outside the Stage-1 calibration manifold while maintaining high linear logit margin—explicitly mitigated via an OOD distance/bound check before allowing early exit!
10. **Advantages Over Baselines:** Lower average latency/energy than standalone 2–3 layer MLP; higher accuracy on non-linear/oblique tasks than standalone Linear/Logistic/Shallow DT; strict per-class fault safety and deterministic WCET unlike multi-exit CNNs.
11. **Limitations:** Worst-case latency is $T_1 + T_2$ (slightly higher than standalone Stage 2 on the hardest samples); requires a separate calibration/validation split to tune $\tau_c$ without data leakage.
12. **Required Experiments:** Multi-task benchmark (synthetic correlated/oblique, imbalanced FDIR telemetry, non-linear regression extension or classification tasks) measuring escalation rate, critical-fault FNR, macro F1, Pareto latency vs. accuracy, and OOD drift stress.
13. **Potential Onboard Implementation:** Flat static `.rodata` or `OBCML v2` record containing Stage-1 linear matrix, threshold vector $\boldsymbol{\tau}$, OOD bounds, and Stage-2 dense layer weights; pure integer-indexed C99 loops compatible with MISRA C / Ada83.
14. **Evidence Required Before Claiming Originality:** Empirical proof that `MR-Cascade` achieves statistically non-dominated Pareto improvements (lower average MACs/latency at equal or better critical-fault FNR) over standalone Stage 1, standalone Stage 2, and symmetric entropy-gated early exit (`BranchyNet`-style).

---

## Candidate Hypothesis 2: Orthogonal-Basis Pre-Projected Shallow Tree (`OB-Tree`)

1. **Proposed Method:** Learn a compact $k \ll D$ supervised linear projection $\mathbf{z} = \mathbf{P}\mathbf{x}$ offline (e.g., Fisher LDA / PLS directions) and execute a standard iterative Decision Tree over $[\mathbf{x}, \mathbf{z}]$ or $\mathbf{z}$.
2. **Problem Addressed:** Reduces depth/node explosion of axis-aligned Decision Trees on correlated or oblique sensor boundaries.
3. **Mathematical Foundation:** $\mathbf{z} = \mathbf{P}\mathbf{x} \in \mathbb{R}^k$ followed by $T(\mathbf{z})$ axis-aligned partitions in projected space.
4. **Algorithmic Workflow:** Input validation $\rightarrow$ compute $k$ dot products ($\mathcal{O}(k D)$) into static stack array $\mathbf{z}[k]$ $\rightarrow$ run standard `obcml_dt_predict` over $\mathbf{z}$.
5. **Computational Complexity:** $\mathcal{O}(k D + h)$ for **every** sample (no early exit).
6. **Memory Complexity:** $k D$ floats for $\mathbf{P}$ + $16 N$ bytes for tree nodes + $k$ floats scratch.
7. **Expected Accuracy Implications:** Improves over axis-aligned DT on oblique splits, but still yields piecewise-constant step approximations on smooth curved boundaries.
8. **Potential Numerical Errors:** Projection rounding (`float64 -> float32`) shifts split planes slightly; requires testing `float32` projected values during tree training ("quantization-aware tree fitting").
9. **Potential Failure Conditions:** Poor generalization if projection overfits training noise or if class manifolds are strongly non-linear (e.g., concentric/XOR).
10. **Advantages Over Baselines:** Reuses M1 Decision Tree traversal kernel directly; strictly constant-order projection + bounded tree time.
11. **Limitations:** Pays $\mathcal{O}(k D)$ cost on every sample even when a single raw feature would suffice; weaker than MLP on non-linear manifolds.
12. **Required Experiments:** Compare against standard DT (depth 3–10) and Linear SVM on correlated oblique telemetry datasets.
13. **Potential Onboard Implementation:** Small pre-projection header + standard M1 `obcml_dt_model_t`.
14. **Evidence Required Before Claiming Originality:** Similar in spirit to `Bonsai` (Kumar et al., 2017) sparse projections; high prior-art overlap risk unless a distinct training/calibration mechanism is shown.

---

## Candidate Hypothesis 3: Margin-Gated Piecewise-Linear Residual Refiner (`RG-PLR`)

1. **Proposed Method:** Compute base linear logits $\mathbf{z}^{(0)} = \mathbf{W}_0 \mathbf{x} + \mathbf{b}_0$; if top-2 margin $|\Delta z| < \gamma$, add a sparse ReLU residual correction $\mathbf{z} = \mathbf{z}^{(0)} + \mathbf{W}_2 \text{ReLU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1)$.
2. **Problem Addressed:** Approximates non-linear corrections only near linear decision boundaries without `exp`/`tanh` transcendentals.
3. **Mathematical Foundation:** Additive residual decomposition $f(\mathbf{x}) = f_{\text{lin}}(\mathbf{x}) + \mathbb{I}(m(\mathbf{x}) < \gamma) f_{\text{ReLU}}(\mathbf{x})$.
4. **Algorithmic Workflow:** Evaluate linear base $\rightarrow$ check global margin $\gamma$ $\rightarrow$ conditionally compute ReLU hidden layer and add residual logits.
5. **Computational Complexity:** Best case $\mathcal{O}(C D)$; Worst case $\mathcal{O}(C D + H(D + C))$.
6. **Memory Complexity:** $(C D + H D + H C + C + H)$ floats + $H$ floats scratch.
7. **Expected Accuracy Implications:** Improves over linear model near non-linear boundaries; strictly bounded by a single ReLU hidden layer.
8. **Potential Numerical Errors:** ReLU clamping avoids transcendental error, though cancellation between $\mathbf{z}^{(0)}$ and residual logits requires checking near zero margins.
9. **Potential Failure Conditions:** Global symmetric threshold $\gamma$ treats benign nominal-vs-nominal ambiguity identically to missed-fault ambiguity; single hidden layer may underfit multi-modal faults.
10. **Advantages Over Baselines:** Simpler than full multi-layer MLP; zero transcendental functions.
11. **Limitations:** Subsumed structurally by H1 (`MR-Cascade`), which generalizes Stage 1 and adds **per-class asymmetric risk calibration + OOD envelope guard**.
12. **Required Experiments:** Ablation against H1 on residual vs. full Stage-2 capacity.
13. **Potential Onboard Implementation:** Two sequential matrix-vector layers in C99.
14. **Evidence Required Before Claiming Originality:** Must outperform H1 and standard 2-layer MLP on Pareto frontier; likely better treated as an ablation variant of H1.

---

## Candidate Evaluation & Selection

| Candidate | Accuracy Potential | Fault-Safety Calibration | Average Compute Savings | Prior-Art Differentiation | Selected Role |
|---|---|---|---|---|---|
| **H1: `MR-Cascade`** | High | **Strong (Per-Class Asymmetric + OOD Guard)** | High on nominal-heavy telemetry | Strongest (addresses gap in `BranchyNet`/SC/OBC constraints) | **SELECTED PRIMARY** |
| **H2: `OB-Tree`** | Moderate | Moderate | Low (fixed projection) | Weak (overlaps `Bonsai` 2017) | Secondary / Baseline Comparison |
| **H3: `RG-PLR`** | Moderate-High | Weak (symmetric $\gamma$) | High | Moderate (special case of H1) | Ablation Variant of H1 |

