# Out-of-Distribution (OOD) Detection Comparison — `MR-Cascade`

**Scope:** Critical evaluation of the initial axis-aligned box envelope $E(\mathbf{x})$ against lightweight OOD alternatives compatible with zero-heap C99, MISRA C, and Ada83.

---

## 1. Critical Critique of the Initial Axis-Aligned Box Envelope

The initial draft proposed $E_{\text{box}}(\mathbf{x}) = \prod_{j=0}^{D-1} \mathbb{I}(l_j \le x_j \le u_j)$ with $[l_j, u_j] = [\mu_j - \kappa \sigma_j, \mu_j + \kappa \sigma_j]$.

### Structural Weaknesses
1. **Blind to Correlated / Off-Manifold Faults (High False Acceptance):**
   - Suppose bus voltage $V$ and solar panel current $I$ are tightly positively correlated in nominal sunlight ($V \approx 28\text{ V}, I \approx 4.5\text{ A}$) and lower together in eclipse. A sensor fault producing $(V = 28.5\text{ V}, I = 1.2\text{ A})$ lies **inside** both marginal ranges $[l_V, u_V]$ and $[l_I, u_I]$ yet sits far off the joint nominal manifold! An axis-aligned box fails completely to detect this fault.
2. **Curse-of-Dimensionality Tail Rejection (High False Rejection for Independent Features):**
   - If $D$ standardized normal features are independent and $\kappa = 3.0$, each feature rejects with probability $p \approx 0.0027$. Joint false-rejection probability grows as $1 - (1 - p)^D$: at $D = 32$, $\sim 8.3\%$ of nominal samples trigger false OOD escalation even with zero anomalies, forcing Stage-2 execution unnecessarily.
3. **Hypervolume Corner Bloat:** The ratio of hypersphere volume to hypercube volume shrinks exponentially as $\frac{\pi^{D/2}}{2^D \Gamma(D/2 + 1)}$, meaning at $D = 12$ nearly $99.9\%$ of the hypercube's volume consists of empty corners outside the ellipsoid of training data!

---

## 2. Lightweight Candidate OOD Methods Compared

All candidates operate strictly in `float32` with zero dynamic memory and no `<math.h>` `sqrt()`/`exp()` calls:

| Method | Mathematical Form | Params Stored (floats) | Runtime Compute | Handles Correlations? | Corners / Tail Behavior | C99 / Ada83 Complexity |
|---|---|---|---|---|---|---|
| **1. Per-Feature Box (`E_box`)** | $\max_j |\tilde{x}_j| \le \kappa$ | $2 D$ (or $D$ if symmetric) | $D$ sub/mul or $2D$ cmp | **No** | Severe corner bloat ($D \ge 6$) | Trivial |
| **2. Standardized $L_2^2$ Distance** | $\sum_{j=0}^{D-1} \tilde{x}_j^2 \le R^2$ | $2 D + 1$ ($\mu_j, s_j, R^2$) | $D$ MACs + 1 cmp (reuses Stage-1 $\tilde{\mathbf{x}}$!) | Partially (spherical in scaled space; **no off-diagonal covariance**) | Spherical; no corner bloat | Very simple |
| **3. Diagonal Mahalanobis (`D_Mdiag`)** | $\sum_{j=0}^{D-1} \frac{(x_j - \mu_j)^2}{\sigma_j^2 + \epsilon} \le \tau_{\text{OOD}}$ *(or per-class min)* | $2 D + 1$ (global) or $2 C D + C$ (per-class) | $D$ MACs (global) or $C D$ (per-class) | **No** (equivalent to scaled $L_2^2$ globally; captures **class-conditional** axes if per-class) | Ellipsoidal per-class fit | Simple |
| **4. Full Precision-Matrix Mahalanobis** | $(\mathbf{x}-\boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x}-\boldsymbol{\mu}) \le \tau_{\text{OOD}}$ | $D + D^2 + 1$ (or $D(D+1)/2$) | $D^2 + D$ MACs | **Yes (full covariance)** | Optimal for Gaussian manifolds | Moderate; $\mathcal{O}(D^2)$ exceeds Stage-1 cost when $D > C$! |
| **5. Projected-Subspace Residual / Low-Rank Mahalanobis** | $\|\tilde{\mathbf{x}}\|_2^2 - \|\mathbf{U}_k^\top \tilde{\mathbf{x}}\|_2^2 \le \tau_{\text{res}}$ (PCA reconstruction error, $k \ll D$) | $2D + k D + 1$ | $(k + 1) D$ MACs | **Yes (detects off-manifold orthogonal drift)** | Captures correlated anomalies at $\mathcal{O}(k D)$ | Moderate |

---

## 3. Analysis & Recommendation

- **Note on Computational Trade-off:** Full $D \times D$ Mahalanobis costs $\mathcal{O}(D^2)$ MACs, which can cost *more* than Stage 1 ($\mathcal{O}(C D)$) and approach Stage 2 when $D$ is large!
- **Recommended OOD Hierarchy for `MR-Cascade` Ablations:**
  1. **Keep Per-Feature Range (`E_box`)** strictly as a *sanity/sensor-saturation guard* (physical hardware limits `[min_phys, max_phys]`), **never** as the sole statistical OOD detector.
  2. **Primary Lightweight Statistical OOD Candidate:** **Per-Class Diagonal Mahalanobis / Standardized $L_2^2$** ($\sum_j \tilde{x}_j^2 \le \tau_{\text{OOD}}$ using `scratch_a[j]` already computed for Stage 1—adding only **$D$ MACs and 1 float threshold**!) AND **Low-Rank PCA Reconstruction Residual** ($k \in \{2, 3\}$) when sensors are strongly correlated, compared empirically in `ablation_study_plan.md`.
- **Fundamental Limitation (Explicitly Acknowledged):** **No** lightweight OOD detector can identify *every* unseen distribution (e.g., an adversarial or novel fault mode lying inside the training ellipsoid/subspace with identical marginal/covariance statistics, or a subtle failure in an unmeasured subsystem). Therefore, OOD detection is a *defense-in-depth escalation heuristic*, not a formal completeness guarantee.

