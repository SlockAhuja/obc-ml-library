# Statistical Risk Calibration Design — `MR-Cascade`

**Purpose:** Replace informal empirical thresholding with a rigorous, finite-sample statistical calibration procedure grounded in **Selective Classification** (Geifman & El-Yaniv, 2017) and **Learn-Then-Test Risk Control** (Angelopoulos et al., 2021), explicitly stating all required statistical assumptions.

---

## 1. Formal Definitions

Let $\mathcal{D}_{\text{cal}} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{n_{\text{cal}}}$ be a held-out calibration dataset strictly disjoint from both the training set (used to fit Stage 1, Stage 2, $\boldsymbol{\mu}$, $\boldsymbol{\sigma}$, and OOD parameters) and the locked holdout test set.

Let $S_1(\mathbf{x}) \in \{0, 1\}$ denote the Stage-1 acceptance indicator (early exit iff $S_1(\mathbf{x}) = 1$, i.e., in-distribution OOD gate passes **and** $m(\mathbf{x}) \ge \tau_{\hat{y}_1}$).

1. **Stage-1 Coverage ($\phi$):** Fraction of inputs accepted at Stage 1 without escalating to Stage 2:
   $$
   \phi(\boldsymbol{\tau}) = \mathbb{P}\!\left(S_1(\mathbf{X}) = 1\right), \qquad \hat{\phi}(\boldsymbol{\tau}) = \frac{1}{n_{\text{cal}}} \sum_{i=1}^{n_{\text{cal}}} S_1(\mathbf{x}_i).
   $$
2. **Per-Class Selective Risk ($R_c$):** Conditional error probability among samples assigned to class $c$ and accepted at Stage 1:
   $$
   R_c(\tau_c) = \mathbb{P}\!\left(Y \ne c \;\middle|\; \hat{Y}_1(\mathbf{X}) = c,\ S_1(\mathbf{X}) = 1\right).
   $$
3. **Asymmetric Critical-Fault Exit Risk ($R_{\text{crit}}$):** Probability that an input exiting at Stage 1 as a nominal/benign class $c \in \mathcal{Y}_{\text{nom}}$ actually belongs to a safety-critical fault class $Y \in \mathcal{Y}_{\text{crit}}$:
   $$
   R_{\text{crit}}(\boldsymbol{\tau}) = \mathbb{P}\!\left(Y \in \mathcal{Y}_{\text{crit}},\ \hat{Y}_1(\mathbf{X}) \in \mathcal{Y}_{\text{nom}},\ S_1(\mathbf{X}) = 1\right).
   $$
   *(Controlling $R_c$ for $c \in \mathcal{Y}_{\text{nom}}$ simultaneously bounds missed critical faults exiting as nominal; optionally, critical fault predictions $c \in \mathcal{Y}_{\text{crit}}$ can set $\tau_c = +\infty$ to always verify fault alarms via Stage 2!)*

---

## 2. Finite-Sample Upper Confidence Bounds

Let $n_c(\tau) = \sum_{i=1}^{n_{\text{cal}}} \mathbb{I}(\hat{y}_1(\mathbf{x}_i) = c,\ E_{\text{OOD}}(\mathbf{x}_i) = 1,\ m(\mathbf{x}_i) \ge \tau)$ be the number of calibration samples exiting at Stage 1 in class $c$, and let $k_c(\tau) = \sum_{i=1}^{n_{\text{cal}}} \mathbb{I}(\dots \land y_i \ne c)$ be the number of exit errors among them.

### 2.1 Clopper–Pearson Exact Binomial Upper Bound (Preferred)
Using Clopper & Pearson (1934, *Biometrika* 26:404–413, `10.1093/biomet/26.4.404`), conditional on $n_c(\tau) > 0$ i.i.d. draws, the exact $(1 - \delta')$ one-sided upper confidence limit $U_{\text{CP}}(k_c, n_c; \delta')$ is the $(1 - \delta')$-quantile of the $\text{Beta}(k_c + 1, n_c - k_c)$ distribution (or $1.0$ if $k_c = n_c$):
$$
U_{\text{CP}}(k_c, n_c; \delta') =
\begin{cases}
1.0 & \text{if } n_c = 0 \text{ or } k_c = n_c, \\
I^{-1}_{1 - \delta'}(k_c + 1,\ n_c - k_c) & \text{otherwise.}
\end{cases}
$$
**Why Clopper–Pearson over Hoeffding:** Hoeffding's inequality (1963, `10.1080/01621459.1963.10500830`) yields $k_c/n_c + \sqrt{\ln(1/\delta') / (2 n_c)}$, which is far too conservative near $k_c \approx 0$ (e.g., for $\delta'=0.01, n_c=200, k_c=0$, Hoeffding gives $0.152$ vs. Clopper–Pearson $0.0228$!). Note that Clopper–Pearson runs **only offline in Python (`scipy.stats.beta.ppf`)**—zero runtime overhead onboard!

---

## 3. Multiple-Comparison Handling & Minimum Sample Rule

### 3.1 Multiple Testing Across Classes and Threshold Grids
Searching over $C$ classes and a grid $\mathcal{T}_{\text{grid}}$ of $|\mathcal{T}_{\text{grid}}| = G$ candidate thresholds per class tests $M_{\text{tests}} = C \cdot G$ hypotheses, inflating family-wise error rate (FWER) if unadjusted.

**Protocol (Learn-Then-Test / Bonferroni Correction):**
- Fix a compact discrete grid size $G \le 20$ (e.g., 20 empirical quantiles of calibration margins for class $c$) **before** inspecting calibration labels.
- Allocate family-wise confidence budget $\delta$ across all $C \cdot G$ tests via Bonferroni: $\delta' = \frac{\delta}{C \cdot G}$ (or fixed-sequence testing from largest $\tau$ down to smallest $\tau$ per class, testing $G$ steps until first failure—requiring only $\delta' = \delta / C$ across classes because fixed-sequence testing inside each class controls FWER at level $\delta/C$ without dividing by $G$!).
- **Selected Refinement:** Use **Fixed-Sequence Testing from strictest $\tau_{\max}$ downward** inside each class $c$ with per-class level $\delta_c = \delta / C$:
  1. Sort candidate thresholds $\tau^{(1)} > \tau^{(2)} > \dots > \tau^{(G)}$.
  2. Step $j = 1, 2, \dots$: compute $U_{\text{CP}}(k_c(\tau^{(j)}), n_c(\tau^{(j)}); \delta/C)$.
  3. **Stop immediately** at the first $j$ where $n_c(\tau^{(j)}) < n_{\min}$ OR $U_{\text{CP}} > \alpha_c$, and select $\tau_c^* = \tau^{(j-1)}$ (or $+\infty$ if $j=1$ fails).
  *(By closed testing / fixed-sequence FWER control as in Angelopoulos et al., `10.48550/arXiv.2110.01052`, stepping downward until the first rejection controls FWER at $\le \delta/C$ per class and $\le \delta$ globally across all $C$ classes without paying a $\div G$ penalty!)*

### 3.2 Calibration Sample Requirements & Insufficient-Sample Fallback
- **Minimum Sample Requirement:** To pass $U_{\text{CP}}(0, n_c; \delta/C) \le \alpha_c$ even with **zero errors** ($k_c = 0$), we mathematically require:
  $$
  1 - (1 - \alpha_c)^{n_c} \ge 1 - \frac{\delta}{C} \implies n_{\min} \ge \left\lceil \frac{\ln(\delta / C)}{\ln(1 - \alpha_c)} \right\rceil \approx \frac{\ln(C / \delta)}{\alpha_c}.
  $$
  *Example:* For $C = 4, \delta = 0.05, \alpha_0 = 0.01$ (`1%` max risk), $n_{\min} \ge \lceil \ln(80) / 0.01 \rceil = 439$ nominal exit samples in $\mathcal{D}_{\text{cal}}$!
- **Insufficient-Sample Fallback:** On imbalanced fault datasets (e.g., Task T3 with only `4%` fault samples = `80` samples per fault class in a `2,000`-sample calibration split), $n_c < n_{\min}$ is **expected** for rare fault classes. The fallback rule deterministically sets $\tau_c^* = +\infty$ (never early-exit on class $c$; always escalate to Stage 2).

---

## 4. Mandatory Assumptions & Locked Test Evaluation

**Statistical Guarantees Hold ONLY If:**
1. Operational samples $(\mathbf{X}, Y)$ are **i.i.d. / exchangeable** with $\mathcal{D}_{\text{cal}}$ (violated under orbital sensor drift, radiation SEUs, or mission-mode shifts!).
2. Calibration thresholds $\boldsymbol{\tau}^*$ are frozen on $\mathcal{D}_{\text{cal}}$ **before** single-pass evaluation on the Locked Holdout Test Set.
3. Exact `float32` margin computation (matching C runtime) is used during offline calibration so $\tau_c^*$ reflects actual `float32` margins.

