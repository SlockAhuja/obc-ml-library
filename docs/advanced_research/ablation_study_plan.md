# Ablation Study & Stress-Testing Plan — `MR-Cascade`

**Status:** Protocol Defined — **All experiments pending execution.**  
**Rule:** Locked holdout test sets are evaluated once per frozen configuration; all hyperparameter and calibration tuning happens strictly on Train/Validation-Calibration splits.

---

## 1. Seven Mandatory Evaluation Regimes

| Regime | Test Dataset / Condition | Primary Metrics Evaluated |
|---|---|---|
| **R1. Easy In-Distribution** | High-margin nominal & clear fault samples from locked T2/T3 test splits | Stage-1 exit rate ($p_{\text{exit}}$), average MACs, median latency |
| **R2. Difficult In-Distribution** | Overlapping/oblique boundary samples near class decision surfaces | Macro F1, Accuracy, Stage-2 escalation rate, agreement with Stage-2 oracle |
| **R3. Out-of-Distribution (OOD)** | Synthetic unseen fault modes, correlated off-manifold shifts (e.g. $V$ nominal, $I$ collapsed), sensor saturation | OOD detection rate (`OBCML_ROUTE_OOD_ESCALATED`), false-acceptance rate of Stage-1 exit |
| **R4. Class-Imbalanced Fault Data** | Task T3 (`88%` nominal, `4%` per fault class across 3 fault classes) | PR-AUC, Macro F1, per-class Recall, insufficient-sample fallback trigger check |
| **R5. Critical-Fault False Negatives** | Safety-critical faults misclassified as `NOMINAL` during Stage-1 exit vs. overall | **Critical-Fault FNR** ($R_{\text{crit}}$), Stage-1 critical exit error vs. Clopper–Pearson bound $\alpha_c$ |
| **R6. Gradual Distribution Drift** | Controlled linear sensor bias/noise sweep ($\Delta \mu \in [0, 3\sigma]$, $\sigma_{\text{noise}} \times [1.0, 2.5]$) | Calibration degradation curve (empirical risk vs. nominal $\alpha_c$ as i.i.d. breaks) |
| **R7. Numerical Boundary Cases** | `±1 ULP` around $\tau_c, \tau_{\text{OOD}}$, `NaN`, `±Inf`, `±FLT_MAX`, `FLT_MIN`, subnormals, `±0.0f` | C-vs-Python parity (`%`), `OBCML_ERR_INVALID_INPUT` rejection `100%`, overflow guard |

---

## 2. Controlled Ablation Matrix

Each ablation modifies **exactly one component** relative to the full `MR-Cascade` specification while holding datasets, splits, random seeds, and Stage-2 architecture fixed:

| Ablation ID | Variant Name | Component Removed / Changed | Research Question Answered |
|---|---|---|---|
| **A0** | `MR-Cascade (Full)` | Per-class Clopper–Pearson margin gate + L2/Diag-Mahalanobis OOD + Compact ReLU MLP Stage 2 | Reference candidate performance across all 7 regimes |
| **A1** | **Without Margin Gate** (`OOD-Only` or `All-Stage-2`) | Remove `m >= tau_c` check (always escalate unless trivially routed) vs. always-Stage-1 | Quantifies actual compute savings & risk contribution of logit margin gating |
| **A2** | **Without Risk Calibration** | Replace Clopper–Pearson per-class $\tau_c^*$ with naive symmetric global softmax threshold (e.g. `p >= 0.90` or fixed global $\tau$) | Proves whether statistical per-class calibration actually lowers critical-fault FNR vs. naive symmetric exit |
| **A3** | **Without OOD Detection** | Disable OOD envelope / distance gate (`E_OOD = 1` always) | Quantifies silent false-exit failure rate on off-manifold/corrupted OOD inputs (`R3`) |
| **A4** | **Without Stage 2** (`Stage-1 Only` / `Selective Abstain`) | Disable Stage 2 (Stage 1 predicts all samples, or abstains on uncertain inputs) | Measures accuracy gain provided by Stage-2 escalation on difficult samples (`R2`) |
| **A5** | **Alternative Stage-2 Models** | Replace Compact ReLU MLP with (a) Deep Decision Tree (M1) or (b) Prototype RBF | Evaluates accuracy-vs-MACs-vs-RAM trade-offs on FPU vs. FPU-less target profiles |
| **A6** | **Alternative OOD Methods** | Compare (a) Axis-aligned box `E_box`, (b) Standardized $L_2^2$, (c) Per-class Diagonal Mahalanobis, (d) Low-rank PCA residual ($k=2,3$) | Directly tests false-acceptance vs. false-rejection vs. MACs across correlated telemetry |

---

## 3. Baseline Reference Suite

In addition to ablations A1–A6, `MR-Cascade` (A0) will be benchmarked against:
- Standalone Decision Tree (M1, depths 3, 5, 8, 12)
- Standalone Logistic Regression (M3)
- Standalone Gaussian Naive Bayes (M4)
- Standalone Linear SVM (M5)
- Standalone Small 2–3 Layer MLP (M6)
- BranchyNet-style Symmetric Entropy Early-Exit MLP (literature baseline)

