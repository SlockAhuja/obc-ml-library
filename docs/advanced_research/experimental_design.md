# Experimental Design — Phase 7

**Status:** Protocol Defined — **All experiments pending execution** (requires Milestones 2–6 baseline C runtimes first).  
**Integrity Rule:** Never fabricate results. Use the locked holdout test set **only once** after hyperparameters and calibration thresholds are frozen on Validation/Calibration splits.

---

## 1. Benchmark Tasks & Dataset Splits (Zero Leakage)

Because the M1 telemetry dataset (`1,200 / 400`) is 100% linearly/axis-separable at depth 3, the research track defines four controlled tasks with strict **60% Train / 20% Validation-Calibration / 20% Locked Holdout Test** splits (stratified for classification; fixed `random_state` seeds recorded):

| Task ID | Family | Characteristics | Why Needed |
|---|---|---|---|
| **T1 (M1 Regression Guard)** | Classification | Existing frozen telemetry (`1,200 / 400`) | Verifies M1 baseline integrity & backward compatibility |
| **T2 (Oblique & Non-Linear Telemetry FDIR)** | Classification | $D=12, C=4$, correlated sensor pairs + non-linear thermal/power fault manifolds + realistic sensor noise ($M = 6,000$: `3600 / 1200 / 1200`) | Separates axis-aligned DT vs. linear models vs. `MR-Cascade` vs. standalone MLP |
| **T3 (Imbalanced Safety-Critical Fault Detection)** | Classification | $D=10, C=4$, `88%` nominal, `4%` each across 3 fault modes ($M = 10,000$: `6000 / 2000 / 2000`) | Tests nominal-duty speedup vs. critical-fault False-Negative Rate (FNR) & PR-AUC |
| **T4 (Continuous State Estimation)** | Regression | $D=8$, smooth non-linear thermal/SoC curve + noise ($M = 5,000$: `3000 / 1000 / 1000`) | Compares Linear Regression (M2) vs. MLP Regressor (M6) using MAE, RMSE, $R^2$, MaxAbsErr |

*(Additional public UCI/OpenML aerospace/sensor benchmark datasets may be added in Stage I for unseen generalization testing.)*

---

## 2. Baselines & Ablations Compared

Every classification task compares `MR-Cascade` (and controlled ablations A1–A6 defined in [ablation_study_plan.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/ablation_study_plan.md)) across all 7 stress regimes (**easy ID, difficult ID, OOD, imbalanced fault, critical-fault FN, gradual drift sweep, and numerical boundaries**) against:
1. **Standard Decision Tree** (`M1`, depths `3, 5, 8, 12`)
2. **Logistic Regression** (`M3`, score-only argmax + calibrated probability mode)
3. **Gaussian Naive Bayes** (`M4`, precomputed log-priors/inv-variances)
4. **Linear SVM** (`M5`, OvR linear decision scores)
5. **Standalone Small Neural Network** (`M6`, 2–3 dense layers, identical architecture to Stage 2 of `MR-Cascade`)
6. **BranchyNet-Style Symmetric Early-Exit MLP** (literature baseline using symmetric softmax entropy/probability exit without per-class Clopper–Pearson risk bounds or OOD guard)
7. **Controlled Ablations (A1–A6):** Without margin gate, without risk calibration, without OOD detection, without Stage 2, alternative Stage-2 models (Deep DT, Prototype RBF), and alternative OOD detectors (`E_box`, standardized $L_2^2$, per-class diagonal Mahalanobis, low-rank PCA residual).

*(Data Split Note: Calibration thresholds $\tau_c^*$ and OOD limits $\tau_{\text{OOD}}$ are tuned strictly on the 20% Validation/Calibration split using Clopper–Pearson fixed-sequence FWER control; the 20% Locked Holdout Test set is evaluated once.)*

*Regression Task T4 compares Linear Regression vs. Small Neural Network Regressor strictly on regression metrics (never mixed with classification metrics).*

---

## 3. Evaluation Metrics

### 3.1 Prediction Quality
- **Classification (T2, T3):** Accuracy, Macro Precision, Macro Recall, Macro F1, $C \times C$ Confusion Matrix, Macro OvR ROC-AUC, Macro PR-AUC, and explicit **Critical-Fault False-Negative Rate (FNR)** and **Nominal False-Positive Rate (FPR)**.
- **Regression (T4):** MAE, RMSE, $R^2$, and Maximum Absolute Error ($\max |y - \hat{y}|$).

### 3.2 Numerical Correctness
- C `float32` vs. Python `float64` class agreement (`%`) and score `max_abs_err` / `mean_abs_err` / ULP deviation.
- Boundary probes (`±1 ULP` around `exit_thresh` $\tau_c$, `env_min/max`, and tree/hyperplane splits).
- Adversarial stress: `NaN`, `+Inf`, `-Inf`, `±FLT_MAX`, `FLT_MIN`, subnormals, `±0.0f`, OOD drift outside envelope.

### 3.3 Resource Requirements (Host & Future Target Separated)
- **Latency Distribution (Single-Sample `B=1`):** Multi-trial ($\ge 5$ trials) min, median, mean, max, IQR (distinguishing warm-cache vs. cold-cache host timings).
- **Throughput (`B=1` vs. `B>1`):** Measured separately from single-sample latency.
- **Memory & Storage:** RAM (handle + scratch + staging buffer), stack usage (`-fstack-usage` where supported), `.obcml` binary size, `*_model.h` `.rodata` size, and compiled `.text` / `.data` / `.bss`.
- **Stage-1 Exit Rate ($p_{\text{exit}}$) & Average MACs:** Measured on locked test set without touching thresholds.
- **Energy per Inference:** Marked `N/A (Host)` until physical target hardware instrumentation is available.

