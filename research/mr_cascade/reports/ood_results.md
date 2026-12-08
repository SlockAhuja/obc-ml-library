# OOD Detection Comparison Report — Stage D

**Quantile Calibration:** All OOD thresholds (`tau_ood`) were calibrated strictly on `X_train` at the `0.99` quantile (target nominal false-rejection $\approx 1\%$). Physical range bounds `[phys_min, phys_max]` were applied **only** on `synthetic_nonlinear_fdir` (where synthetic sensor bounds are defined) and omitted (`None`) on Shuttle and SECOM.

---

## 1. Real Unseen Fault Detection — Statlog Shuttle (`N_ood = 73`, Held-Out Classes `2, 6, 7`)

| OOD Method | `ood_flag_rate` (`ROUTE_OOD_ESCALATED`) | False Fast-Exit Rate | Total Stage-2 Escalation | OOD Params (floats) | Extra MACs |
|---|---:|---:|---:|---:|---:|
| `box` (`A6_OOD_Box`) | `31.51%` (`23/73`) | `0.00%` | `100.0%` | `1` | `0` |
| `l2` (`MR-Cascade(L2)`) | `31.51%` (`23/73`) | `0.00%` | `100.0%` | `1` | `9` |
| **`pca_residual`** ($k=3$) | `53.42%` (`39/73`) | `0.00%` | `100.0%` | `28` | `36` |
| **`diag_mahalanobis`** | **`64.38%` (`47/73`)** | `0.00%` | `100.0%` | `73` | `36` |
| `none` (`A3_NoOODGate`) | `0.00%` | `0.00%` *(saved by risk gate)* | `100.0%` | `0` | `0` |
| `A2_NoRiskCalib_Sym90` *(L2)* | `31.51%` | **`31.51%` (`23/73` leaked!)** | `68.49%` | `1` | `9` |
| `A4_NoStage2` *(Stage 1 only)* | `0.00%` | **`100.00%` (`73/73` unflagged)** | `0.00%` | `0` | `0` |

**Finding:** On genuine unseen Space Shuttle valve faults (classes `2, 6, 7`), **Per-Class Diagonal Mahalanobis** detected **`64.38%`** (`2.04×` higher than `L2` and `Box` at `31.51%`), and **`PCA-Residual`** detected **`53.42%`**. Even `DiagMahal` missed `35.62%` of unseen fault samples that overlapped marginal in-distribution ranges—confirming that **no lightweight OOD detector catches every unseen distribution**.

---

## 2. Controlled Off-Manifold & Far OOD — Nonlinear FDIR (`N_ood = 500`: `250` Correlated + `250` Far)

| OOD Method | `ood_flag_rate` | False Fast-Exit Rate | Params (floats) | Extra MACs |
|---|---:|---:|---:|---:|
| `box` (`A6_OOD_Box`) | **`50.00%`** (`250/500`, missed all `250` correlated!) | `0.00%` | `21` | `0` |
| `diag_mahalanobis` | `54.40%` (`272/500`) | `0.00%` | `101` | `40` |
| `l2` (`MR-Cascade(L2)`) | `55.20%` (`276/500`) | `0.00%` | `21` | `10` |
| **`pca_residual`** ($k=3$) | **`94.20%` (`471/500`)** | `0.00%` | `51` | `40` |
| `A2_NoRiskCalib_Sym90` *(L2)* | `55.20%` | **`44.80%` (`224/500` leaked!)** | `21` | `10` |

**Finding:** `Box` failed completely (`0/250`) on correlated off-manifold faults lying inside marginal sensor intervals, while **`PCA-Residual`** (`k=3`) flagged **`94.20%`** at a cost of only `30` projection floats (`120 B`) and `40` MACs.

---

## 3. Distribution Drift Sweep (`synthetic_nonlinear_fdir`, Seed 42, `L2` OOD)

| Shift ($\Delta \mu$) | In-Dist Accuracy | Macro F1 | OOD Escalation Rate | Stage-2 Rate |
|---:|---:|---:|---:|---:|
| `0.0σ` | `0.8660` | `0.7513` | `0.85%` | `100.0%` |
| `0.5σ` | `0.7025` | `0.5906` | `3.15%` | `100.0%` |
| `1.0σ` | `0.2590` | `0.3224` | `23.50%` | `100.0%` |
| `1.5σ` | `0.1105` | `0.1295` | `72.75%` | `100.0%` |
| `2.0σ` | `0.0760` | `0.0522` | `98.45%` | `100.0%` |
| `3.0σ` | `0.0780` | `0.0390` | `100.00%` | `100.0%` |

Note the critical gap at `0.5σ`–`1.0σ` drift: Stage-2 accuracy drops steeply (`0.866 -> 0.259`) before `L2` OOD (`0.99` quantile) flags the majority of drifted samples (`23.5%` at `1.0σ`). Thus lightweight static OOD gating catches large shifts (`>= 1.5σ`), **not** subtle `0.5σ` covariate drift.

