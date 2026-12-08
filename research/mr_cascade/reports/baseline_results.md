# Baseline Results Report — Stage D

**Provenance:** Windows 11 (`AMD64`), Python `3.12.10`, NumPy `2.5.4`, SciPy `1.17.1`, Scikit-learn `1.9.0`, Pandas `3.0.5`.  
**Seeds:** `[42, 101, 2026]` (mean ± std across 3 independent 50/25/25 splits; evaluated on `float32` inputs).  
*(Note: Python latencies are omitted from cross-model conclusions and must never be extrapolated to C or OBC targets; analytical MACs and byte footprints are reported alongside.)*

---

## 1. Statlog Shuttle (`4` In-Distribution Classes, `N_test = 14,482`)

| Baseline | Accuracy (Mean ± Std) | Macro F1 (Mean ± Std) | Critical-Fault FNR | Avg MACs / Max | Params + Scratch (B) |
|---|---:|---:|---:|---:|---:|
| **`DecisionTree(d=8)`** | `0.9996 ± 0.0002` | `0.9955 ± 0.0056` | `0.0016` | `0.0 / 0` | `560 + 0` |
| `LogisticRegression` | `0.9673 ± 0.0010` | `0.7795 ± 0.0197` | `0.0980` | `45.0 / 45` | `232 + 36` |
| `GaussianNB` | `0.9281 ± 0.0023` | `0.7364 ± 0.0077` | `0.1110` | `81.0 / 81` | `376 + 36` |
| `LinearSVM` | `0.9227 ± 0.0004` | `0.6613 ± 0.0007` | `0.3265` | `45.0 / 45` | `232 + 36` |
| `CompactMLP(32, 16)` | `0.9993 ± 0.0002` | `0.9774 ± 0.0085` | `0.0015` | `873.0 / 873` | `3,736 + 256` |
| `SymmetricEarlyExit(p>=0.90)` | `0.9928 ± 0.0004` | `0.9097 ± 0.0128` | **`0.0054`** *(3.6× worse)* | `155.4 / 909` | `3,896 + 256` |

**Key Observation:** On Shuttle, `DecisionTree(d=8)` outperforms all linear and neural baselines on both Macro F1 (`0.9955`) and footprint (`560 B`, `0` MACs). Meanwhile, naive `SymmetricEarlyExit(p>=0.90)` cuts MACs to `155.4` (`87.22%` early exit) **by sacrificing Macro F1 (`0.9774 -> 0.9097`) and increasing critical-fault FNR `3.6x` (`0.0015 -> 0.0054`)**.

---

## 2. UCI SECOM (`2` Classes, `474` Retained Features, `N_test = 392`)

| Baseline | Accuracy (Mean ± Std) | Macro F1 (Mean ± Std) | Critical-Fault FNR | Avg MACs / Max | Params + Scratch (B) |
|---|---:|---:|---:|---:|---:|
| `DecisionTree(d=3/5)` | `0.9235` / `0.8980` | `0.5242` / `0.5184` | `0.9423` / `0.9231` | `0.0 / 0` | `240` / `464 + 0` |
| `LogisticRegression` | `0.8844 ± 0.0156` | `0.5560 ± 0.0312` | `0.8205` | `1,416 / 1,422` | `7,592 + 1,896` |
| `GaussianNB` | `0.3257 ± 0.1370` | `0.2798 ± 0.0878` | `0.2179` *(excessive FP)* | `2,360 / 2,370` | `11,384 + 1,896` |
| **`LinearSVM`** | `0.8563 ± 0.0139` | **`0.5644 ± 0.0231`** | **`0.7179`** | `1,416 / 1,422` | `7,592 + 1,896` |
| `CompactMLP(32, 16)` | `0.9226 ± 0.0067` | `0.5114 ± 0.0272` | `0.9615` | `16,104 / 16,170` | `66,772 + 3,792` |
| `SymmetricEarlyExit(p>=0.90)` | `0.9048 ± 0.0052` | `0.5376 ± 0.0137` | `0.8974` | `3,024 / 17,118` | `70,572 + 3,792` |

**Negative / Diagnostic Result:** Without class-imbalance weighting or feature selection on `474` noisy features (`52` positive training faults), `CompactMLP` overfits toward the `93.4%` majority class (`FNR = 0.9615`), while `LinearSVM` achieves the best Macro F1 (`0.5644`) and lowest realistic FNR (`0.7179`).

---

## 3. Controlled Nonlinear FDIR (`4` Classes, `10` Features, `N_test = 2,000`)

| Baseline | Accuracy (Mean ± Std) | Macro F1 (Mean ± Std) | Critical-Fault FNR | Avg MACs / Max | Params + Scratch (B) |
|---|---:|---:|---:|---:|---:|
| `DecisionTree(d=12)` | `0.8465` | `0.6747` | `0.4458` | `0.0 / 0` | `5,296 + 0` |
| `DecisionTree(d=5)` | `0.8395` | `0.6476` | `0.5229` | `0.0 / 0` | `816 + 0` |
| `LogisticRegression` | `0.8237 ± 0.0012` | `0.4549 ± 0.0061` | `0.7306` | `50.0 / 50` | `256 + 40` |
| `GaussianNB` | `0.8142 ± 0.0033` | `0.5165 ± 0.0101` | `0.7243` | `90.0 / 90` | `416 + 40` |
| `LinearSVM` | `0.8200 ± 0.0018` | `0.4378 ± 0.0038` | `0.7500` | `50.0 / 50` | `256 + 40` |
| **`CompactMLP(32, 16)`** | **`0.8735 ± 0.0066`** | **`0.7632 ± 0.0098`** | **`0.3056`** | `906.0 / 906` | `3,872 + 256` |
| `SymmetricEarlyExit(p>=0.90)` | `0.8737 ± 0.0068` | `0.7604 ± 0.0102` | `0.3174` | `879.8 / 946` | `4,048 + 256` |

**Key Observation:** On nonlinear/correlated manifolds, `CompactMLP` outperforms axis-aligned `DecisionTree(d=12)` (`F1 0.7632 vs 0.6747`, `FNR 0.3056 vs 0.4458`) and all linear models (`F1 <= 0.5165`), confirming the need for a nonlinear predictor when curved/oblique boundaries exist.

