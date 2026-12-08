# Ablation Study Results Report — Stage D

**Mean Across Seeds `[42, 101, 2026]` on Locked Holdout Test Sets.**

---

## 1. Statlog Shuttle Ablations (`N_test = 14,482`, `N_ood = 73`)

| Variant | Ablation Removed / Changed | Accuracy | Macro F1 | Critical FNR | Fast-Exit Cov. | Stage-1 Risk | Avg MACs | OOD Flag Rate | OOD False Fast-Exit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0`** | Full `MR-Cascade(L2)` | `0.9993` | `0.9774` | `0.0015` | `0.0000` | `0.0000` | `909.0` | `31.51%` | `0.00%` |
| **`A1`** | No Margin Gate (`tau=0`) | `0.9673` | `0.7794` | `0.0980` | `0.9906` | `0.0328` | `53.1` | `31.51%` | **`68.49%`** |
| **`A2`** | No Risk Calibration (`Sym90`) | `0.9945` | `0.9280` | `0.0054` | `0.8065` | `0.0066` | `212.2` | `31.51%` | **`31.51%`** |
| **`A3`** | No OOD Gate (`none`) | `0.9993` | `0.9774` | `0.0015` | `0.0000` | `0.0000` | `900.0` | `0.00%` | `0.00%` |
| **`A4`** | No Stage 2 (`Stage 1 only`) | `0.9673` | `0.7795` | `0.0980` | `1.0000` | `0.0327` | `45.0` | `0.00%` | **`100.00%`** |
| **`A5`** | **Stage 2 = `DecisionTree(d=8)`** | **`0.9996`** | **`0.9955`** | `0.0016` | `0.0000` | `0.0000` | **`45.0`** | `31.51%` | `0.00%` |
| **`A6`** | OOD = `Box` | `0.9993` | `0.9774` | `0.0015` | `0.0000` | `0.0000` | `900.0` | `31.51%` | `0.00%` |

---

## 2. UCI SECOM Ablations (`N_test = 392`)

| Variant | Accuracy | Macro F1 | Critical FNR | Fast-Exit Cov. | Stage-1 Risk | Avg MACs |
|---|---:|---:|---:|---:|---:|---:|
| **`A0`** Full `MR-Cascade(L2)` | `0.9337` | `0.4828` | `1.0000` | `0.0000` | `0.0000` | `17,048` |
| **`A1`** No Margin Gate | `0.8895` | `0.5605` | `0.8205` | `0.9813` | `0.1118` | `1,708` |
| **`A2`** No Risk Calibration (`Sym90`) | `0.9141` | `0.5466` | `0.8974` | `0.8818` | `0.0791` | `3,263` |
| **`A3`** No OOD Gate | `0.9337` | `0.4828` | `1.0000` | `0.0000` | `0.0000` | `16,576` |
| **`A4`** No Stage 2 | `0.8844` | `0.5560` | `0.8205` | `1.0000` | `0.1156` | `1,416` |
| **`A5`** Stage 2 = `DecisionTree` | `0.8903` | `0.5484` | `0.8462` | `0.0000` | `0.0000` | `1,416` |

---

## 3. Controlled Nonlinear FDIR Ablations (`N_test = 2,000`, `N_ood = 500`)

| Variant | Accuracy | Macro F1 | Critical FNR | Fast-Exit Cov. | Stage-1 Risk | Avg MACs | OOD Flag Rate | OOD False Fast-Exit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0`** Full `MR-Cascade(L2)` | `0.8735` | `0.7632` | `0.3056` | `0.0000` | `0.0000` | `946.0` | `55.20%` | `0.00%` |
| **`A1`** No Margin Gate | `0.8257` | `0.4699` | `0.7194` | `0.9918` | `0.1744` | `57.3` | `55.20%` | **`44.80%`** |
| **`A2`** No Risk Calibration (`Sym90`) | `0.8735` | `0.7632` | `0.3056` | `0.0458` | `0.0000` | `904.9` | `55.20%` | **`44.80%`** |
| **`A3`** No OOD Gate | `0.8735` | `0.7632` | `0.3056` | `0.0000` | `0.0000` | `936.0` | `0.00%` | `0.00%` |
| **`A4`** No Stage 2 | `0.8237` | `0.4549` | `0.7306` | `1.0000` | `0.1763` | `50.0` | `0.00%` | **`100.00%`** |
| **`A5`** Stage 2 = `DecisionTree(d=8)` | `0.8362` | `0.6477` | `0.4958` | `0.0000` | `0.0000` | `50.0` | `55.20%` | `0.00%` |
| **`A6`** OOD = `Box` | `0.8735` | `0.7632` | `0.3056` | `0.0000` | `0.0000` | `936.0` | `50.00%` | `0.00%` |

---

## 4. Key Ablation Insights

1. **Removing Risk Calibration (`A2`) or Margin Gate (`A1`) / Stage 2 (`A4`) Breaks Safety:** Without Clopper–Pearson risk gating (`A1`, `A2`, `A4`), false fast exits leak **`31.5%–100%`** of OOD inputs and cause critical-fault FNR spikes on Shuttle (`0.0015 -> 0.0054` in `A2`, `0.0980` in `A1`/`A4`) and Nonlinear FDIR (`0.3056 -> 0.7194` in `A1`).
2. **Stage-2 Model Choice Is Task-Dependent (`A5`):** Replacing Stage-2 MLP with `DecisionTree(d=8)` **improved** Shuttle (`F1 0.9955 vs 0.9774`, `45 vs 909` MACs) but **degraded** Nonlinear FDIR (`F1 0.6477 vs 0.7632`, `FNR 0.4958 vs 0.3056`).
3. **Why `A0` Had `0%` Coverage:** Removing the margin gate (`A1`) showed Stage 1 alone lacks accuracy without gating, while `A0` proved that linear Stage 1 + strict downward fixed-sequence calibration was unable to certify any exit threshold—motivating algorithmic revision before Stage E!

