# Dataset Assessment Report — Stage D

**Objective:** Evaluate dataset suitability, provenance, missingness, class balance, physical bounds metadata, and limitations without assuming a dataset is suitable merely because it is public.

---

## 1. Selected Datasets Overview

| Dataset | Domain & Origin | License | Raw Shape | Missing Values | Processed Features | Split (`50 / 25 / 25`) | SHA-256 Prefix |
|---|---|---|---|---:|---:|---|---|
| **Statlog Shuttle** | OpenML `data_id=40685` / UCI ML Repo (NASA Space Shuttle radiator/valve telemetry) | CC-BY / UCI Public | `(58,000, 9)` | `0` | `9` | `Train=28,963 / Cal=14,482 / Test=14,482` *(+73 real OOD)* | `fcd0174b18147548` |
| **UCI SECOM** | UCI ML Repo (`secom.data` / `secom_labels.data`, semiconductor sensor monitoring) | CC-BY 4.0 / UCI Public | `(1,567, 590)` | `41,951` (`4.54%`) | `474` *(Train-only median impute + drop const)* | `Train=783 / Cal=392 / Test=392` | `dde47f78de023045` |
| **Controlled Nonlinear FDIR** | Project synthetic generator (`loaders.py`) | MIT | `(8,000, 10)` | `0` | `10` | `Train=4,000 / Cal=2,000 / Test=2,000` *(+500 OOD)* | `c8459ffd110a8cf4` |

*(Regression note: Regression benchmarks belong to Milestone 2 Linear Regression and are intentionally excluded from `MR-Cascade` classification evaluation to avoid mixing regression and classification metrics.)*

---

## 2. Detailed Suitability & Limitation Analysis

### 2.1 Statlog Shuttle (Real Spacecraft Telemetry — Primary Real Benchmark)
- **Original Class Distribution (`58,000` rows):**
  - `1` (`Rad_Flow_Nominal`): `45,586` (`78.60%`)
  - `4` (`High`): `8,903` (`15.35%`)
  - `5` (`Bypass`): `3,267` (`5.63%`)
  - `3` (`Fpv_Open`): `171` (`0.29%`)
  - `2` (`Fpv_Close`): `50`, `7` (`Bpv_Open`): `13`, `6` (`Bpv_Close`): `10`
- **Experimental Partitioning:** Rare classes `(2, 6, 7)` (`73` samples total) lack enough samples for stratified 3-way splits (`10 / 4 = 2.5` samples!) and were isolated as a **genuine real unseen OOD fault evaluation set**. Remaining classes `{1, 4, 5, 3}` were mapped to `{0..3}` (`Train: [22793, 4451, 1633, 86]`, `Cal: [11396, 2226, 817, 43]`, `Test: [11397, 2226, 817, 42]`).
- **Physical Bounds Metadata:** No authoritative physical sensor bounds are published in OpenML/UCI metadata, so `phys_min/max` is disabled (`None`) rather than fabricated.
- **Key Suitability & Limitation:** Authentic NASA telemetry with heavy nominal dominance (`78.6%`) and severe imbalance (`0.29%` on `Fpv_Open`). However, Shuttle classes are largely axis-aligned/piecewise-linear (`DecisionTree(d=8)` reaches `99.96%`), making it a strong test for safety gating and tree vs. linear/MLP trade-offs rather than purely curved boundaries.

### 2.2 UCI SECOM (Real Sensor Fault Stress Test — Honest Limiting Case)
- **Class Distribution:** `1,463` (`93.36%`) Pass (`0`) vs. `104` (`6.64%`) Fail (`1`).
- **Preprocessing Discipline:** Contains `41,951` `NaN` entries across `590` features (including constant and all-`NaN` columns). Median imputation and zero-variance column filtering (`590 -> 474` features) were fit **strictly on `X_train`** to guarantee zero leakage.
- **Limitations (Why SECOM Stresses Statistical Calibration):**
  1. Only `392` calibration samples (`366` Pass, `26` Fail) — strictly **below** Clopper–Pearson $n_{\min} = 368$ at $\alpha=0.01, \delta=0.05$!
  2. High feature-to-sample ratio ($D=474, N_{\text{train}}=783$) creates strong overfitting risk for unregularized MLPs and high parameter counts (`> 66 KB`).

### 2.3 Controlled Nonlinear FDIR (Mathematical Stress Test — Used Alongside Real Data)
- **Design:** `8,000` samples, `10` features, `76%` correlated Nominal (`f0~f1`, `f2~-f3`) + `24%` nonlinear/anti-correlated faults (`Thermal_Curve`, `Power_AntiCorr`, `Attitude_Ring`), plus `500` OOD probes (`250` off-manifold correlation violations inside `[-3, 3]` marginal box + `250` far shifts) and synthetic physical limits (`±8.0`).
- **Suitability:** Specifically tests oblique/nonlinear Stage-2 advantage over trees/linear models, correlated OOD detection (`PCA-Res` vs. `Box`), and controlled drift degradation—never used as sole evidence.

