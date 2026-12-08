# Statistical Calibration Validation Report — Stage D

**Procedure Audited:** `src/calibration.py` (`clopper_pearson_upper`, `minimum_calibration_samples`, `calibrate_per_class_thresholds`).  
**Configuration:** `fwer_delta = 0.05`, `alpha_nominal = 0.01`, `alpha_fault = 0.02`, `disable_critical_fault_exit = true`, `grid_size = 20`.

---

## 1. Minimum Sample Requirements & Observed Calibration Logs (Seed 42)

| Dataset | Class ID & Name | Critical? | $\delta/C$ | $n_{\min}$ Required | $n_{\text{pred, cal}}$ | Exit Enabled? | Outcome / Fallback Reason |
|---|---|---|---:|---:|---:|---|---|
| **Shuttle** | `0: Rad_Flow_Nominal` | No | `0.0125` | `437` | `11,499` | `False` | `No threshold achieved U_CP <= 0.0100` (5 outlier errors at `q=0.99` blocked fixed sequence at step 1) |
| **Shuttle** | `1: High`, `2: Bypass`, `3: Fpv_Open` | Yes | `0.0125` | `217` | `2,139 / 682 / 7` | `False` | `Critical fault exit disabled by safety policy` |
| **SECOM** | `0: Pass_Nominal` | No | `0.0250` | `368` | **`366`** | `False` | **`Insufficient calibration samples (n_pred=366 < n_min=368)`** |
| **SECOM** | `1: Fail_Fault` | Yes | `0.0250` | `183` | `23` | `False` | `Critical fault exit disabled by safety policy` |
| **Nonlinear FDIR** | `0: Nominal` | No | `0.0125` | `437` | `1,834` | `False` | `No threshold achieved U_CP <= 0.0100` (concentric fault overlap in linear logit space) |
| **Nonlinear FDIR** | `1..3` (Faults) | Yes | `0.0125` | `217` | `8 / 131 / 0` | `False` | `Critical fault exit disabled by safety policy` |

---

## 2. Calibration Validation Conclusions

1. **Exactness & FWER Unit Verification (`test_mr_cascade.py`):**
   - `clopper_pearson_upper(0, 300, 0.05)` matches analytical $1 - \delta^{1/n}$ to `< 1e-12`.
   - `minimum_calibration_samples` verified at exact $n_{\min}$ vs $n_{\min} - 1$ boundary.
   - Insufficient-sample fallback (`n_pred < n_min`), critical-fault disable, and fixed-sequence stop-on-first-failure all pass unit tests.
2. **Non-Monotonicity Failure Mode Discovered on Shuttle:**
   - Fixed-sequence downward testing (`tau_1 > tau_2 > ...`) preserves FWER without Bonferroni $\div G$ **only when empirical risk increases monotonically as $\tau$ decreases**.
   - On `statlog_shuttle`, linear extrapolation caused `k=5` errors in the top `115` margins (`err=4.35%`) while `tau >= 2.482` (`n=10,349`) had only `19` errors (`err=0.184%`, `U_CP < 0.004 << 0.01`). Thus strict top-down fixed-sequence testing was brittle to extreme-margin linear outliers.
   - **Required Algorithmic Revision:** Replace or supplement top-down fixed-sequence testing with (a) Bonferroni over a compact grid $G \le 10$ (evaluating all grid thresholds and picking the widest coverage passing `U_CP <= alpha_c` at `delta / (C * G)`, where `n_min` only increases modestly from `437` to `~660` for $G=10$!), AND/OR (b) non-linear Stage 1 / tighter OOD filtering of extreme-magnitude linear outliers!
3. **Distribution Drift Breakdown (Seed 42, `synthetic_nonlinear_fdir`):**
   - Under gradual covariate shift (`shift_sigma = 0.0 -> 3.0`), overall Stage-2 MLP accuracy degraded from `0.8660` (`0.0σ`) $\rightarrow$ `0.7025` (`0.5σ`) $\rightarrow$ `0.2590` (`1.0σ`) $\rightarrow$ `0.0780` (`3.0σ`), while the `L2` OOD gate escalated `0.85% -> 3.15% -> 23.5% -> 72.8% -> 98.5% -> 100.0%` of shifted samples as `ROUTE_OOD_ESCALATED`. Because `exit_enabled=False`, fast-exit selective risk stayed `0.0`, confirming that statistical guarantees do **not** survive non-i.i.d. shift without OOD escalation.

