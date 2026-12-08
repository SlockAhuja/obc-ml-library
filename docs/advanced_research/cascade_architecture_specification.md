# Cascade Architecture Specification — `MR-Cascade`

**Scope:** Complete end-to-end runtime pipeline, routing state machine, fault/edge-case semantics, and critical evaluation of Stage-2 model alternatives.

---

## 1. End-to-End Inference Pipeline

```
features[0..D-1]
      |
      v
[1. Input Validation] ----(NULL / dim mismatch / NaN / ±Inf)----> RETURN ERR (Fail-Safe)
      | (all finite)
      v
[2. Physical Range & Scaling] --> standardize x_tilde[0..D-1] into scratch_a
      |
      v
[3. Stage-1 Predictor] --> logits z1[0..C-1], class y1, second-best z_2nd
      |
      v
[4. Margin Evaluation] --> m = z1[y1] - z_2nd (check finiteness -> overflow guard)
      |
      v
[5. Risk Gate] ---------(tau[y1] < 0 or !finite or m < tau[y1])-----> [Escalate]
      | (m >= tau[y1])                                                    |
      v                                                                   |
[6. OOD Gate] ----------(phys_oob == 1 OR d_OOD > tau_OOD)--------------->+
      | (in-distribution)                                                 |
      v                                                                   v
[OUTCOME_STAGE1_FAST]                                              [7. Stage-2 Model]
Return (y1, stage=1, flag=IN_DIST)                                        |
                                                                          v
                                                            [OUTCOME_STAGE2_IN_DIST / OOD]
                                                            Return (y2, stage=2, flag=...)
```

*(Note on Gate Ordering: Evaluating **Risk Gate** before **OOD Gate** or **OOD Gate** before **Stage 1**? Notice OOD physical-bounds and $D$-dimensional $L_2^2$ cost $O(D)$, whereas Stage 1 costs $O(C D)$. Checking physical saturation bounds + $L_2^2$ OOD **immediately after standardization** allows skipping Stage 1 completely if a sample is already OOD—WAIT: only if we want Stage 2 directly! Even better, executing Stage 1 always costs at most $C \cdot D$ and gives `y1` for telemetry logging, OR evaluating OOD before Stage 1 saves $C \cdot D$ on OOD inputs! In the canonical spec, Stage 1 + Margin + Risk Gate + OOD Gate is evaluated cleanly; both orderings yield identical final class outputs and are benchmarked in `ablation_study_plan.md`.)*

---

## 2. Complete Enumeration of Routing Outcomes

Every call returns an explicit `obcml_status_t` plus a structured routing descriptor (`out_class`, `out_stage`, `out_route_flag`):

| Route Outcome | `status` Return | `out_stage` | `out_route_flag` | Condition |
|---|---|---|---|---|
| **R1. Validated Stage-1 Fast Exit** | `OBCML_OK` | `1` | `OBCML_ROUTE_FAST_EXIT` | Finite inputs, `phys_in_bounds == 1`, `d_OOD <= tau_OOD`, `tau[y1] >= 0`, `m >= tau[y1]` |
| **R2. Margin-Escalated Stage 2** | `OBCML_OK` | `2` | `OBCML_ROUTE_LOW_MARGIN` | Finite inputs, OOD pass, but `tau[y1]` disabled (`< 0` / `Inf`) or `m < tau[y1]` |
| **R3. OOD-Escalated Stage 2** | `OBCML_OK` | `2` | `OBCML_ROUTE_OOD_ESCALATED` | Finite inputs, `phys_in_bounds == 0` OR `d_OOD > tau_OOD` (telemetry flag warns OBC FDIR of out-of-distribution input!) |
| **R4. Input Validation Fault** | `OBCML_ERR_INVALID_INPUT` / `FEATURE_MISMATCH` / `NULL_POINTER` | `0` | `OBCML_ROUTE_REJECTED` | Missing/NULL buffer, wrong feature count, `NaN`, `+Inf`, or `-Inf` in input vector |
| **R5. Arithmetic Overflow Fault** | `OBCML_ERR_INVALID_INPUT` | `0` | `OBCML_ROUTE_OVERFLOW` | Extreme finite inputs (e.g. `1e38f`) causing intermediate dot-product/squared-distance overflow to `±Inf`/`NaN` |

---

## 3. Handling of Edge Cases & Critical Fault Classes

1. **Missing Values / `NaN` / `±Inf`:**
   - Standard `obcml_validate_features()` rejects any non-finite float prior to Stage 1 (`OBCML_ERR_INVALID_INPUT`). Missing sensor channels must be explicitly flagged or imputed upstream by the OBC telemetry preprocessor with deterministic fault codes—never silently passed as `NaN` or `0.0f`.
2. **Extreme Finite Values (`±FLT_MAX`, `FLT_MIN`, Subnormals):**
   - If squaring $\tilde{x}_j^2$ in `d_OOD` or accumulating Stage-1/Stage-2 MACs overflows IEEE-754 `float32` (`±Inf`), finiteness checks after Stage 1 / Stage 2 return `OBCML_ERR_INVALID_INPUT` rather than propagating `Inf - Inf = NaN` into `argmax`.
   - Physical range guard `[phys_min[j], phys_max[j]]` catches extreme out-of-range finite sensor values **before** squaring, preventing overflow in $L_2^2$ OOD distance and routing cleanly to Stage 2 (or fault flag).
3. **Boundary & Uncertain Inputs:**
   - Inputs within `±1 ULP` of `tau[y1]` or `tau_OOD` are deterministic in `float32`. Using calibrated `tau[y1] + eps_f32` ensures boundary ties escalate conservatively to Stage 2.
4. **Critical Fault Classes ($\mathcal{Y}_{\text{crit}}$):**
   - **Asymmetric Gate Rule:** For any `y1` belonging to $\mathcal{Y}_{\text{crit}}$, $\tau_{\text{crit}}$ may be set to `-1.0f` (disabled) so fault alarms are always confirmed by Stage 2, while $\tau_{\text{nom}}$ for `NOMINAL` is calibrated via Clopper–Pearson fixed-sequence testing (`R_crit <= alpha_nom`) so ambiguous faults do not exit prematurely as `NOMINAL`.

---

## 4. Critical Evaluation of Stage-2 Model Candidates

Is a **Compact 2–3 Layer MLP** always the best Stage-2 refiner? Not necessarily—it depends on the telemetry manifold and OBC constraints:

| Stage-2 Candidate | Strengths | Weaknesses | When Preferred |
|---|---|---|---|
| **Compact 2–3 Layer ReLU MLP** *(Default Stage 2)* | Smooth/oblique non-linear boundaries; compact continuous weights; no `exp()`/`sqrt()` when using ReLU | Higher MAC count; requires `2 * max(d_l)` static scratch RAM | Correlated, curved, or multi-modal sensor fault boundaries (`T2`, `T3`) |
| **Deep Decision Tree (M1 Engine)** | Zero MACs (`<=` comparisons only); `0` scratch RAM; easy Ada83 mapping | Axis-aligned steps bloat node table on oblique boundaries; poor probability/margin ranking | FPU-less OBCs where multiply-adds are slow in software and axes align well |
| **Radial-Basis / `ProtoNN` Prototype Classifier** | Captures localized fault clusters and natural distance-based OOD score | Requires `exp()` kernel (or LUT) and $O(P \cdot d)$ distance MACs | Small clustered fault regimes where prototypes are interpretable |
| **Kernel / Polynomial SVM (Fixed Degree-2)** | Strong quadratic boundaries | $O(N_{\text{sv}} \cdot D)$ scales poorly with support-vector count $N_{\text{sv}}$ | Rarely competitive vs. compact MLP on constrained SRAM |

**Decision:** Retain **Compact 2–3 Layer ReLU MLP** as the primary Stage-2 candidate for non-linear/oblique telemetry, and include **Deep Decision Tree** as an explicit Stage-2 ablation alternative in `ablation_study_plan.md` for FPU-free OBC scenarios.

