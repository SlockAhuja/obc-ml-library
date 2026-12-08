# Mathematical & Numerical Correctness Audit — OBC-ML Library

**Audit Scope:** Decision Tree split semantics, `float64 -> float32` threshold conversion, IEEE-754 edge cases, feature indexing, class label handling, and Python-vs-C equivalence.

---

## Summary of Findings

| ID | Severity | Component / File | Finding Summary | Status |
|---|---|---|---|---|
| MATH-01 | **VERIFIED** | `transpiler/decision_tree_converter.py` (`float64_to_floor_float32`) | Floor-to-`float32` threshold rounding preserves exact `<=` split semantics for all finite `float32` inputs. | Verified |
| MATH-02 | **VERIFIED** | `src/algorithms/decision_tree.c`, `src/core/numeric_utils.c` | `NaN`, `+Inf`, `-Inf` inputs rejected prior to branching; `-0.0f <= +0.0f` and `x == tau` follow left child consistently. | Verified |
| MATH-03 | **LOW** | `transpiler/decision_tree_converter.py` (`float64_to_floor_float32`) | Theoretical boundary if `threshold_f64 < -FLT_MAX` (`-3.4028e38`): clamping to `-FLT_MAX` flips evaluation solely at `x == -FLT_MAX`. | Documented |
| MATH-04 | **LOW** | `transpiler/decision_tree_converter.py` (`extract_decision_tree`) | Requires contiguous integer class labels `0 .. C-1`; non-contiguous or string labels are rejected rather than remapped. | Verified (Fail-Fast) |
| MATH-05 | **MEDIUM** | `transpiler/model_validator.py` (`load_obcml_decision_tree`) | Python validator checks `root_index < num_nodes` and payload length, but does not re-verify per-node `feature_index`, `class_label`, or finite threshold invariants (C runtime does). | Open (Low risk; C runtime enforces) |

---

## Mathematical Verification Details

### MATH-01 [VERIFIED] — Proof of `float64 -> floor(float32)` Split Equivalence
In Scikit-learn (`sklearn.tree._tree`), `DecisionTreeClassifier.predict(X)` casts input matrix `X` to `np.float32` (`DTYPE`) while comparing against `float64` thresholds $\tau_{64}$ via `(double)x_32 <= tau_64`.

In [decision_tree_converter.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/transpiler/decision_tree_converter.py#L56-L78), `float64_to_floor_float32(tau_64)` computes:
$$\tau_{32} = \max \{ z \in \mathbb{F}_{32} : z \le \tau_{64} \}$$
for $|\tau_{64}| < \text{FLT\_MAX}$.

- If $x_{32} \le \tau_{32}$, then $(\text{float64})x_{32} \le (\text{float64})\tau_{32} \le \tau_{64}$ (both evaluate **left**).
- If $x_{32} > \tau_{32}$, since $\tau_{32}$ is the *largest* `float32` $\le \tau_{64}$, the next representable `float32` satisfies $x_{32} \ge \text{nextafter}(\tau_{32}, +\infty) > \tau_{64}$ (both evaluate **right**).

**Independent Test Evidence:**
- `test_floor_float32_preserves_split_boundary` constructs a midpoint where naive `np.float32()` rounds *up* across the split boundary and verifies `float64_to_floor_float32()` prevents the inversion.
- `test_audit_edge_cases` in [test_decision_tree.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/c/test_decision_tree.c#L379-L410) verifies exact `tau - 1 ULP`, `tau`, `tau + 1 ULP`, `-0.0f`, `FLT_MIN`, subnormals, `-FLT_MAX`, and `FLT_MAX` in C.
- End-to-end Python-vs-C parity passes `100%` across depths `0, 1, 3, 5, 6, 8, 16` plus ULP boundary probes and extreme magnitudes (`±1e30`, `±0.0`).

### MATH-02 [VERIFIED] — Non-Finite Telemetry Protection
- Scikit-learn (`>= 1.3`) supports missing `NaN` routing during fit/predict if trained with missing values, whereas `obcml_dt_predict()` explicitly rejects `NaN` and `±Inf` with `OBCML_ERR_INVALID_INPUT`.
- **Rationale:** On an onboard computer, `NaN` or `Inf` indicates a corrupted sensor/ADC reading or arithmetic fault; routing `NaN <= tau` (`false` in IEEE-754) silently into a valid nominal branch would mask a sensor failure. Explicit error return is the appropriate embedded safety behavior.

### MATH-03 [LOW] — Extreme Negative Threshold Clamping
- **Location:** [decision_tree_converter.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/transpiler/decision_tree_converter.py#L68-L72)
- **Explanation:** If `tau_64 < -FLT_MAX`, clamping to `-FLT_MAX` would yield `true` for `-FLT_MAX <= -FLT_MAX` whereas `(-FLT_MAX) <= tau_64` is `false`. Realistic sensor telemetry never produces `|tau| > 3.4e38`; nonetheless, raising an error if `abs(val) > f32_max` is cleaner than silent clamping.
- **Recommended Correction:** Reject `abs(val) > FLT_MAX` during transpilation in a future release.
