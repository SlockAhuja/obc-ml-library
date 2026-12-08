# Accuracy & Numerical Validation Framework

**Objective:** Establish a strict, leakage-free, reproducible evaluation pipeline ensuring every ML model and C runtime variant meets prediction-quality and numerical-reliability requirements before optimization.

---

## 1. Reproducible Data Splitting & Anti-Leakage Protocol

1. **Three-Way Partition (Mandatory for Model Selection Studies M2–M6):**
   - **Training Set (e.g., 60%):** Used for parameter estimation ($\mathbf{w}, b, \boldsymbol{\mu}, \boldsymbol{\sigma}$, NN weights).
   - **Validation Set (e.g., 20%):** Used for hyperparameter tuning (regularization $\alpha/C$, tree depth, hidden layer width, quantization/LUT error tuning).
   - **Locked Holdout Test Set (e.g., 20%):** Immutable and touched **only once** for final reporting of a candidate model. Never used for threshold tuning or feature selection.
   - *(Note: M1 baseline telemetry dataset retains its frozen `1,200 / 400` train/test split for backward regression compatibility.)*
2. **Leakage Prevention Rules:**
   - Any feature scaler (`StandardScaler`, `MinMaxScaler`), imputer, or variance smoother **must be fitted exclusively on the Training Set** and then applied to Validation and Locked Test sets.
   - Stratified splitting (`stratify=y`) is mandatory for classification tasks; group/time-ordered splitting is mandatory whenever telemetry samples are temporally correlated.
3. **Reproducibility Provenance:**
   - Every experiment report must record: exact `random_state` / NumPy `Generator` seed, dataset identifier/hash, and exact versions of Python, NumPy, Scikit-learn, CMake, and C compiler(s).

---

## 2. Task-Appropriate Evaluation Metrics

### 2.1 Classification Tasks (DT, Logistic Regression, Naive Bayes, Linear SVM, MLP)
- **Overall Metrics:** Accuracy, Macro Precision, Macro Recall, Macro F1-score, Weighted F1-score.
- **Per-Class Confusion Matrix:** Full $C \times C$ matrix on Validation and Locked Test sets.
- **Ranking / Calibration Metrics (where scores/probabilities exist):**
  - **ROC-AUC** (Binary or One-vs-Rest Macro for multi-class).
  - **PR-AUC (Average Precision):** Mandatory whenever class imbalance exists (e.g., rare hardware faults).
- **Critical Fault Error Analysis (Mandatory):**
  - Explicitly report **False-Negative Rate (FNR)** for safety-critical fault/anomaly classes (missed fault risk: predicting `NOMINAL` during `POWER_FAULT` or `ATTITUDE_ANOMALY`).
  - Explicitly report **False-Positive Rate (FPR)** (spurious fault alarm triggering unnecessary safe-mode entry).

### 2.2 Regression Tasks (Linear Regression, MLP Regressor)
- **MAE (Mean Absolute Error):** $\frac{1}{M}\sum |y_i - \hat{y}_i|$ (typical error in physical units).
- **RMSE (Root Mean Squared Error):** $\sqrt{\frac{1}{M}\sum (y_i - \hat{y}_i)^2}$ (penalizes large deviations).
- **$R^2$ (Coefficient of Determination):** Explained variance relative to mean baseline.
- **Maximum Absolute Error:** $\max_i |y_i - \hat{y}_i|$ (worst-case point error bound critical for control loops).

---

## 3. Python-vs-C Numerical & Edge-Case Verification

Every C implementation must pass automated parity checks against the Python `float64` reference:

1. **Standard Test Set Parity:**
   - Classification: Class agreement (`%` and exact mismatch count) + score/logit `max_abs_err` and `mean_abs_err`.
   - Regression: `max_abs_err`, `rmse_diff`, and ULP deviation between Python reference and C `float32` outputs.
2. **Adversarial & Boundary Stress Suite:**
   - **Non-finite inputs:** `NaN` (quiet/signaling), `+Inf`, `-Inf` $\rightarrow$ C runtime must reject with `OBCML_ERR_INVALID_INPUT`.
   - **Extreme finite inputs:** `±FLT_MAX`, `±FLT_MIN`, IEEE-754 subnormals, `+0.0f`, `-0.0f`, `±1e30f` (checking for intermediate `float32` overflow to `Inf` inside dot products or exponentials!).
   - **Decision-boundary probes:** Points within `±1 ULP` of thresholds (DT) or hyperplanes ($\mathbf{w}^\top\mathbf{x}+b \approx 0$).
   - **Corrupt models & API contracts:** `NULL` pointers, feature count mismatch, invalid class indices, truncated `.obcml` buffers, CRC-32 bit flips.
3. **Unseen / Out-of-Distribution Generalization Check:**
   - Evaluate robustness on shifted telemetry noise (e.g., elevated sensor noise or mild drift) in addition to the locked test split to ensure models do not silently collapse under realistic orbital degradation.

