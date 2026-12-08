# OBC-ML Unified Offline Transpiler Specification

## 1. Overview
The offline transpiler ([unified_transpiler.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/transpiler/unified_transpiler.py) and algorithm-specific converters in `transpiler/`) converts trained Scikit-learn estimators offline into zero-dependency OBC-compatible artifacts:
1. `<model_name>.obcml` — CRC-protected binary container (`v1` for Decision Tree by default; `v2` for M2–M6).
2. `<model_name>_model.h` — Static C99 ROM array + `<model_name>_init(...)` helper for flash-resident deployment.
3. `<model_name>.json` — Normalized human-readable model inspection dump.
4. `<model_name>_conversion_report.json` — Provenance, container metadata, CRC checksums, and optional host validation results.

## 2. Supported Scikit-learn Estimators & Limits
| Algorithm Family | Supported Classes | Parameter / Topology Bounds | Default Container |
| --- | --- | --- | --- |
| Decision Tree | `DecisionTreeClassifier` | Non-empty tree, finite splits, labels `[0..C-1]` | `OBCML v1` |
| Linear Regression | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` | Single target (`1D coef_`), $1 \le D \le 32767$ | `OBCML v2` |
| Logistic Regression | `LogisticRegression` | $1 \le D \le 32767$, $2 \le C \le 256$, labels `[0..C-1]` | `OBCML v2` |
| Linear SVM | `LinearSVC`, binary `SVC(kernel='linear')` | $1 \le D \le 32767$, $2 \le C \le 256$, labels `[0..C-1]` | `OBCML v2` |
| Naive Bayes | `GaussianNB` | $1 \le D \le 32767$, $2 \le C \le 256$, finite var $> 0$, labels `[0..C-1]` | `OBCML v2` |
| Neural Network | `MLPClassifier`, `MLPRegressor` | Dense MLP, $1 \le L \le 4$, width $\le 256$, `identity/relu/tanh/logistic` | `OBCML v2` |

## 3. Unsupported Features & Explicit Rejections
- Ensemble tree models (`RandomForest*`, `GradientBoosting*`), non-linear kernel `SVC`, multiclass One-vs-One `SVC(kernel='linear')`, `DecisionTreeRegressor`, `MultinomialNB` / `CategoricalNB`, and MLPs with `> 4` weight layers or `> 256` neurons/features raise explicit `TypeError` or `ValueError` during transpilation.
- Non-contiguous or non-zero-indexed labels (e.g. `[-1, +1]` or `["NOMINAL", "FAULT"]` without integer mapping `[0..C-1]`) are rejected.
- Multi-target regressors (`n_outputs_ > 1` or `coef_.ndim > 1`) are rejected.

## 4. Endianness, Precision & Integrity Policy
- All binary scalars are encoded little-endian (`<`), independent of host architecture.
- All runtime weights/thresholds are converted from Scikit-learn `float64` to IEEE-754 `float32`; Decision Tree thresholds apply `floor_float32_preserving_le` so `(double)f32 <= original_f64` preserves `<=` branch semantics where adjacent.
- Every `.obcml` artifact embeds a `payload_crc32` (always) and `header_crc32` (`v2`) verified by `unpack_obcml_binary` and the C99 loader.
- Tool provenance recorded in `_conversion_report.json` (verified host stack: Python 3.12.10, scikit-learn, NumPy).

