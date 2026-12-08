"""
train_and_export.py
Step 1-4 of Milestone 1:
  - Generates a reproducible synthetic spacecraft OBC telemetry health dataset
  - Trains a Scikit-learn DecisionTreeClassifier offline
  - Transpiles the trained model to .obcml binary, *_model.h, and .json
  - Saves test CSV and reference Scikit-learn predictions for C cross-validation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.decision_tree_converter import export_decision_tree
from transpiler.model_validator import validate_against_sklearn

FEATURE_NAMES = [
    "bus_voltage_v",
    "panel_current_a",
    "obc_temp_c",
    "gyro_rate_dps",
    "star_tracker_err_arcsec",
    "wheel_speed_rpm",
]

CLASS_NAMES = [
    "NOMINAL",
    "THERMAL_WARNING",
    "POWER_FAULT",
    "ATTITUDE_ANOMALY",
]


def generate_telemetry_dataset(
    n_samples: int = 1600,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a reproducible synthetic spacecraft OBC telemetry dataset.

    Classes:
      0 = NOMINAL
      1 = THERMAL_WARNING (elevated OBC temperature)
      2 = POWER_FAULT (under-voltage / low solar panel current)
      3 = ATTITUDE_ANOMALY (high gyro rate / star tracker error / wheel saturation)
    """
    rng = np.random.default_rng(seed)
    n_per_class = n_samples // 4

    # Class 0: NOMINAL
    x0 = np.column_stack([
        rng.normal(28.0, 0.4, n_per_class),     # bus_voltage_v
        rng.normal(4.5, 0.3, n_per_class),      # panel_current_a
        rng.normal(32.0, 4.0, n_per_class),     # obc_temp_c
        rng.normal(0.05, 0.02, n_per_class),    # gyro_rate_dps
        rng.normal(3.0, 1.0, n_per_class),      # star_tracker_err_arcsec
        rng.normal(1200.0, 200.0, n_per_class), # wheel_speed_rpm
    ])
    y0 = np.zeros(n_per_class, dtype=np.int32)

    # Class 1: THERMAL_WARNING
    x1 = np.column_stack([
        rng.normal(27.8, 0.5, n_per_class),
        rng.normal(4.3, 0.35, n_per_class),
        rng.normal(68.0, 5.5, n_per_class),
        rng.normal(0.06, 0.03, n_per_class),
        rng.normal(3.5, 1.2, n_per_class),
        rng.normal(1300.0, 220.0, n_per_class),
    ])
    y1 = np.ones(n_per_class, dtype=np.int32)

    # Class 2: POWER_FAULT
    x2 = np.column_stack([
        rng.normal(22.5, 1.1, n_per_class),
        rng.normal(1.6, 0.45, n_per_class),
        rng.normal(29.0, 5.0, n_per_class),
        rng.normal(0.07, 0.03, n_per_class),
        rng.normal(4.0, 1.5, n_per_class),
        rng.normal(1150.0, 250.0, n_per_class),
    ])
    y2 = np.full(n_per_class, 2, dtype=np.int32)

    # Class 3: ATTITUDE_ANOMALY
    x3 = np.column_stack([
        rng.normal(27.9, 0.45, n_per_class),
        rng.normal(4.2, 0.4, n_per_class),
        rng.normal(35.0, 4.5, n_per_class),
        rng.normal(1.85, 0.45, n_per_class),
        rng.normal(42.0, 10.0, n_per_class),
        rng.normal(4100.0, 450.0, n_per_class),
    ])
    y3 = np.full(n_per_class, 3, dtype=np.int32)

    X = np.vstack([x0, x1, x2, x3]).astype(np.float32)
    y = np.concatenate([y0, y1, y2, y3])

    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def save_csv(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ",".join(FEATURE_NAMES + ["label"])
    data = np.column_stack([X, y])
    fmt = ["%.7g"] * X.shape[1] + ["%d"]
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt=fmt)


def main() -> int:
    input_dir = PROJECT_ROOT / "models" / "input"
    converted_dir = PROJECT_ROOT / "models" / "converted"

    X, y = generate_telemetry_dataset(n_samples=1600, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    save_csv(input_dir / "telemetry_train.csv", X_train, y_train)
    save_csv(input_dir / "telemetry_test.csv", X_test, y_test)

    clf = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=4,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    sk_test_preds = clf.predict(X_test)
    acc = accuracy_score(y_test, sk_test_preds)

    # Save reference sklearn predictions (label column = sklearn prediction)
    save_csv(input_dir / "telemetry_test_sklearn_ref.csv", X_test, sk_test_preds)

    artifact = export_decision_tree(
        clf=clf,
        output_dir=converted_dir,
        model_name="telemetry_dt",
        feature_names=FEATURE_NAMES,
        class_names=CLASS_NAMES,
    )

    ok, report = validate_against_sklearn(
        obcml_path=artifact.obcml_path,
        clf=clf,
        X_test=X_test,
        include_boundary_probes=True,
    )

    summary = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_accuracy_vs_true": float(acc),
        "transpiler_validation": report,
        "binary_path": str(artifact.obcml_path),
        "header_path": str(artifact.header_path),
        "payload_crc32": f"0x{artifact.payload_crc32:08X}",
    }
    print(json.dumps(summary, indent=2))
    print("\nScikit-learn Test Classification Report:")
    print(classification_report(y_test, sk_test_preds, target_names=CLASS_NAMES, digits=4))

    if not ok:
        print("ERROR: Transpiled model failed Scikit-learn agreement check!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

