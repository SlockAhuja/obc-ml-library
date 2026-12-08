"""
test_transpiler_and_c_parity.py
Automated pytest suite covering:
  1. Numerical threshold floor-to-float32 exactness
  2. Binary container encoding, CRC-32 tampering detection, and round-trip decoding
  3. Multi-depth & multi-class Scikit-learn vs Python .obcml evaluator agreement
  4. End-to-end Python vs compiled C runtime prediction agreement (including boundary probes)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.decision_tree_converter import (
    export_decision_tree,
    float64_to_floor_float32,
)
from transpiler.model_converter import unpack_obcml_binary
from transpiler.model_validator import (
    generate_boundary_probes,
    load_obcml_decision_tree,
    predict_decoded_tree,
    validate_against_sklearn,
)


def find_c_bench_executable() -> Path | None:
    env_exe = os.environ.get("OBCML_BENCH_EXE")
    if env_exe and Path(env_exe).is_file():
        return Path(env_exe)

    candidates = [
        PROJECT_ROOT / "build" / "Release" / "obcml_dt_bench.exe",
        PROJECT_ROOT / "build" / "Debug" / "obcml_dt_bench.exe",
        PROJECT_ROOT / "build" / "obcml_dt_bench.exe",
        PROJECT_ROOT / "build" / "obcml_dt_bench",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def test_floor_float32_preserves_split_boundary() -> None:
    # Value between two adjacent float32s near 1.0
    a = np.float32(1.0)
    b = np.nextafter(a, np.float32(np.inf))
    mid_below_b = float(a) + 0.75 * (float(b) - float(a))  # float(np.float32(mid)) would round UP to b

    floored = float64_to_floor_float32(mid_below_b)
    assert floored == float(a)
    assert (float(a) <= floored) is (float(a) <= mid_below_b)
    assert (float(b) <= floored) is (float(b) <= mid_below_b)


def test_crc_tampering_detected(tmp_path: Path) -> None:
    X, y = make_classification(
        n_samples=200, n_features=4, n_informative=4, n_redundant=0, n_classes=3, random_state=7
    )
    clf = DecisionTreeClassifier(max_depth=3, random_state=7).fit(X, y)
    artifact = export_decision_tree(clf, tmp_path, "crc_test")
    assert artifact.obcml_path is not None

    raw = bytearray(artifact.obcml_path.read_bytes())
    raw[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC-32 mismatch"):
        unpack_obcml_binary(bytes(raw))


@pytest.mark.parametrize("max_depth", [1, 3, 5, 8])
def test_sklearn_vs_obcml_python_parity(tmp_path: Path, max_depth: int) -> None:
    X, y = make_classification(
        n_samples=500,
        n_features=6,
        n_informative=5,
        n_redundant=1,
        n_classes=4,
        random_state=100 + max_depth,
    )
    X = X.astype(np.float32)
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42).fit(X[:350], y[:350])
    artifact = export_decision_tree(clf, tmp_path, f"dt_d{max_depth}")
    assert artifact.obcml_path is not None

    ok, report = validate_against_sklearn(
        obcml_path=artifact.obcml_path,
        clf=clf,
        X_test=X[350:],
        include_boundary_probes=True,
    )
    assert ok, f"Mismatch detected at max_depth={max_depth}: {report}"
    assert report["agreement"] == 1.0


def test_end_to_end_python_vs_c_runtime_parity(tmp_path: Path) -> None:
    bench_exe = find_c_bench_executable()
    if bench_exe is None:
        pytest.fail("Compiled C binary obcml_dt_bench not found in build/. Build CMake project first.")

    X, y = make_classification(
        n_samples=600,
        n_features=8,
        n_informative=6,
        n_redundant=2,
        n_classes=4,
        random_state=2026,
    )
    X = X.astype(np.float32)
    clf = DecisionTreeClassifier(max_depth=6, random_state=42).fit(X[:400], y[:400])

    artifact = export_decision_tree(clf, tmp_path, "parity_dt")
    assert artifact.obcml_path is not None

    decoded = load_obcml_decision_tree(artifact.obcml_path)
    probes = generate_boundary_probes(decoded, X[400])
    X_eval = np.vstack([X[400:], probes]).astype(np.float32)

    csv_path = tmp_path / "eval_features.csv"
    np.savetxt(csv_path, X_eval, delimiter=",", fmt="%.9g")
    out_preds_path = tmp_path / "c_preds.csv"

    proc = subprocess.run(
        [str(bench_exe), str(artifact.obcml_path), str(csv_path), "0", "1", str(out_preds_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ns_per_inference=" in proc.stdout

    c_preds = np.loadtxt(out_preds_path, dtype=np.int32)
    sk_preds = np.asarray(clf.predict(X_eval), dtype=np.int32)
    py_obcml_preds = predict_decoded_tree(decoded, X_eval)

    assert np.array_equal(c_preds, sk_preds), "C runtime predictions differ from Scikit-learn!"
    assert np.array_equal(c_preds, py_obcml_preds), "C runtime predictions differ from Python OBCML!"


def test_exported_telemetry_model_c_parity(tmp_path: Path) -> None:
    bench_exe = find_c_bench_executable()
    if bench_exe is None:
        pytest.fail("Compiled C binary obcml_dt_bench not found in build/.")

    obcml_path = PROJECT_ROOT / "models" / "converted" / "telemetry_dt.obcml"
    test_csv = PROJECT_ROOT / "models" / "input" / "telemetry_test_sklearn_ref.csv"
    assert obcml_path.is_file(), "Run examples/decision_tree_demo/train_and_export.py first."
    assert test_csv.is_file(), "Run examples/decision_tree_demo/train_and_export.py first."

    out_preds_path = tmp_path / "telemetry_c_preds.csv"
    subprocess.run(
        [str(bench_exe), str(obcml_path), str(test_csv), "1", "10", str(out_preds_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    data = np.loadtxt(test_csv, delimiter=",", skiprows=1)
    sk_ref = data[:, -1].astype(np.int32)
    c_preds = np.loadtxt(out_preds_path, dtype=np.int32)
    assert np.array_equal(c_preds, sk_ref)


def test_constant_depth_zero_tree_c_parity(tmp_path: Path) -> None:
    bench_exe = find_c_bench_executable()
    assert bench_exe is not None

    X = np.array([[1.0, 2.0], [3.0, 4.0], [-5.0, 10.0]], dtype=np.float32)
    y = np.array([0, 0, 0], dtype=np.int32)
    clf = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y)
    assert clf.tree_.max_depth == 0
    assert clf.tree_.node_count == 1

    artifact = export_decision_tree(clf, tmp_path, "const_dt")
    assert artifact.obcml_path is not None

    csv_path = tmp_path / "const_x.csv"
    np.savetxt(csv_path, X, delimiter=",", fmt="%.9g")
    out_preds_path = tmp_path / "const_c_preds.csv"
    subprocess.run(
        [str(bench_exe), str(artifact.obcml_path), str(csv_path), "0", "1", str(out_preds_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    c_preds = np.loadtxt(out_preds_path, dtype=np.int32)
    assert np.array_equal(c_preds, clf.predict(X))


def test_deep_tree_and_extreme_values_c_parity(tmp_path: Path) -> None:
    bench_exe = find_c_bench_executable()
    assert bench_exe is not None

    X, y = make_classification(
        n_samples=1000, n_features=12, n_informative=10, n_redundant=2, n_classes=5, random_state=99
    )
    X = X.astype(np.float32)
    clf = DecisionTreeClassifier(max_depth=16, random_state=99).fit(X[:700], y[:700])
    artifact = export_decision_tree(clf, tmp_path, "deep_dt")
    assert artifact.obcml_path is not None

    extremes = np.vstack([
        np.full((1, 12), 1e30, dtype=np.float32),
        np.full((1, 12), -1e30, dtype=np.float32),
        np.zeros((1, 12), dtype=np.float32),
        np.full((1, 12), -0.0, dtype=np.float32),
    ])
    X_eval = np.vstack([X[700:], extremes]).astype(np.float32)
    csv_path = tmp_path / "deep_x.csv"
    np.savetxt(csv_path, X_eval, delimiter=",", fmt="%.9g")
    out_preds_path = tmp_path / "deep_c_preds.csv"

    subprocess.run(
        [str(bench_exe), str(artifact.obcml_path), str(csv_path), "0", "1", str(out_preds_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    c_preds = np.loadtxt(out_preds_path, dtype=np.int32)
    sk_preds = np.asarray(clf.predict(X_eval), dtype=np.int32)
    assert np.array_equal(c_preds, sk_preds)


def test_noncontiguous_class_labels_rejected() -> None:
    X = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
    y = np.array([1, 3, 5], dtype=np.int32)
    clf = DecisionTreeClassifier(random_state=42).fit(X, y)
    with pytest.raises(ValueError, match="contiguous"):
        export_decision_tree(clf, Path("."), "bad_labels")


