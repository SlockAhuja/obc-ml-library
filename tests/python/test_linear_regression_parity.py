"""
test_linear_regression_parity.py
Tests for M2 Linear Regression transpiler, OBCML v2 header CRC protection,
and Python-vs-C numerical parity across LinearRegression and Ridge.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.linear_regression_converter import export_linear_regression
from transpiler.model_converter import unpack_obcml_binary


def find_eval_cli() -> Path | None:
    for p in (
        PROJECT_ROOT / "build" / "Release" / "obcml_eval_cli.exe",
        PROJECT_ROOT / "build" / "Debug" / "obcml_eval_cli.exe",
        PROJECT_ROOT / "build" / "obcml_eval_cli.exe",
        PROJECT_ROOT / "build" / "obcml_eval_cli",
    ):
        if p.is_file():
            return p
    return None


@pytest.mark.parametrize("est_cls", [LinearRegression, Ridge])
def test_linear_regression_python_vs_c_parity(tmp_path: Path, est_cls: type) -> None:
    cli = find_eval_cli()
    assert cli is not None, "obcml_eval_cli not built."

    X, y = make_regression(
        n_samples=600, n_features=8, n_informative=6, noise=0.5, random_state=42
    )
    X = X.astype(np.float32)
    est = est_cls().fit(X[:400], y[:400])

    artifact = export_linear_regression(est, tmp_path, f"linreg_{est_cls.__name__}")
    assert artifact.obcml_path is not None

    # Verify OBCML v2 header tamper detection
    raw = bytearray(artifact.obcml_path.read_bytes())
    hdr, _ = unpack_obcml_binary(bytes(raw))
    assert hdr.format_version == 2
    raw[8] ^= 0x01
    with pytest.raises(ValueError, match="Header CRC-32 mismatch"):
        unpack_obcml_binary(bytes(raw))

    X_test = np.vstack([
        X[400:],
        np.zeros((1, 8), dtype=np.float32),
        np.full((1, 8), -0.0, dtype=np.float32),
        np.full((1, 8), 1e12, dtype=np.float32),
        np.full((1, 8), -1e12, dtype=np.float32),
    ])
    csv_path = tmp_path / "x_test.csv"
    out_path = tmp_path / "c_preds.csv"
    np.savetxt(csv_path, X_test, delimiter=",", fmt="%.9g")

    subprocess.run(
        [str(cli), "linreg", str(artifact.obcml_path), str(csv_path), "1", str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    c_preds = np.loadtxt(out_path, dtype=np.float64)
    py_preds = est.predict(X_test)
    rel_err = np.abs(c_preds - py_preds) / np.maximum(1.0, np.abs(py_preds))
    assert np.max(rel_err) < 1e-5


def test_multi_target_linear_regression_rejected() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    Y = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    est = LinearRegression().fit(X, Y)
    with pytest.raises(ValueError, match="single-target"):
        export_linear_regression(est, Path("."), "bad")

