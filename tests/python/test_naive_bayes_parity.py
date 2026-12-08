"""
test_naive_bayes_parity.py
Python-vs-C parity and zero-variance safeguard tests for M5 Gaussian Naive Bayes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.naive_bayes import GaussianNB

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.naive_bayes_converter import export_gaussian_nb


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


@pytest.mark.parametrize("n_classes", [2, 4])
def test_gaussian_nb_python_vs_c_parity(tmp_path: Path, n_classes: int) -> None:
    cli = find_eval_cli()
    assert cli is not None

    X, y = make_classification(
        n_samples=600,
        n_features=8,
        n_informative=6,
        n_redundant=0,
        n_classes=n_classes,
        random_state=300 + n_classes,
    )
    X = X.astype(np.float32)
    clf = GaussianNB().fit(X[:400], y[:400])

    artifact = export_gaussian_nb(clf, tmp_path, f"nb_c{n_classes}")
    assert artifact.obcml_path is not None

    X_test = X[400:]
    csv_path = tmp_path / "x_test.csv"
    out_path = tmp_path / "c_preds.csv"
    np.savetxt(csv_path, X_test, delimiter=",", fmt="%.9g")

    subprocess.run(
        [str(cli), "nb", str(artifact.obcml_path), str(csv_path), "1", str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    c_preds = np.loadtxt(out_path, dtype=np.int32)
    py_preds = clf.predict(X_test).astype(np.int32)
    assert np.array_equal(c_preds, py_preds)


def test_constant_feature_zero_variance_safeguard(tmp_path: Path) -> None:
    X = np.array([[1.0, 5.0], [2.0, 5.0], [10.0, 5.0], [11.0, 5.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.int32)
    clf = GaussianNB(var_smoothing=0.0).fit(X, y)
    artifact = export_gaussian_nb(clf, tmp_path, "nb_const_col")
    assert all(iv > 0.0 and np.isfinite(iv) for iv in artifact.inv_variances)

