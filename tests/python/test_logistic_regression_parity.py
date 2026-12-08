"""
test_logistic_regression_parity.py
Python-vs-C parity tests for M3 Logistic Regression (binary and multiclass).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.logistic_regression_converter import export_logistic_regression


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


@pytest.mark.parametrize("n_classes", [2, 3, 5])
def test_logistic_regression_python_vs_c_parity(tmp_path: Path, n_classes: int) -> None:
    cli = find_eval_cli()
    assert cli is not None

    X, y = make_classification(
        n_samples=700,
        n_features=8,
        n_informative=6,
        n_redundant=2,
        n_classes=n_classes,
        random_state=100 + n_classes,
    )
    X = X.astype(np.float32)
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(X[:450], y[:450])

    artifact = export_logistic_regression(clf, tmp_path, f"logreg_c{n_classes}")
    assert artifact.obcml_path is not None

    X_test = X[450:]
    csv_path = tmp_path / "x_test.csv"
    out_path = tmp_path / "c_preds.csv"
    np.savetxt(csv_path, X_test, delimiter=",", fmt="%.9g")

    subprocess.run(
        [str(cli), "logreg", str(artifact.obcml_path), str(csv_path), "1", str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    c_preds = np.loadtxt(out_path, dtype=np.int32)
    py_preds = clf.predict(X_test).astype(np.int32)
    assert np.array_equal(c_preds, py_preds)

