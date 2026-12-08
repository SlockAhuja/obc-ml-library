"""
test_linear_svm_parity.py
Python-vs-C parity and unsupported-config tests for M4 Linear SVM.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.svm import SVC, LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.linear_svm_converter import export_linear_svm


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


@pytest.mark.parametrize("n_classes,cls_type", [(2, LinearSVC), (2, SVC), (4, LinearSVC)])
def test_linear_svm_python_vs_c_parity(tmp_path: Path, n_classes: int, cls_type: type) -> None:
    cli = find_eval_cli()
    assert cli is not None

    X, y = make_classification(
        n_samples=600,
        n_features=6,
        n_informative=5,
        n_redundant=1,
        n_classes=n_classes,
        random_state=200 + n_classes,
    )
    X = X.astype(np.float32)
    kw = {"kernel": "linear"} if cls_type is SVC else {"max_iter": 5000, "random_state": 42}
    clf = cls_type(**kw).fit(X[:400], y[:400])

    artifact = export_linear_svm(clf, tmp_path, f"lsvm_{cls_type.__name__}_c{n_classes}")
    assert artifact.obcml_path is not None

    X_test = X[400:]
    csv_path = tmp_path / "x_test.csv"
    out_path = tmp_path / "c_preds.csv"
    np.savetxt(csv_path, X_test, delimiter=",", fmt="%.9g")

    subprocess.run(
        [str(cli), "lsvm", str(artifact.obcml_path), str(csv_path), "1", str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    c_preds = np.loadtxt(out_path, dtype=np.int32)
    py_preds = clf.predict(X_test).astype(np.int32)
    assert np.array_equal(c_preds, py_preds)


def test_multiclass_svc_ovo_rejected() -> None:
    X, y = make_classification(n_samples=60, n_features=4, n_classes=3, n_informative=4, n_redundant=0, random_state=42)
    clf = SVC(kernel="linear").fit(X, y)
    with pytest.raises(ValueError, match="One-vs-One"):
        export_linear_svm(clf, Path("."), "bad_svc")

