"""
test_neural_network_parity.py
Python-vs-C parity tests for M6 Small Neural Network (MLPClassifier + MLPRegressor,
ReLU / Tanh / Logistic hidden activations, Binary + Multiclass + Regression).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.neural_network import MLPClassifier, MLPRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.neural_network_converter import export_neural_network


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


@pytest.mark.parametrize(
    "n_classes,activation,hidden",
    [
        (2, "relu", (16, 8)),
        (4, "relu", (24, 12)),
        (3, "tanh", (16, 8)),
        (2, "logistic", (12,)),
    ],
)
def test_mlp_classifier_python_vs_c_parity(
    tmp_path: Path, n_classes: int, activation: str, hidden: tuple[int, ...]
) -> None:
    cli = find_eval_cli()
    assert cli is not None

    X, y = make_classification(
        n_samples=600,
        n_features=6,
        n_informative=5,
        n_redundant=1,
        n_classes=n_classes,
        random_state=400 + n_classes,
    )
    X = X.astype(np.float32)
    clf = MLPClassifier(hidden_layer_sizes=hidden, activation=activation, max_iter=300, random_state=42)
    clf.fit(X[:400], y[:400])

    artifact = export_neural_network(clf, tmp_path, f"nn_{activation}_c{n_classes}")
    assert artifact.obcml_path is not None

    X_test = X[400:]
    csv_path = tmp_path / "x_test.csv"
    out_path = tmp_path / "c_preds.csv"
    np.savetxt(csv_path, X_test, delimiter=",", fmt="%.9g")

    subprocess.run(
        [str(cli), "nn", str(artifact.obcml_path), str(csv_path), "1", str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    c_preds = np.loadtxt(out_path, dtype=np.int32)
    py_preds = clf.predict(X_test).astype(np.int32)
    agreement = float(np.mean(c_preds == py_preds))
    assert agreement >= 0.995


def test_mlp_regressor_python_vs_c_parity(tmp_path: Path) -> None:
    cli = find_eval_cli()
    assert cli is not None

    X, y = make_regression(n_samples=500, n_features=6, n_informative=5, noise=0.5, random_state=42)
    X = X.astype(np.float32)
    reg = MLPRegressor(hidden_layer_sizes=(16, 8), activation="relu", max_iter=400, random_state=42)
    reg.fit(X[:350], y[:350])

    artifact = export_neural_network(reg, tmp_path, "nn_reg")
    assert artifact.obcml_path is not None

    X_test = X[350:]
    csv_path = tmp_path / "x_test.csv"
    out_path = tmp_path / "c_preds.csv"
    np.savetxt(csv_path, X_test, delimiter=",", fmt="%.9g")

    subprocess.run(
        [str(cli), "nn_reg", str(artifact.obcml_path), str(csv_path), "1", str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    c_preds = np.loadtxt(out_path, dtype=np.float64)
    py_preds = reg.predict(X_test)
    rel_err = np.abs(c_preds - py_preds) / np.maximum(1.0, np.abs(py_preds))
    assert np.max(rel_err) < 1e-4


def test_too_deep_mlp_rejected() -> None:
    X, y = make_classification(n_samples=80, n_features=4, n_classes=2, random_state=42)
    clf = MLPClassifier(hidden_layer_sizes=(8, 8, 8, 8), max_iter=50, random_state=42).fit(X, y)
    # 4 hidden + 1 output = 5 dense layers > MAX_NN_LAYERS (4)
    with pytest.raises(ValueError, match="exceeds supported range"):
        export_neural_network(clf, Path("."), "too_deep")

