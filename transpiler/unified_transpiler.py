"""
unified_transpiler.py
Unified offline transpiler interface for all supported OBC-ML estimators:
  - DecisionTreeClassifier
  - LinearRegression, Ridge, Lasso, ElasticNet
  - LogisticRegression
  - LinearSVC, binary SVC(kernel='linear')
  - GaussianNB
  - MLPClassifier, MLPRegressor (<= 4 dense layers, width <= 256)

Provides estimator auto-detection, strict configuration validation,
normalized .obcml + *_model.h + JSON conversion report generation,
and binary-vs-Python reference validation.
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import sklearn
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from transpiler.decision_tree_converter import export_decision_tree
from transpiler.linear_regression_converter import export_linear_regression
from transpiler.linear_svm_converter import export_linear_svm
from transpiler.logistic_regression_converter import export_logistic_regression
from transpiler.model_converter import (
    OBCML_FORMAT_VERSION_V1,
    OBCML_FORMAT_VERSION_V2,
    unpack_obcml_binary,
)
from transpiler.model_validator import validate_against_sklearn
from transpiler.naive_bayes_converter import export_gaussian_nb
from transpiler.neural_network_converter import export_neural_network

SUPPORTED_ESTIMATORS = (
    DecisionTreeClassifier,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    LogisticRegression,
    LinearSVC,
    SVC,
    GaussianNB,
    MLPClassifier,
    MLPRegressor,
)


def identify_estimator_kind(est: object) -> str:
    if isinstance(est, DecisionTreeClassifier):
        return "decision_tree"
    if isinstance(est, (LinearRegression, Ridge, Lasso, ElasticNet)):
        return "linear_regression"
    if isinstance(est, LogisticRegression):
        return "logistic_regression"
    if isinstance(est, (LinearSVC, SVC)):
        return "linear_svm"
    if isinstance(est, GaussianNB):
        return "naive_bayes"
    if isinstance(est, (MLPClassifier, MLPRegressor)):
        return "neural_network"
    raise TypeError(
        f"Unsupported estimator type '{type(est).__name__}'. "
        f"Supported: {[cls.__name__ for cls in SUPPORTED_ESTIMATORS]}."
    )


def transpile_model(
    est: object,
    output_dir: str | Path,
    model_name: str,
    X_val: Optional[np.ndarray] = None,
    feature_names: Optional[Sequence[str]] = None,
    class_names: Optional[Sequence[str]] = None,
    format_version: Optional[int] = None,
    c_eval_cli: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Unified conversion pipeline:
      1. Identify estimator type & validate configuration
      2. Normalize & serialize to .obcml, *_model.h, and .json
      3. Verify binary header/CRC round-trip
      4. Optionally validate against Python reference on X_val (and C CLI if provided)
      5. Emit unified conversion report JSON
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = identify_estimator_kind(est)

    # Default DecisionTree to v1 unless explicitly overridden (preserves M1 compatibility)
    if format_version is None:
        ver = OBCML_FORMAT_VERSION_V1 if kind == "decision_tree" else OBCML_FORMAT_VERSION_V2
    else:
        ver = int(format_version)

    if kind == "decision_tree":
        assert isinstance(est, DecisionTreeClassifier)
        # Keep M1 decision_tree_converter untouched; pack_obcml_binary defaults to v1
        art = export_decision_tree(est, out_dir, model_name, feature_names, class_names)
        cli_algo = None
    elif kind == "linear_regression":
        art = export_linear_regression(est, out_dir, model_name, feature_names, version=ver)
        cli_algo = "linreg"
    elif kind == "logistic_regression":
        assert isinstance(est, LogisticRegression)
        art = export_logistic_regression(est, out_dir, model_name, feature_names, class_names, version=ver)
        cli_algo = "logreg"
    elif kind == "linear_svm":
        art = export_linear_svm(est, out_dir, model_name, feature_names, class_names, version=ver)
        cli_algo = "lsvm"
    elif kind == "naive_bayes":
        assert isinstance(est, GaussianNB)
        art = export_gaussian_nb(est, out_dir, model_name, feature_names, class_names, version=ver)
        cli_algo = "nb"
    else:
        art = export_neural_network(est, out_dir, model_name, feature_names, class_names, version=ver)
        cli_algo = "nn_reg" if isinstance(est, MLPRegressor) else "nn"

    assert art.obcml_path is not None
    blob = art.obcml_path.read_bytes()
    header, _ = unpack_obcml_binary(blob)

    val_summary: Dict[str, Any] = {"python_reference_checked": False, "c_runtime_checked": False}
    if X_val is not None and len(X_val) > 0:
        X_f32 = np.asarray(X_val, dtype=np.float32)
        if kind == "decision_tree":
            ok, rep = validate_against_sklearn(art.obcml_path, est, X_f32, include_boundary_probes=True)
            val_summary["python_reference_checked"] = True
            val_summary["python_reference_passed"] = ok
            val_summary["details"] = rep
        elif c_eval_cli is not None and cli_algo is not None:
            csv_p = out_dir / f"{model_name}_val_x.csv"
            out_p = out_dir / f"{model_name}_val_c_preds.csv"
            np.savetxt(csv_p, X_f32, delimiter=",", fmt="%.9g")
            subprocess.run(
                [str(c_eval_cli), cli_algo, str(art.obcml_path), str(csv_p), "1", str(out_p)],
                capture_output=True,
                text=True,
                check=True,
            )
            py_preds = est.predict(X_f32)
            if kind in ("linear_regression",) or isinstance(est, MLPRegressor):
                c_preds = np.loadtxt(out_p, dtype=np.float64)
                max_rel = float(np.max(np.abs(c_preds - py_preds) / np.maximum(1.0, np.abs(py_preds))))
                passed = max_rel < 1e-4
                val_summary["max_rel_error"] = max_rel
            else:
                c_preds = np.loadtxt(out_p, dtype=np.int32)
                agreement = float(np.mean(c_preds == np.asarray(py_preds, dtype=np.int32)))
                passed = agreement >= 0.995
                val_summary["c_vs_python_agreement"] = agreement
            val_summary["c_runtime_checked"] = True
            val_summary["c_runtime_passed"] = passed
            csv_p.unlink(missing_ok=True)
            out_p.unlink(missing_ok=True)

    report = {
        "transpiler": "obc-ml-library unified transpiler",
        "estimator_class": type(est).__name__,
        "algorithm_kind": kind,
        "format_version": header.format_version,
        "algorithm_id": header.algorithm_id,
        "num_features": header.num_features,
        "num_classes": header.num_classes,
        "binary_size_bytes": len(blob),
        "payload_crc32": f"0x{header.payload_crc32:08X}",
        "header_crc32": f"0x{header.header_crc32:08X}" if header.format_version == 2 else None,
        "obcml_path": str(art.obcml_path),
        "header_path": str(art.header_path),
        "metadata_json_path": str(art.json_path),
        "provenance": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "sklearn_version": sklearn.__version__,
        },
        "validation": val_summary,
    }
    report_path = out_dir / f"{model_name}_conversion_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["conversion_report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified OBC-ML offline model transpiler.")
    parser.add_argument("pickle_path", help="Path to fitted Scikit-learn .pkl model")
    parser.add_argument("output_dir", help="Directory for .obcml, *_model.h, and conversion report")
    parser.add_argument("model_name", help="Base name for generated artifacts and C symbols")
    parser.add_argument("--format-version", type=int, choices=[1, 2], default=None)
    args = parser.parse_args()

    with open(args.pickle_path, "rb") as fp:
        est = pickle.load(fp)
    rep = transpile_model(
        est=est,
        output_dir=args.output_dir,
        model_name=args.model_name,
        format_version=args.format_version,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
