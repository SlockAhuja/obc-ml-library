"""
run_all_benchmarks.py
Cross-algorithm host benchmark & static-header compilation verifier for M1..M6.
Uses Train / Val / Locked-Test splits and invokes compiled C Release binaries.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.unified_transpiler import transpile_model


def main() -> int:
    dt_bench = PROJECT_ROOT / "build" / "Release" / "obcml_dt_bench.exe"
    eval_cli = PROJECT_ROOT / "build" / "Release" / "obcml_eval_cli.exe"
    if not dt_bench.is_file() or not eval_cli.is_file():
        print("ERROR: Build Release targets first.", file=sys.stderr)
        return 1

    Xc, yc = make_classification(
        n_samples=1000, n_features=6, n_informative=5, n_redundant=1, n_classes=4, random_state=42
    )
    Xc = Xc.astype(np.float32)
    Xc_tr, Xc_tmp, yc_tr, yc_tmp = train_test_split(Xc, yc, test_size=0.4, random_state=42, stratify=yc)
    Xc_val, Xc_te, yc_val, yc_te = train_test_split(Xc_tmp, yc_tmp, test_size=0.5, random_state=42, stratify=yc_tmp)

    Xr, yr = make_regression(n_samples=1000, n_features=6, n_informative=5, noise=0.5, random_state=42)
    Xr = Xr.astype(np.float32)
    Xr_tr, Xr_tmp, yr_tr, yr_tmp = train_test_split(Xr, yr, test_size=0.4, random_state=42)
    Xr_val, Xr_te, yr_val, yr_te = train_test_split(Xr_tmp, yr_tmp, test_size=0.5, random_state=42)

    specs = [
        ("decision_tree", None, DecisionTreeClassifier(max_depth=5, random_state=42).fit(Xc_tr, yc_tr), Xc_te),
        ("linear_regression", "linreg", LinearRegression().fit(Xr_tr, yr_tr), Xr_te),
        ("logistic_regression", "logreg", LogisticRegression(max_iter=1000, random_state=42).fit(Xc_tr, yc_tr), Xc_te),
        ("linear_svm", "lsvm", LinearSVC(max_iter=5000, random_state=42).fit(Xc_tr, yc_tr), Xc_te),
        ("naive_bayes", "nb", GaussianNB().fit(Xc_tr, yc_tr), Xc_te),
        ("neural_network", "nn", MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=400, random_state=42).fit(Xc_tr, yc_tr), Xc_te),
    ]

    summary = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, cli_algo, est, X_test in specs:
            rep = transpile_model(est, tmp / name, name, X_val=X_test, c_eval_cli=eval_cli)
            csv_p = tmp / f"{name}_x.csv"
            np.savetxt(csv_p, X_test, delimiter=",", fmt="%.9g")

            latencies = []
            runtime_bytes = 0
            for _ in range(5):
                if name == "decision_tree":
                    proc = subprocess.run(
                        [str(dt_bench), rep["obcml_path"], str(csv_p), "0", "10000"],
                        capture_output=True, text=True, check=True,
                    )
                    m_ns = re.search(r"median_ns_per_inference=([0-9.]+)", proc.stdout)
                    m_rb = re.search(r"runtime_model_bytes=(\d+)", proc.stdout)
                else:
                    proc = subprocess.run(
                        [str(eval_cli), str(cli_algo), rep["obcml_path"], str(csv_p), "10000"],
                        capture_output=True, text=True, check=True,
                    )
                    m_ns = re.search(r"ns_per_inference=([0-9.]+)", proc.stdout)
                    m_rb = re.search(r"runtime_bytes=(\d+)", proc.stdout)
                assert m_ns and m_rb
                latencies.append(float(m_ns.group(1)))
                runtime_bytes = int(m_rb.group(1))

            latencies.sort()
            summary.append({
                "algorithm": name,
                "format_version": rep["format_version"],
                "binary_bytes": rep["binary_size_bytes"],
                "runtime_bytes": runtime_bytes,
                "min_ns": latencies[0],
                "median_ns": latencies[len(latencies) // 2],
                "max_ns": latencies[-1],
                "validation": rep["validation"],
            })

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

