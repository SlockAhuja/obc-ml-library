"""
test_unified_transpiler.py
End-to-end tests for unified_transpiler.py across all 6 algorithm families,
including C parity verification, conversion reports, and unsupported-estimator errors.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transpiler.unified_transpiler import transpile_model


def find_eval_cli() -> Path:
    for p in (
        PROJECT_ROOT / "build" / "Release" / "obcml_eval_cli.exe",
        PROJECT_ROOT / "build" / "Debug" / "obcml_eval_cli.exe",
        PROJECT_ROOT / "build" / "obcml_eval_cli.exe",
        PROJECT_ROOT / "build" / "obcml_eval_cli",
    ):
        if p.is_file():
            return p
    raise FileNotFoundError("obcml_eval_cli not found.")


def test_unified_transpiler_all_six_algorithms(tmp_path: Path) -> None:
    cli = find_eval_cli()
    Xc, yc = make_classification(
        n_samples=400, n_features=6, n_informative=5, n_redundant=1, n_classes=3, random_state=77
    )
    Xc = Xc.astype(np.float32)
    Xr, yr = make_regression(n_samples=400, n_features=6, n_informative=5, noise=0.3, random_state=77)
    Xr = Xr.astype(np.float32)

    models = [
        ("dt", DecisionTreeClassifier(max_depth=4, random_state=42).fit(Xc[:300], yc[:300]), Xc[300:]),
        ("linreg", LinearRegression().fit(Xr[:300], yr[:300]), Xr[300:]),
        ("logreg", LogisticRegression(max_iter=1000, random_state=42).fit(Xc[:300], yc[:300]), Xc[300:]),
        ("lsvm", LinearSVC(max_iter=5000, random_state=42).fit(Xc[:300], yc[:300]), Xc[300:]),
        ("nb", GaussianNB().fit(Xc[:300], yc[:300]), Xc[300:]),
        ("nn", MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=300, random_state=42).fit(Xc[:300], yc[:300]), Xc[300:]),
    ]

    for name, est, Xv in models:
        rep = transpile_model(est, tmp_path / name, f"m_{name}", X_val=Xv, c_eval_cli=cli)
        assert Path(rep["obcml_path"]).is_file()
        assert Path(rep["header_path"]).is_file()
        assert Path(rep["conversion_report_path"]).is_file()
        if name == "dt":
            assert rep["format_version"] == 1
            assert rep["validation"]["python_reference_passed"] is True
        else:
            assert rep["format_version"] == 2
            assert rep["header_crc32"] is not None
            assert rep["validation"]["c_runtime_passed"] is True


def test_unified_transpiler_cli_and_unsupported_error(tmp_path: Path) -> None:
    Xc, yc = make_classification(n_samples=100, n_features=4, random_state=42)
    lr = LogisticRegression(max_iter=500).fit(Xc, yc)
    pkl_path = tmp_path / "lr.pkl"
    with open(pkl_path, "wb") as fp:
        pickle.dump(lr, fp)

    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "transpiler" / "unified_transpiler.py"), str(pkl_path), str(tmp_path / "out"), "lr_cli"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["algorithm_kind"] == "logistic_regression"

    rf = RandomForestClassifier(n_estimators=3, random_state=42).fit(Xc, yc)
    with pytest.raises(TypeError, match="Unsupported estimator"):
        transpile_model(rf, tmp_path, "bad_rf")


def test_static_headers_compile_and_match_binary_m2_to_m6(tmp_path: Path) -> None:
    import os
    import shutil

    gcc_bin = shutil.which("gcc") or (
        r"C:\msys64\ucrt64\bin\gcc.exe" if Path(r"C:\msys64\ucrt64\bin\gcc.exe").is_file() else None
    )
    if gcc_bin is None:
        pytest.skip("GCC not available for standalone static-header compilation test.")

    cli = find_eval_cli()
    Xc, yc = make_classification(
        n_samples=200, n_features=5, n_informative=4, n_redundant=1, n_classes=3, random_state=19
    )
    Xc = Xc.astype(np.float32)
    Xr, yr = make_regression(n_samples=200, n_features=5, n_informative=4, noise=0.2, random_state=19)
    Xr = Xr.astype(np.float32)

    m_linreg = transpile_model(LinearRegression().fit(Xr[:150], yr[:150]), tmp_path / "hdrs", "st_linreg")
    m_logreg = transpile_model(
        LogisticRegression(max_iter=500, random_state=19).fit(Xc[:150], yc[:150]), tmp_path / "hdrs", "st_logreg"
    )
    m_lsvm = transpile_model(
        LinearSVC(max_iter=3000, random_state=19).fit(Xc[:150], yc[:150]), tmp_path / "hdrs", "st_lsvm"
    )
    m_nb = transpile_model(GaussianNB().fit(Xc[:150], yc[:150]), tmp_path / "hdrs", "st_nb")
    m_nn = transpile_model(
        MLPClassifier(hidden_layer_sizes=(12, 6), max_iter=300, random_state=19).fit(Xc[:150], yc[:150]),
        tmp_path / "hdrs",
        "st_nn",
    )

    sample_c = ", ".join(f"{float(v)!r}f" for v in Xc[160])
    sample_r = ", ".join(f"{float(v)!r}f" for v in Xr[160])

    c_src = tmp_path / "hdrs" / "static_parity.c"
    c_src.write_text(
        f"""
#include <stdio.h>
#include "st_linreg_model.h"
#include "st_logreg_model.h"
#include "st_lsvm_model.h"
#include "st_nb_model.h"
#include "st_nn_model.h"

int main(void) {{
    const obcml_real_t xc[5] = {{ {sample_c} }};
    const obcml_real_t xr[5] = {{ {sample_r} }};

    obcml_linreg_model_t m_lin;
    obcml_logreg_model_t m_log;
    obcml_lsvm_model_t m_svm;
    obcml_nb_model_t m_nb;
    obcml_nn_model_t m_nn;

    obcml_real_t y_lin = 0.0f;
    int32_t c_log = 99, c_svm = 99, c_nb = 99, c_nn = 99;
    obcml_real_t scratch_a[ST_NN_SCRATCH_CAP];
    obcml_real_t scratch_b[ST_NN_SCRATCH_CAP];

    if (st_linreg_init(&m_lin) != OBCML_OK) return 1;
    if (st_logreg_init(&m_log) != OBCML_OK) return 2;
    if (st_lsvm_init(&m_svm) != OBCML_OK) return 3;
    if (st_nb_init(&m_nb) != OBCML_OK) return 4;
    if (st_nn_init(&m_nn) != OBCML_OK) return 5;

    if (obcml_linreg_predict(&m_lin, xr, 5U, &y_lin) != OBCML_OK) return 6;
    if (obcml_logreg_predict(&m_log, xc, 5U, &c_log) != OBCML_OK) return 7;
    if (obcml_lsvm_predict(&m_svm, xc, 5U, &c_svm) != OBCML_OK) return 8;
    if (obcml_nb_predict(&m_nb, xc, 5U, &c_nb) != OBCML_OK) return 9;
    if (obcml_nn_predict(&m_nn, xc, 5U, scratch_a, scratch_b, ST_NN_SCRATCH_CAP, &c_nn) != OBCML_OK) return 10;

    printf("%.9g %d %d %d %d\\n", (double)y_lin, (int)c_log, (int)c_svm, (int)c_nb, (int)c_nn);
    return 0;
}}
""",
        encoding="utf-8",
    )

    exe_path = tmp_path / "hdrs" / "static_parity.exe"
    env = os.environ.copy()
    gcc_dir = str(Path(gcc_bin).parent)
    if gcc_dir not in env.get("PATH", ""):
        env["PATH"] = gcc_dir + os.pathsep + env.get("PATH", "")

    sources = [
        str(c_src),
        str(PROJECT_ROOT / "src" / "core" / "memory_utils.c"),
        str(PROJECT_ROOT / "src" / "core" / "numeric_utils.c"),
        str(PROJECT_ROOT / "src" / "core" / "model_loader.c"),
        str(PROJECT_ROOT / "src" / "algorithms" / "linear_regression.c"),
        str(PROJECT_ROOT / "src" / "algorithms" / "logistic_regression.c"),
        str(PROJECT_ROOT / "src" / "algorithms" / "linear_svm.c"),
        str(PROJECT_ROOT / "src" / "algorithms" / "naive_bayes.c"),
        str(PROJECT_ROOT / "src" / "algorithms" / "neural_network.c"),
    ]
    comp = subprocess.run(
        [
            gcc_bin,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{PROJECT_ROOT / 'include'}",
            f"-I{tmp_path / 'hdrs'}",
            *sources,
            "-o",
            str(exe_path),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, f"GCC failed:\n{comp.stderr}\n{comp.stdout}"
    static_out = subprocess.run([str(exe_path)], capture_output=True, text=True, check=True).stdout.strip().split()
    st_lin = float(static_out[0])
    st_cls = [int(v) for v in static_out[1:]]

    # Compare against binary .obcml execution via obcml_eval_cli
    xc_csv = tmp_path / "hdrs" / "xc.csv"
    xr_csv = tmp_path / "hdrs" / "xr.csv"
    np.savetxt(xc_csv, Xc[160:161], delimiter=",", fmt="%.9g")
    np.savetxt(xr_csv, Xr[160:161], delimiter=",", fmt="%.9g")

    def run_bin(algo: str, obcml_p: str, csv_p: Path) -> str:
        out_f = tmp_path / "hdrs" / f"bin_{algo}.txt"
        subprocess.run([str(cli), algo, obcml_p, str(csv_p), "1", str(out_f)], check=True, capture_output=True)
        return out_f.read_text(encoding="utf-8").strip()

    bin_lin = float(run_bin("linreg", m_linreg["obcml_path"], xr_csv))
    assert abs(st_lin - bin_lin) <= 1e-6 * max(1.0, abs(bin_lin))
    bin_cls = [
        int(run_bin("logreg", m_logreg["obcml_path"], xc_csv)),
        int(run_bin("lsvm", m_lsvm["obcml_path"], xc_csv)),
        int(run_bin("nb", m_nb["obcml_path"], xc_csv)),
        int(run_bin("nn", m_nn["obcml_path"], xc_csv)),
    ]
    assert st_cls == bin_cls
