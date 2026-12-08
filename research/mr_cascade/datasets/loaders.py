"""
loaders.py
Reproducible dataset loaders with local caching, SHA-256 provenance,
and strict Train / Calibration / Locked-Test splitting (zero data leakage).
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, make_classification
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

CACHE_DIR = Path(__file__).resolve().parent / "cache"


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    source: str
    license_info: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_cal: np.ndarray
    y_cal: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: List[str]
    critical_classes: Tuple[int, ...]
    nominal_classes: Tuple[int, ...]
    phys_min: Optional[np.ndarray]
    phys_max: Optional[np.ndarray]
    raw_missing_count: int
    raw_shape: Tuple[int, int]
    sha256: str
    notes: str


def _sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()[:16]


def _three_way_stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    train_frac: float,
    cal_frac: float,
    test_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if abs((train_frac + cal_frac + test_frac) - 1.0) > 1e-9:
        raise ValueError("Split fractions must sum to 1.0.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(cal_frac + test_frac), random_state=seed, stratify=y
    )
    rel_test = test_frac / (cal_frac + test_frac)
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test, random_state=seed, stratify=y_temp
    )
    return X_train, y_train, X_cal, y_cal, X_test, y_test


def load_statlog_shuttle(
    seed: int = 42,
    holdout_ood_classes: Tuple[int, ...] = (2, 6, 7),
) -> Tuple[DatasetBundle, Optional[np.ndarray]]:
    """
    Load Statlog (Shuttle) dataset (OpenML ID 40685 / UCI ML Repo).
    Original labels: 1..7 (1=Rad Flow/Nominal, 2=Fpv Close, 3=Fpv Open,
    4=High, 5=Bypass, 6=Bpv Close, 7=Bpv Open).

    Classes with tiny counts or unseen fault modes (`holdout_ood_classes`,
    default (2, 6, 7): 50 + 10 + 13 = 73 samples) are optionally isolated as a
    genuine held-out OOD fault set so the in-distribution 4-class split
    {1->0 Nominal, 4->1 High, 5->2 Bypass, 3->3 Fpv_Open} has sufficient
    stratified counts across Train/Cal/Test while providing real unseen faults for OOD testing!
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / "statlog_shuttle_40685.npz"

    if cache_npz.exists():
        z = np.load(cache_npz)
        X_all = z["X"].astype(np.float64)
        y_orig = z["y"].astype(np.int32)
    else:
        ds = fetch_openml(data_id=40685, as_frame=True, parser="auto")
        X_all = ds.data.to_numpy(dtype=np.float64)
        y_orig = ds.target.astype(int).to_numpy(dtype=np.int32)
        np.savez_compressed(cache_npz, X=X_all, y=y_orig)

    ood_mask = np.isin(y_orig, holdout_ood_classes)
    X_ood_real = X_all[ood_mask] if np.any(ood_mask) else None

    in_mask = ~ood_mask
    X_in = X_all[in_mask]
    y_in_orig = y_orig[in_mask]

    # Map remaining classes cleanly to contiguous 0..C-1
    # {1: 0 (Rad_Flow/Nominal), 4: 1 (High), 5: 2 (Bypass), 3: 3 (Fpv_Open)}
    kept_order = [c for c in (1, 4, 5, 3) if c not in holdout_ood_classes]
    label_map = {orig: idx for idx, orig in enumerate(kept_order)}
    y_in = np.array([label_map[int(v)] for v in y_in_orig], dtype=np.int32)

    X_train, y_train, X_cal, y_cal, X_test, y_test = _three_way_stratified_split(
        X_in, y_in, 0.50, 0.25, 0.25, seed=seed
    )

    name_lookup = {1: "Rad_Flow_Nominal", 4: "High", 5: "Bypass", 3: "Fpv_Open"}
    class_names = [name_lookup[c] for c in kept_order]
    crit_classes = tuple(range(1, len(kept_order)))

    bundle = DatasetBundle(
        name="statlog_shuttle",
        source="OpenML data_id=40685 (UCI Statlog Shuttle / NASA Space Shuttle)",
        license_info="CC-BY / UCI Public Benchmark",
        X_train=X_train,
        y_train=y_train,
        X_cal=X_cal,
        y_cal=y_cal,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        critical_classes=crit_classes,
        nominal_classes=(0,),
        phys_min=None,  # No authoritative physical sensor bounds published in dataset metadata
        phys_max=None,
        raw_missing_count=0,
        raw_shape=X_all.shape,
        sha256=_sha256_arrays(X_all, y_orig),
        notes=(
            f"Isolated original classes {holdout_ood_classes} ({int(np.sum(ood_mask))} samples) "
            "as real unseen OOD fault evaluation set; in-distribution classes mapped to 0..3."
        ),
    )
    return bundle, X_ood_real


def load_uci_secom(seed: int = 42, drop_constant_cols: bool = True) -> DatasetBundle:
    """
    Load UCI SECOM dataset (1567 samples, 590 features, 41951 NaNs, labels {-1, +1}).
    Imputation and zero-variance column filtering are fit STRICTLY on X_train
    to prevent any data leakage into Calibration or Locked Test splits.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / "uci_secom.npz"

    if cache_npz.exists():
        z = np.load(cache_npz)
        X_raw = z["X"].astype(np.float64)
        y_raw = z["y"].astype(np.int32)
    else:
        with urllib.request.urlopen(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data",
            timeout=20,
        ) as r:
            x_txt = r.read().decode("utf-8")
        with urllib.request.urlopen(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data",
            timeout=20,
        ) as r:
            y_txt = r.read().decode("utf-8")
        X_df = pd.read_csv(io.StringIO(x_txt), sep=r"\s+", header=None)
        y_df = pd.read_csv(io.StringIO(y_txt), sep=r"\s+", header=None)
        X_raw = X_df.to_numpy(dtype=np.float64)
        y_raw = (y_df[0].to_numpy(dtype=np.int32) == 1).astype(np.int32)  # -1 -> 0 (Pass), +1 -> 1 (Fail)
        np.savez_compressed(cache_npz, X=X_raw, y=y_raw)

    raw_missing = int(np.isnan(X_raw).sum())
    X_tr_raw, y_train, X_cal_raw, y_cal, X_te_raw, y_test = _three_way_stratified_split(
        X_raw, y_raw, 0.50, 0.25, 0.25, seed=seed
    )

    # Fit imputer and constant-column mask strictly on Training split
    all_nan_train = np.all(np.isnan(X_tr_raw), axis=0)
    keep_cols = ~all_nan_train
    X_tr_f = X_tr_raw[:, keep_cols]
    X_cal_f = X_cal_raw[:, keep_cols]
    X_te_f = X_te_raw[:, keep_cols]

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_tr_f)
    X_cal = imputer.transform(X_cal_f)
    X_test = imputer.transform(X_te_f)

    if drop_constant_cols:
        stds = np.std(X_train, axis=0)
        non_const = stds > 1e-12
        X_train = X_train[:, non_const]
        X_cal = X_cal[:, non_const]
        X_test = X_test[:, non_const]

    return DatasetBundle(
        name="uci_secom",
        source="UCI Machine Learning Repository (SECOM Manufacturing Process)",
        license_info="CC-BY 4.0 / UCI Public Dataset",
        X_train=X_train,
        y_train=y_train,
        X_cal=X_cal,
        y_cal=y_cal,
        X_test=X_test,
        y_test=y_test,
        class_names=["Pass_Nominal", "Fail_Fault"],
        critical_classes=(1,),
        nominal_classes=(0,),
        phys_min=None,
        phys_max=None,
        raw_missing_count=raw_missing,
        raw_shape=X_raw.shape,
        sha256=_sha256_arrays(np.nan_to_num(X_raw, nan=-999999.0), y_raw),
        notes=(
            f"Raw dataset contains {raw_missing} NaNs across {X_raw.shape[1]} features. "
            f"Median imputer & constant-feature drop fit strictly on Train split "
            f"(retained {X_train.shape[1]} features)."
        ),
    )


def generate_controlled_nonlinear_fdir(seed: int = 42) -> Tuple[DatasetBundle, np.ndarray]:
    """
    Controlled synthetic nonlinear + correlated imbalanced telemetry dataset (8000 samples,
    10 features, 4 classes: 76% Nominal, 8% Thermal_Curve, 8% Power_Corr, 8% Attitude_Ring).
    Designed explicitly to stress nonlinear Stage-2 boundaries, correlated off-manifold OOD,
    and controlled drift sweeps alongside real datasets.
    """
    rng = np.random.default_rng(seed)
    n_total = 8000
    n_nom = 6080
    n_c1 = 640
    n_c2 = 640
    n_c3 = 640

    # Nominal: correlated base sensors (v_bus, i_solar, temp, gyro, st_err, wheel, + 4 aux)
    def make_nom(n: int) -> np.ndarray:
        z = rng.normal(0.0, 1.0, (n, 10))
        x = z.copy()
        # Inject strong correlation between f0 and f1, and f2 and f3
        x[:, 1] = 0.85 * x[:, 0] + 0.35 * z[:, 1]
        x[:, 3] = -0.75 * x[:, 2] + 0.40 * z[:, 3]
        return x

    X0 = make_nom(n_nom)
    y0 = np.zeros(n_nom, dtype=np.int32)

    # Class 1: Nonlinear quadratic thermal manifold overlapping near origin
    X1 = make_nom(n_c1)
    r1 = rng.uniform(1.5, 2.8, n_c1)
    ang1 = rng.uniform(0, 2 * np.pi, n_c1)
    X1[:, 2] = r1 * np.cos(ang1)
    X1[:, 4] = r1 * np.sin(ang1) + 0.4 * (X1[:, 2] ** 2)
    y1 = np.ones(n_c1, dtype=np.int32)

    # Class 2: Correlated power inversion (anti-correlated f0, f1)
    X2 = make_nom(n_c2)
    X2[:, 0] = rng.normal(1.2, 0.7, n_c2)
    X2[:, 1] = -0.9 * X2[:, 0] + rng.normal(0.0, 0.35, n_c2)
    y2 = np.full(n_c2, 2, dtype=np.int32)

    # Class 3: Nonlinear radial attitude fault ring
    X3 = make_nom(n_c3)
    r3 = rng.uniform(2.1, 3.3, n_c3)
    ang3 = rng.uniform(0, 2 * np.pi, n_c3)
    X3[:, 5] = r3 * np.cos(ang3)
    X3[:, 6] = r3 * np.sin(ang3)
    y3 = np.full(n_c3, 3, dtype=np.int32)

    X_all = np.vstack([X0, X1, X2, X3])
    y_all = np.concatenate([y0, y1, y2, y3])

    X_train, y_train, X_cal, y_cal, X_test, y_test = _three_way_stratified_split(
        X_all, y_all, 0.50, 0.25, 0.25, seed=seed
    )

    # Controlled OOD: 50% off-manifold correlated violation (inside [-3, 3] box!) + 50% far shift
    X_ood_corr = make_nom(250)
    X_ood_corr[:, 0] = rng.uniform(1.5, 2.4, 250)
    X_ood_corr[:, 1] = -rng.uniform(1.5, 2.4, 250)  # Inside marginal range, violates f0~f1!
    X_ood_corr[:, 2] = rng.uniform(1.5, 2.4, 250)
    X_ood_corr[:, 3] = rng.uniform(1.5, 2.4, 250)   # Inside marginal range, violates f2~-f3!

    X_ood_far = make_nom(250) + rng.choice([-4.5, 4.5], size=(250, 10))
    X_ood = np.vstack([X_ood_corr, X_ood_far])

    # Controlled synthetic physical limits (+/- 6 sigma of nominal)
    phys_min = np.full(10, -8.0, dtype=np.float64)
    phys_max = np.full(10, 8.0, dtype=np.float64)

    bundle = DatasetBundle(
        name="synthetic_nonlinear_fdir",
        source="Controlled Synthetic Generator (correlated + radial + quadratic manifolds)",
        license_info="MIT (Project Internal)",
        X_train=X_train,
        y_train=y_train,
        X_cal=X_cal,
        y_cal=y_cal,
        X_test=X_test,
        y_test=y_test,
        class_names=["Nominal", "Thermal_Curve", "Power_AntiCorr", "Attitude_Ring"],
        critical_classes=(1, 2, 3),
        nominal_classes=(0,),
        phys_min=phys_min,
        phys_max=phys_max,
        raw_missing_count=0,
        raw_shape=X_all.shape,
        sha256=_sha256_arrays(X_all, y_all),
        notes="Controlled mathematical stress benchmark (used alongside real datasets, never alone).",
    )
    return bundle, X_ood

