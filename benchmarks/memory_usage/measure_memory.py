"""
measure_memory.py
Measures and reports model storage footprint (.obcml vs pickle) and
static runtime RAM/ROM footprint for transpiled models.
"""

from __future__ import annotations

import json
import pickle
import platform
import sys
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.decision_tree_demo.train_and_export import generate_telemetry_dataset
from transpiler.model_validator import load_obcml_decision_tree


def main() -> int:
    obcml_path = PROJECT_ROOT / "models" / "converted" / "telemetry_dt.obcml"
    if not obcml_path.exists():
        print(f"ERROR: {obcml_path} does not exist. Run train_and_export.py first.", file=sys.stderr)
        return 1

    decoded = load_obcml_decision_tree(obcml_path)
    obcml_bytes = obcml_path.stat().st_size

    # Train identical reference Scikit-learn model to measure pickle size for comparison
    X, y = generate_telemetry_dataset(n_samples=1600, seed=42)
    from sklearn.model_selection import train_test_split
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=42)
    clf.fit(X_train, y_train)
    pickle_bytes = len(pickle.dumps(clf))

    # C runtime struct footprint (64-bit host estimate: 5*4B + padding + 8B pointer = 32B, 32-bit target = 24B)
    node_bytes = decoded.num_nodes * 16
    report = {
        "environment": {
            "python_version": platform.python_version(),
            "machine": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
        },
        "model": {
            "num_features": decoded.header.num_features,
            "num_classes": decoded.header.num_classes,
            "num_nodes": decoded.num_nodes,
            "max_depth": decoded.max_depth,
        },
        "storage_bytes": {
            "obcml_binary": obcml_bytes,
            "obcml_header": 32,
            "obcml_dt_subheader": 16,
            "obcml_node_table": node_bytes,
            "sklearn_pickle_bytes": pickle_bytes,
            "compression_ratio_vs_pickle": round(pickle_bytes / obcml_bytes, 2),
        },
        "runtime_memory_estimate_bytes": {
            "node_table_bytes": node_bytes,
            "handle_struct_32bit_target": 24,
            "handle_struct_64bit_host": 32,
            "dynamic_heap_allocated": 0,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

