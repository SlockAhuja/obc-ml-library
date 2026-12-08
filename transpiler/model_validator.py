"""
model_validator.py
Independent binary decoder, pure-Python OBCML evaluator, and Scikit-learn
cross-validation utilities (including boundary threshold probes).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from transpiler.decision_tree_converter import (
    DT_NODE_STRUCT,
    DT_SUBHEADER_STRUCT,
    DTNodeRecord,
)
from transpiler.model_converter import (
    OBCML_FLAG_FLOAT32,
    AlgorithmID,
    OBCMLHeader,
    unpack_obcml_binary,
)


@dataclass(frozen=True)
class DecodedDecisionTree:
    header: OBCMLHeader
    num_nodes: int
    max_depth: int
    root_index: int
    nodes: List[DTNodeRecord]


def load_obcml_decision_tree(path: str | Path) -> DecodedDecisionTree:
    """Read and validate a .obcml Decision Tree binary independently from disk."""
    blob = Path(path).read_bytes()
    header, payload = unpack_obcml_binary(blob)

    if header.algorithm_id != int(AlgorithmID.DECISION_TREE):
        raise ValueError(f"Expected DECISION_TREE algorithm ID, got {header.algorithm_id}")
    if (header.flags & OBCML_FLAG_FLOAT32) == 0:
        raise ValueError("Missing float32 flag in OBCML header.")
    if len(payload) < DT_SUBHEADER_STRUCT.size:
        raise ValueError("Decision tree payload too small for subheader.")

    num_nodes, max_depth, root_index, _ = DT_SUBHEADER_STRUCT.unpack_from(payload, 0)
    expected_len = DT_SUBHEADER_STRUCT.size + num_nodes * DT_NODE_STRUCT.size
    if len(payload) != expected_len:
        raise ValueError(
            f"Decision tree payload size mismatch: expected {expected_len}, got {len(payload)}"
        )

    nodes: List[DTNodeRecord] = []
    offset = DT_SUBHEADER_STRUCT.size
    for idx in range(num_nodes):
        thresh, left, right, feat, cls = DT_NODE_STRUCT.unpack_from(payload, offset)
        offset += DT_NODE_STRUCT.size
        nodes.append(
            DTNodeRecord(
                node_id=idx,
                threshold=float(np.float32(thresh)),
                left_child=left,
                right_child=right,
                feature_index=feat,
                class_label=cls,
            )
        )

    if num_nodes == 0 or root_index >= num_nodes:
        raise ValueError("Invalid root_index or zero nodes.")

    return DecodedDecisionTree(
        header=header,
        num_nodes=num_nodes,
        max_depth=max_depth,
        root_index=root_index,
        nodes=nodes,
    )


def predict_decoded_tree(model: DecodedDecisionTree, X: np.ndarray) -> np.ndarray:
    """Pure-Python iterative evaluator matching src/algorithms/decision_tree.c."""
    X_f32 = np.asarray(X, dtype=np.float32)
    if X_f32.ndim != 2 or X_f32.shape[1] != model.header.num_features:
        raise ValueError(
            f"Expected shape (N, {model.header.num_features}), got {X_f32.shape}"
        )
    if not np.all(np.isfinite(X_f32)):
        raise ValueError("Non-finite input feature detected.")

    preds = np.empty(X_f32.shape[0], dtype=np.int32)
    for row_idx in range(X_f32.shape[0]):
        cur = model.root_index
        row = X_f32[row_idx]
        for _ in range(model.num_nodes):
            node = model.nodes[cur]
            if node.left_child == -1 and node.right_child == -1:
                preds[row_idx] = node.class_label
                break
            if float(row[node.feature_index]) <= float(np.float32(node.threshold)):
                cur = node.left_child
            else:
                cur = node.right_child
        else:
            raise RuntimeError("Cycle detected while evaluating decision tree.")
    return preds


def generate_boundary_probes(
    model: DecodedDecisionTree,
    base_sample: np.ndarray,
) -> np.ndarray:
    """Create feature vectors probing (tau - 1 ULP, tau, tau + 1 ULP) for every split."""
    base = np.asarray(base_sample, dtype=np.float32).copy()
    probes: List[np.ndarray] = []
    for node in model.nodes:
        if node.left_child != -1:
            tau = np.float32(node.threshold)
            for val in (
                np.nextafter(tau, np.float32(-np.inf)),
                tau,
                np.nextafter(tau, np.float32(np.inf)),
            ):
                sample = base.copy()
                sample[node.feature_index] = val
                probes.append(sample)
    if not probes:
        probes.append(base)
    return np.vstack(probes)


def validate_against_sklearn(
    obcml_path: str | Path,
    clf: DecisionTreeClassifier,
    X_test: np.ndarray,
    include_boundary_probes: bool = True,
) -> Tuple[bool, dict]:
    """Verify 100% agreement between Scikit-learn and decoded .obcml representation."""
    decoded = load_obcml_decision_tree(obcml_path)
    X_f32 = np.asarray(X_test, dtype=np.float32)

    if include_boundary_probes and len(X_f32) > 0:
        probes = generate_boundary_probes(decoded, X_f32[0])
        X_eval = np.vstack([X_f32, probes])
    else:
        X_eval = X_f32

    sk_preds = np.asarray(clf.predict(X_eval), dtype=np.int32)
    ob_preds = predict_decoded_tree(decoded, X_eval)

    mismatches = int(np.sum(sk_preds != ob_preds))
    total = int(len(X_eval))
    agreement = float(total - mismatches) / float(total) if total > 0 else 1.0

    report = {
        "total_samples": total,
        "test_samples": int(len(X_f32)),
        "boundary_probes": total - int(len(X_f32)),
        "mismatches": mismatches,
        "agreement": agreement,
        "num_nodes": decoded.num_nodes,
        "max_depth": decoded.max_depth,
        "binary_bytes": Path(obcml_path).stat().st_size,
    }
    return mismatches == 0, report

