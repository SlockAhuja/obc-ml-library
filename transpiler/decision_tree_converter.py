"""
decision_tree_converter.py
Transpiles a Scikit-learn DecisionTreeClassifier into:
  1. Compact CRC-32 protected .obcml binary format
  2. Static compile-time C header (*_model.h) for zero-I/O ROM deployment
  3. Human-readable JSON inspection file
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from transpiler.model_converter import (
    OBCML_FLAG_FLOAT32,
    AlgorithmID,
    pack_obcml_binary,
    write_obcml_file,
)

DT_SUBHEADER_STRUCT = struct.Struct("<IIII")
DT_NODE_STRUCT = struct.Struct("<fiihh")  # float32, int32, int32, int16, int16 = 16 bytes


@dataclass(frozen=True)
class DTNodeRecord:
    node_id: int
    threshold: float
    left_child: int
    right_child: int
    feature_index: int
    class_label: int


@dataclass(frozen=True)
class DTExportArtifact:
    num_features: int
    num_classes: int
    num_nodes: int
    max_depth: int
    root_index: int
    nodes: List[DTNodeRecord]
    obcml_path: Optional[Path] = None
    header_path: Optional[Path] = None
    json_path: Optional[Path] = None
    binary_size_bytes: int = 0
    payload_crc32: int = 0


def float64_to_floor_float32(val: float) -> float:
    """
    Convert an IEEE-754 float64 split threshold to the largest float32 <= val.

    Because scikit-learn casts input features X to float32 before evaluating
    `(float64)x <= threshold_f64`, rounding threshold_f64 toward -infinity
    on the float32 grid guarantees exact split equivalence:
        x_f32 <= floor_f32(threshold_f64)  <==>  (float64)x_f32 <= threshold_f64
    for every finite float32 input x_f32.
    """
    if not np.isfinite(val):
        raise ValueError(f"Non-finite threshold encountered: {val}")
    f32_max = float(np.finfo(np.float32).max)
    if val >= f32_max:
        return f32_max
    if val <= -f32_max:
        return -f32_max

    cand = np.float32(val)
    if float(cand) > val:
        cand = np.nextafter(cand, np.float32(-np.inf))
    return float(cand)


def extract_decision_tree(clf: DecisionTreeClassifier) -> DTExportArtifact:
    """Extract canonical flat node representation from a fitted DecisionTreeClassifier."""
    if not hasattr(clf, "tree_"):
        raise ValueError("DecisionTreeClassifier must be fitted before extraction.")

    tree = clf.tree_
    num_features = int(clf.n_features_in_)
    classes = np.asarray(clf.classes_)

    # Validate class labels are non-negative contiguous integers starting at 0.
    if not np.issubdtype(classes.dtype, np.integer):
        raise ValueError(f"Class labels must be integers, got {classes.dtype}.")
    expected_classes = np.arange(len(classes), dtype=classes.dtype)
    if not np.array_equal(classes, expected_classes):
        raise ValueError(
            f"Expected contiguous class labels {expected_classes.tolist()}, got {classes.tolist()}."
        )
    num_classes = int(len(classes))
    num_nodes = int(tree.node_count)
    max_depth = int(tree.max_depth)

    if num_features > 32767 or num_classes > 32767:
        raise ValueError("num_features and num_classes must fit in signed int16 (<= 32767).")

    nodes: List[DTNodeRecord] = []
    for i in range(num_nodes):
        left = int(tree.children_left[i])
        right = int(tree.children_right[i])
        if left == -1 and right == -1:
            class_idx = int(np.argmax(tree.value[i][0]))
            class_label = int(classes[class_idx])
            nodes.append(
                DTNodeRecord(
                    node_id=i,
                    threshold=0.0,
                    left_child=-1,
                    right_child=-1,
                    feature_index=-1,
                    class_label=class_label,
                )
            )
        else:
            feat = int(tree.feature[i])
            thresh = float64_to_floor_float32(float(tree.threshold[i]))
            nodes.append(
                DTNodeRecord(
                    node_id=i,
                    threshold=thresh,
                    left_child=left,
                    right_child=right,
                    feature_index=feat,
                    class_label=-1,
                )
            )

    return DTExportArtifact(
        num_features=num_features,
        num_classes=num_classes,
        num_nodes=num_nodes,
        max_depth=max_depth,
        root_index=0,
        nodes=nodes,
    )


def serialize_decision_tree_binary(artifact: DTExportArtifact) -> bytes:
    """Serialize extracted Decision Tree into OBCML v1 binary bytes."""
    sub_header = DT_SUBHEADER_STRUCT.pack(
        artifact.num_nodes,
        artifact.max_depth,
        artifact.root_index,
        0,
    )
    node_bytes = b"".join(
        DT_NODE_STRUCT.pack(
            np.float32(n.threshold),
            n.left_child,
            n.right_child,
            n.feature_index,
            n.class_label,
        )
        for n in artifact.nodes
    )
    payload = sub_header + node_bytes
    return pack_obcml_binary(
        algorithm_id=AlgorithmID.DECISION_TREE,
        num_features=artifact.num_features,
        num_classes=artifact.num_classes,
        payload=payload,
        flags=OBCML_FLAG_FLOAT32,
    )


def generate_c_header(
    artifact: DTExportArtifact,
    symbol_prefix: str,
    feature_names: Optional[Sequence[str]] = None,
    class_names: Optional[Sequence[str]] = None,
) -> str:
    """Emit a self-contained static C header representing the Decision Tree in ROM."""
    guard = f"{symbol_prefix.upper()}_MODEL_H"
    lines = [
        "/*",
        f" * Auto-generated by obc-ml-library transpiler (Decision Tree).",
        f" * Nodes: {artifact.num_nodes}, Max Depth: {artifact.max_depth}, "
        f"Features: {artifact.num_features}, Classes: {artifact.num_classes}",
        " * Do not edit manually.",
        " */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        '#include "obcml/decision_tree.h"',
        "",
        f"#define {symbol_prefix.upper()}_NUM_FEATURES {artifact.num_features}U",
        f"#define {symbol_prefix.upper()}_NUM_CLASSES  {artifact.num_classes}U",
        f"#define {symbol_prefix.upper()}_NUM_NODES    {artifact.num_nodes}U",
        f"#define {symbol_prefix.upper()}_MAX_DEPTH    {artifact.max_depth}U",
        f"#define {symbol_prefix.upper()}_ROOT_INDEX   {artifact.root_index}U",
        "",
    ]

    if feature_names:
        lines.append("/* Features: " + ", ".join(feature_names) + " */")
    if class_names:
        lines.append("/* Classes : " + ", ".join(f"{i}={c}" for i, c in enumerate(class_names)) + " */")
    if feature_names or class_names:
        lines.append("")

    lines.append(
        f"static const obcml_dt_node_t {symbol_prefix}_nodes[{artifact.num_nodes}] = {{"
    )
    for idx, n in enumerate(artifact.nodes):
        comma = "," if idx + 1 < len(artifact.nodes) else ""
        thresh_hex = struct.unpack("<I", struct.pack("<f", np.float32(n.threshold)))[0]
        lines.append(
            f"    {{ {n.threshold!r}f, {n.left_child}, {n.right_child}, "
            f"{n.feature_index}, {n.class_label} }}{comma} /* node {n.node_id} (0x{thresh_hex:08X}) */"
        )
    lines.extend([
        "};",
        "",
        f"static inline obcml_status_t {symbol_prefix}_init(obcml_dt_model_t *model)",
        "{",
        "    return obcml_dt_init_static(",
        "        model,",
        f"        {symbol_prefix.upper()}_NUM_FEATURES,",
        f"        {symbol_prefix.upper()}_NUM_CLASSES,",
        f"        {symbol_prefix.upper()}_NUM_NODES,",
        f"        {symbol_prefix.upper()}_MAX_DEPTH,",
        f"        {symbol_prefix.upper()}_ROOT_INDEX,",
        f"        {symbol_prefix}_nodes",
        "    );",
        "}",
        "",
        f"#endif /* {guard} */",
        "",
    ])
    return "\n".join(lines)


def export_decision_tree(
    clf: DecisionTreeClassifier,
    output_dir: str | Path,
    model_name: str,
    feature_names: Optional[Sequence[str]] = None,
    class_names: Optional[Sequence[str]] = None,
) -> DTExportArtifact:
    """Export a fitted DecisionTreeClassifier to .obcml, *_model.h, and .json files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact = extract_decision_tree(clf)
    blob = serialize_decision_tree_binary(artifact)
    crc32_val = struct.unpack_from("<I", blob, 20)[0]

    obcml_path = write_obcml_file(out_dir / f"{model_name}.obcml", blob)

    header_path = out_dir / f"{model_name}_model.h"
    header_text = generate_c_header(
        artifact,
        symbol_prefix=model_name,
        feature_names=feature_names,
        class_names=class_names,
    )
    header_path.write_text(header_text, encoding="utf-8")

    json_path = out_dir / f"{model_name}.json"
    meta: Dict[str, object] = {
        "format": "OBCML-v1",
        "algorithm": "decision_tree",
        "num_features": artifact.num_features,
        "num_classes": artifact.num_classes,
        "num_nodes": artifact.num_nodes,
        "max_depth": artifact.max_depth,
        "root_index": artifact.root_index,
        "binary_size_bytes": len(blob),
        "payload_crc32": f"0x{crc32_val:08X}",
        "feature_names": list(feature_names) if feature_names else None,
        "class_names": list(class_names) if class_names else None,
        "nodes": [asdict(n) for n in artifact.nodes],
    }
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return DTExportArtifact(
        num_features=artifact.num_features,
        num_classes=artifact.num_classes,
        num_nodes=artifact.num_nodes,
        max_depth=artifact.max_depth,
        root_index=artifact.root_index,
        nodes=artifact.nodes,
        obcml_path=obcml_path,
        header_path=header_path,
        json_path=json_path,
        binary_size_bytes=len(blob),
        payload_crc32=crc32_val,
    )

