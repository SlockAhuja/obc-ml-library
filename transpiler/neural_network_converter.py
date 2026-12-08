"""
neural_network_converter.py
Transpiles Scikit-learn MLPClassifier and MLPRegressor (up to 4 dense layers,
width <= 256) into OBCML v2 binary and static C header.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor

from transpiler.model_converter import (
    OBCML_FLAG_FLOAT32,
    OBCML_FORMAT_VERSION_V2,
    AlgorithmID,
    pack_obcml_binary,
    write_obcml_file,
)

MAX_NN_LAYERS = 4
MAX_NN_WIDTH = 256

SKLEARN_ACT_MAP = {
    "identity": 0,  # OBCML_ACT_LINEAR
    "relu": 1,      # OBCML_ACT_RELU
    "tanh": 2,      # OBCML_ACT_TANH
    "logistic": 3,  # OBCML_ACT_SIGMOID
    "softmax": 4,   # OBCML_ACT_SOFTMAX
}


class NNActivation(IntEnum):
    LINEAR = 0
    RELU = 1
    TANH = 2
    SIGMOID = 3
    SOFTMAX = 4


@dataclass(frozen=True)
class DenseLayerSpec:
    in_dim: int
    out_dim: int
    activation: NNActivation
    biases: List[float]
    weights: List[float]  # row-major [out_dim x in_dim]


@dataclass(frozen=True)
class NeuralNetExportArtifact:
    num_features: int
    num_classes: int  # 1 for regression; >= 2 for classification
    task_kind: int    # 0 = classification, 1 = regression
    layers: List[DenseLayerSpec]
    obcml_path: Optional[Path] = None
    header_path: Optional[Path] = None
    json_path: Optional[Path] = None
    binary_size_bytes: int = 0
    payload_crc32: int = 0


def extract_neural_network(est: object) -> NeuralNetExportArtifact:
    if isinstance(est, MLPClassifier):
        task_kind = 0
        classes = np.asarray(est.classes_)
        if not np.issubdtype(classes.dtype, np.integer):
            raise ValueError(f"Class labels must be integers, got {classes.dtype}.")
        expected = np.arange(len(classes), dtype=classes.dtype)
        if not np.array_equal(classes, expected):
            raise ValueError(f"Expected contiguous class labels {expected.tolist()}, got {classes.tolist()}.")
        num_classes = int(len(classes))
        if num_classes < 2 or num_classes > MAX_NN_WIDTH:
            raise ValueError(f"num_classes={num_classes} out of supported range [2, {MAX_NN_WIDTH}].")
        out_act_name = est.out_activation_
    elif isinstance(est, MLPRegressor):
        task_kind = 1
        num_classes = 1
        if est.n_outputs_ != 1:
            raise ValueError(f"Only single-target MLPRegressor is supported (got n_outputs_={est.n_outputs_}).")
        out_act_name = est.out_activation_
    else:
        raise TypeError(f"Expected MLPClassifier or MLPRegressor, got {type(est).__name__}.")

    if not hasattr(est, "coefs_") or not hasattr(est, "intercepts_"):
        raise ValueError("MLP estimator must be fitted before extraction.")

    num_layers = len(est.coefs_)
    if num_layers < 1 or num_layers > MAX_NN_LAYERS:
        raise ValueError(f"num_layers={num_layers} exceeds supported range [1, {MAX_NN_LAYERS}].")

    if est.activation not in SKLEARN_ACT_MAP:
        raise ValueError(f"Unsupported hidden activation '{est.activation}'.")
    if out_act_name not in SKLEARN_ACT_MAP:
        raise ValueError(f"Unsupported output activation '{out_act_name}'.")

    hidden_act = NNActivation(SKLEARN_ACT_MAP[est.activation])
    out_act = NNActivation(SKLEARN_ACT_MAP[out_act_name])

    num_features = int(est.coefs_[0].shape[0])
    if num_features <= 0 or num_features > MAX_NN_WIDTH:
        raise ValueError(f"num_features={num_features} out of supported range [1, {MAX_NN_WIDTH}].")

    layers: List[DenseLayerSpec] = []
    for l_idx, (W64, b64) in enumerate(zip(est.coefs_, est.intercepts_)):
        in_d, out_d = int(W64.shape[0]), int(W64.shape[1])
        if in_d > MAX_NN_WIDTH or out_d > MAX_NN_WIDTH:
            raise ValueError(f"Layer {l_idx} width ({in_d}->{out_d}) exceeds MAX_NN_WIDTH={MAX_NN_WIDTH}.")
        act = out_act if (l_idx + 1 == num_layers) else hidden_act

        b_f32 = np.asarray(b64, dtype=np.float64).astype(np.float32)
        # Transpose sklearn (in_dim, out_dim) -> row-major (out_dim, in_dim)
        w_f32 = np.asarray(W64, dtype=np.float64).T.reshape(-1).astype(np.float32)
        if not np.all(np.isfinite(b_f32)) or not np.all(np.isfinite(w_f32)):
            raise ValueError(f"Non-finite weights/biases in layer {l_idx}.")

        layers.append(
            DenseLayerSpec(
                in_dim=in_d,
                out_dim=out_d,
                activation=act,
                biases=[float(v) for v in b_f32],
                weights=[float(v) for v in w_f32],
            )
        )

    return NeuralNetExportArtifact(
        num_features=num_features,
        num_classes=num_classes,
        task_kind=task_kind,
        layers=layers,
    )


def serialize_neural_network_binary(
    artifact: NeuralNetExportArtifact,
    version: int = OBCML_FORMAT_VERSION_V2,
) -> bytes:
    sub_hdr = struct.pack("<II", len(artifact.layers), artifact.task_kind)
    desc_bytes = b"".join(
        struct.pack("<IIII", l.in_dim, l.out_dim, int(l.activation), 0)
        for l in artifact.layers
    )
    param_chunks = []
    for l in artifact.layers:
        vals = [np.float32(v) for v in l.biases] + [np.float32(v) for v in l.weights]
        param_chunks.append(struct.pack(f"<{len(vals)}f", *vals))
    payload = sub_hdr + desc_bytes + b"".join(param_chunks)
    return pack_obcml_binary(
        algorithm_id=AlgorithmID.NEURAL_NETWORK,
        num_features=artifact.num_features,
        num_classes=artifact.num_classes,
        payload=payload,
        flags=OBCML_FLAG_FLOAT32,
        version=version,
    )


def generate_neural_network_c_header(
    artifact: NeuralNetExportArtifact,
    symbol_prefix: str,
    feature_names: Optional[Sequence[str]] = None,
    class_names: Optional[Sequence[str]] = None,
) -> str:
    guard = f"{symbol_prefix.upper()}_MODEL_H"
    max_w = max([artifact.num_features] + [l.out_dim for l in artifact.layers])
    lines = [
        "/*",
        " * Auto-generated by obc-ml-library transpiler (Small Neural Network).",
        f" * Layers: {len(artifact.layers)}, Features: {artifact.num_features}, Classes/Out: {artifact.num_classes}",
        " * Do not edit manually.",
        " */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        '#include "obcml/neural_network.h"',
        "",
        f"#define {symbol_prefix.upper()}_NUM_LAYERS   {len(artifact.layers)}U",
        f"#define {symbol_prefix.upper()}_NUM_FEATURES {artifact.num_features}U",
        f"#define {symbol_prefix.upper()}_NUM_CLASSES  {artifact.num_classes}U",
        f"#define {symbol_prefix.upper()}_SCRATCH_CAP  {max_w}U",
        "",
    ]
    if feature_names:
        lines.append("/* Features: " + ", ".join(feature_names) + " */")
    if class_names:
        lines.append("/* Classes : " + ", ".join(f"{i}={c}" for i, c in enumerate(class_names)) + " */")
    if feature_names or class_names:
        lines.append("")

    for idx, l in enumerate(artifact.layers):
        lines.append(f"static const obcml_real_t {symbol_prefix}_l{idx}_biases[{l.out_dim}] = {{")
        for bi, b in enumerate(l.biases):
            comma = "," if bi + 1 < len(l.biases) else ""
            lines.append(f"    {b!r}f{comma}")
        lines.extend(["};", ""])

        lines.append(f"static const obcml_real_t {symbol_prefix}_l{idx}_weights[{len(l.weights)}] = {{")
        for wi, w in enumerate(l.weights):
            comma = "," if wi + 1 < len(l.weights) else ""
            lines.append(f"    {w!r}f{comma}")
        lines.extend(["};", ""])

    act_enum_names = {
        0: "OBCML_ACT_LINEAR",
        1: "OBCML_ACT_RELU",
        2: "OBCML_ACT_TANH",
        3: "OBCML_ACT_SIGMOID",
        4: "OBCML_ACT_SOFTMAX",
    }
    lines.append(f"static const obcml_dense_layer_t {symbol_prefix}_layers[{len(artifact.layers)}] = {{")
    for idx, l in enumerate(artifact.layers):
        comma = "," if idx + 1 < len(artifact.layers) else ""
        lines.append(
            f"    {{ {l.in_dim}U, {l.out_dim}U, {act_enum_names[int(l.activation)]}, "
            f"{symbol_prefix}_l{idx}_weights, {symbol_prefix}_l{idx}_biases }}{comma}"
        )
    lines.extend([
        "};",
        "",
        f"static inline obcml_status_t {symbol_prefix}_init(obcml_nn_model_t *model)",
        "{",
        "    return obcml_nn_init_static(",
        "        model,",
        f"        {symbol_prefix.upper()}_NUM_LAYERS,",
        f"        {symbol_prefix.upper()}_NUM_FEATURES,",
        f"        {symbol_prefix.upper()}_NUM_CLASSES,",
        f"        {symbol_prefix}_layers",
        "    );",
        "}",
        "",
        f"#endif /* {guard} */",
        "",
    ])
    return "\n".join(lines)


def export_neural_network(
    est: object,
    output_dir: str | Path,
    model_name: str,
    feature_names: Optional[Sequence[str]] = None,
    class_names: Optional[Sequence[str]] = None,
    version: int = OBCML_FORMAT_VERSION_V2,
) -> NeuralNetExportArtifact:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact = extract_neural_network(est)
    blob = serialize_neural_network_binary(artifact, version=version)
    crc32_val = struct.unpack_from("<I", blob, 20)[0]

    obcml_path = write_obcml_file(out_dir / f"{model_name}.obcml", blob)
    header_path = out_dir / f"{model_name}_model.h"
    header_path.write_text(
        generate_neural_network_c_header(artifact, model_name, feature_names, class_names),
        encoding="utf-8",
    )

    macs = sum(l.in_dim * l.out_dim for l in artifact.layers)
    json_path = out_dir / f"{model_name}.json"
    meta = {
        "format": f"OBCML-v{version}",
        "algorithm": "neural_network",
        "estimator": type(est).__name__,
        "task": "regression" if artifact.task_kind == 1 else "classification",
        "num_layers": len(artifact.layers),
        "num_features": artifact.num_features,
        "num_classes": artifact.num_classes,
        "total_macs": macs,
        "binary_size_bytes": len(blob),
        "payload_crc32": f"0x{crc32_val:08X}",
        "layers": [
            {"in_dim": l.in_dim, "out_dim": l.out_dim, "activation": l.activation.name}
            for l in artifact.layers
        ],
        "feature_names": list(feature_names) if feature_names else None,
        "class_names": list(class_names) if class_names else None,
    }
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return NeuralNetExportArtifact(
        num_features=artifact.num_features,
        num_classes=artifact.num_classes,
        task_kind=artifact.task_kind,
        layers=artifact.layers,
        obcml_path=obcml_path,
        header_path=header_path,
        json_path=json_path,
        binary_size_bytes=len(blob),
        payload_crc32=crc32_val,
    )

