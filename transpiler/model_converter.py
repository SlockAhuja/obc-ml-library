"""
model_converter.py
Canonical OBCML v1 binary container encoder/decoder and algorithm registry.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Tuple

OBCML_MAGIC = b"OBCM"
OBCML_FORMAT_VERSION = 1
OBCML_FORMAT_VERSION_V1 = 1
OBCML_FORMAT_VERSION_V2 = 2
OBCML_HEADER_STRUCT = struct.Struct("<4sHHIIIIII")
OBCML_HEADER_BODY_28 = struct.Struct("<4sHHIIIII")
OBCML_HEADER_SIZE = 32
OBCML_FLAG_FLOAT32 = 0x00000001


class AlgorithmID(IntEnum):
    INVALID = 0
    DECISION_TREE = 1
    LINEAR_REGRESSION = 2
    LOGISTIC_REGRESSION = 3
    NAIVE_BAYES = 4
    LINEAR_SVM = 5
    NEURAL_NETWORK = 6


@dataclass(frozen=True)
class OBCMLHeader:
    format_version: int
    algorithm_id: int
    num_features: int
    num_classes: int
    payload_size: int
    payload_crc32: int
    flags: int
    reserved: int = 0
    header_crc32: int = 0


def compute_crc32(payload: bytes) -> int:
    """Compute IEEE 802.3 CRC-32 matching src/core/model_loader.c."""
    return zlib.crc32(payload) & 0xFFFFFFFF


def pack_obcml_binary(
    algorithm_id: AlgorithmID,
    num_features: int,
    num_classes: int,
    payload: bytes,
    flags: int = OBCML_FLAG_FLOAT32,
    version: int = OBCML_FORMAT_VERSION_V1,
) -> bytes:
    """Wrap an algorithm payload inside a CRC-32 protected OBCML v1 or v2 binary."""
    if num_features <= 0 or num_classes <= 0:
        raise ValueError("num_features and num_classes must be positive integers.")
    if not payload:
        raise ValueError("payload must be non-empty.")
    if version not in (OBCML_FORMAT_VERSION_V1, OBCML_FORMAT_VERSION_V2):
        raise ValueError(f"Unsupported OBCML version: {version}")

    payload_crc = compute_crc32(payload)
    if version == OBCML_FORMAT_VERSION_V1:
        header = OBCML_HEADER_STRUCT.pack(
            OBCML_MAGIC,
            OBCML_FORMAT_VERSION_V1,
            int(algorithm_id),
            num_features,
            num_classes,
            len(payload),
            payload_crc,
            flags,
            0,
        )
    else:
        if (flags & (~OBCML_FLAG_FLOAT32)) != 0:
            raise ValueError(f"Unsupported flags for OBCML v2: 0x{flags:08X}")
        hdr_28 = OBCML_HEADER_BODY_28.pack(
            OBCML_MAGIC,
            OBCML_FORMAT_VERSION_V2,
            int(algorithm_id),
            num_features,
            num_classes,
            len(payload),
            payload_crc,
            flags,
        )
        hdr_crc = compute_crc32(hdr_28)
        header = hdr_28 + struct.pack("<I", hdr_crc)
    return header + payload


def unpack_obcml_binary(blob: bytes) -> Tuple[OBCMLHeader, bytes]:
    """Decode and verify an OBCML v1 or v2 binary container."""
    if len(blob) < OBCML_HEADER_SIZE:
        raise ValueError(f"Binary too small ({len(blob)} bytes < {OBCML_HEADER_SIZE}).")

    (
        magic,
        format_version,
        algorithm_id,
        num_features,
        num_classes,
        payload_size,
        payload_crc32,
        flags,
        tail_word,
    ) = OBCML_HEADER_STRUCT.unpack_from(blob, 0)

    if magic != OBCML_MAGIC:
        raise ValueError(f"Invalid magic bytes: {magic!r}")
    if format_version not in (OBCML_FORMAT_VERSION_V1, OBCML_FORMAT_VERSION_V2):
        raise ValueError(f"Unsupported format version: {format_version}")
    if format_version == OBCML_FORMAT_VERSION_V2:
        expected_hdr_crc = compute_crc32(blob[:28])
        if tail_word != expected_hdr_crc:
            raise ValueError(
                f"Header CRC-32 mismatch: expected=0x{tail_word:08X}, actual=0x{expected_hdr_crc:08X}"
            )
    if len(blob) - OBCML_HEADER_SIZE != payload_size:
        raise ValueError(
            f"Payload size mismatch: header={payload_size}, actual={len(blob) - OBCML_HEADER_SIZE}"
        )

    payload = blob[OBCML_HEADER_SIZE:]
    actual_crc = compute_crc32(payload)
    if actual_crc != payload_crc32:
        raise ValueError(
            f"CRC-32 mismatch: expected=0x{payload_crc32:08X}, actual=0x{actual_crc:08X}"
        )

    header = OBCMLHeader(
        format_version=format_version,
        algorithm_id=algorithm_id,
        num_features=num_features,
        num_classes=num_classes,
        payload_size=payload_size,
        payload_crc32=payload_crc32,
        flags=flags,
        reserved=tail_word,
        header_crc32=tail_word if format_version == OBCML_FORMAT_VERSION_V2 else 0,
    )
    return header, payload


def write_obcml_file(path: str | Path, blob: bytes) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return out_path

