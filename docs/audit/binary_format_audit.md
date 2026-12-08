# Binary Format Audit (`OBCML v1`) — OBC-ML Library

**Audit Scope:** `.obcml` 32-byte header layout, versioning, Decision Tree payload & 16-byte node layout, endianness, CRC-32 coverage, corrupt-file rejection, and binary-vs-static-header parity.

---

## Summary of Findings

| ID | Severity | Component / File | Finding Summary | Status |
|---|---|---|---|---|
| BIN-01 | **HIGH** | `src/core/model_loader.c`, `transpiler/model_converter.py` | **CRC-32 covers only the payload bytes**, leaving the 32-byte header (`num_features`, `num_classes`, `flags`, `algorithm_id`) unprotected against single-bit upsets (SEUs) or header corruption. | Open (Recommend fix in OBCML v2 to preserve v1 wire compatibility) |
| BIN-02 | **VERIFIED** | `src/core/model_loader.c`, `src/algorithms/decision_tree.c` | Endian-safe byte-by-byte little-endian decoding avoids alignment faults and endian mismatch across LE/BE integer layouts. | Verified |
| BIN-03 | **VERIFIED** | `src/algorithms/decision_tree.c`, `transpiler/decision_tree_converter.py` | Strict payload length check (`16 + 16 * num_nodes`), magic check, version check, `FLOAT32` flag check, and CRC-32 payload check. | Verified |
| BIN-04 | **VERIFIED** | `models/converted/telemetry_dt.obcml`, `telemetry_dt_model.h` | Binary-loaded node table and static ROM header node table are bit-for-bit identical (`memcmp == 0`). | Verified |
| BIN-05 | **LOW** | `docs/model_format.md`, `include/obcml/obcml.h` | `reserved` header and sub-header fields (`0`) are parsed/ignored rather than required to be `0` (`reserved == 0` enforcement optional). | Documented |

---

## Detailed Findings

### BIN-01 [HIGH] — Unprotected Header Metadata (CRC-32 Scope)
- **Location:** [model_loader.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/core/model_loader.c#L115-L118), [model_converter.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/transpiler/model_converter.py#L62-L73)
- **Explanation:** `payload_crc32` (header offset `0x14`) is computed exclusively over `&buf[32 .. 32 + payload_size - 1]`. Consequently, a single-event upset (SEU) or storage bit-flip in `num_features` (`0x08`) or `num_classes` (`0x0C`) that increases their value (e.g., `6 -> 14`) will pass CRC-32 verification and pass `obcml_dt_validate()` (since existing feature indices `< 6` remain `< 14`).
- **Recommended Correction:** Preserve `OBCML v1` as frozen for Milestone 1 host parity, and introduce `OBCML v2` (`format_version = 2`) where CRC-32 covers both header fields (`[0x00..0x13, 0x18..0x1F]` with CRC slot zeroed, or trailing CRC-32 over the entire `[0 .. end-4]` image).

### BIN-02 [VERIFIED] — Binary Layout & Endianness Independence
- **Header (`32` bytes):** `magic[4]`, `format_version(u16)`, `algorithm_id(u16)`, `num_features(u32)`, `num_classes(u32)`, `payload_size(u32)`, `payload_crc32(u32)`, `flags(u32)`, `reserved(u32)`. Matches [model_format.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/model_format.md).
- **Sub-header (`16` bytes):** `num_nodes(u32)`, `max_depth(u32)`, `root_index(u32)`, `reserved(u32)`.
- **Node Record (`16` bytes):** `threshold(f32)`, `left_child(i32)`, `right_child(i32)`, `feature_index(i16)`, `class_label(i16)`. Verified `sizeof(obcml_dt_node_t) == 16` with zero internal padding.
- **IEEE 802.3 CRC-32:** Verified against standard check vector `"123456789"` $\rightarrow$ `0xCBF43926` in C and `zlib.crc32` in Python.

### BIN-03 [VERIFIED] — Binary vs. Static ROM Header Parity
- **Files:** `examples/decision_tree_demo/main.c`, `models/converted/telemetry_dt_model.h`, `models/converted/telemetry_dt.obcml`
- **Verification:** `obcml_dt_demo.exe` loads both representations and verifies `memcmp(bin_model.nodes, rom_model.nodes, 7 * 16) == 0` as well as `400/400` identical predictions.
