# OBCML Binary Model Format Specification (`v1` & `v2`)

## 1. Design Principles
- Fixed little-endian serialization for cross-platform host-to-OBC transfer.
- Unaligned/endian-safe byte decoding (`obcml_read_u32_le`, `obcml_read_i32_le`, `obcml_read_i16_le`, `obcml_read_f32_le` in [memory_utils.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/core/memory_utils.c)).
- Strict integrity verification before parameter decoding (`CRC-32 IEEE 802.3`, polynomial `0x04C11DB7` reflected as `0xEDB88320`).
- Backward compatibility between `OBCML v1` (Milestone 1 Decision Tree default) and `OBCML v2` (header-protected container used by Milestones 2–6).

## 2. Common 32-Byte Header Layout
Magic bytes (`0x00..0x03`): `'O'`, `'B'`, `'C'`, `'M'` (`0x4F, 0x42, 0x43, 0x4D`).

| Byte Offset | Size | Field | Description |
| --- | --- | --- | --- |
| `0x00..0x03` | 4 B | `magic` | ASCII `"OBCM"` |
| `0x04..0x05` | 2 B | `format_version` | `1` (`OBCML v1`) or `2` (`OBCML v2`) |
| `0x06..0x07` | 2 B | `algorithm_id` | `1`=DT, `2`=LinReg, `3`=LogReg, `4`=NB, `5`=LinearSVM, `6`=NeuralNet |
| `0x08..0x0B` | 4 B | `num_features` | Input vector dimensionality $D \ge 1$ |
| `0x0C..0x0F` | 4 B | `num_classes` | Output classes $C$ (or `1` for scalar regression) |
| `0x10..0x13` | 4 B | `payload_size` | Payload byte length (must equal `buf_len - 32`) |
| `0x14..0x17` | 4 B | `payload_crc32` | IEEE CRC-32 over `[0x20 .. 0x20 + payload_size - 1]` |
| `0x18..0x1B` | 4 B | `flags` | Bit `0` = `OBCML_FLAG_FLOAT32 (0x1)`; bits `1..31` must be `0` in `v2` |
| `0x1C..0x1F` | 4 B | `reserved_or_header_crc` | `v1`: reserved (`0`); **`v2`: CRC-32 over `[0x00 .. 0x1B]`** |

### Header Protection Difference (`v1` vs `v2`)
- **OBCML v1:** Retains M1 binary layout where `0x1C..0x1F` is reserved (`0`). Preserves existing M1 `telemetry_dt.obcml` artifacts untouched.
- **OBCML v2:** Computes `header_crc32 = crc32(header[0x00..0x1B])` at `0x1C..0x1F` and rejects non-zero unknown flag bits before inspecting any payload bytes, mitigating header field (`num_features`, `num_classes`, `flags`) tampering.

## 3. Algorithm Payload Layouts (All Little-Endian, Tightly Packed)

### `1` — Decision Tree (`OBCML_ALGO_DECISION_TREE`)
- **Sub-header (16 B):** `num_nodes` (`u32`), `max_depth` (`u32`), `root_index` (`u32`), `reserved` (`u32 = 0`).
- **Node array (`num_nodes * 16` B):** Each `obcml_dt_node_t` record is `threshold` (`f32`), `left_child` (`i32`), `right_child` (`i32`), `feature_index` (`i16`), `class_label` (`i16`).

### `2` — Linear Regression (`OBCML_ALGO_LINEAR_REGRESSION`)
- `intercept` (`f32`, 4 B), followed by `weights[num_features]` (`f32 * D`).
- Total payload bytes: `4 * (1 + D)`. (`num_classes = 1`).

### `3` — Logistic Regression (`OBCML_ALGO_LOGISTIC_REGRESSION`)
- Let `rows = (num_classes == 2) ? 1 : num_classes`.
- `biases[rows]` (`f32 * rows`), followed by row-major `weights[rows * num_features]` (`f32 * rows * D`).
- Total payload bytes: `4 * rows * (1 + D)`.

### `4` — Gaussian Naive Bayes (`OBCML_ALGO_NAIVE_BAYES`)
- `class_log_constants[C]` (`f32 * C`), followed by row-major `means[C * D]` (`f32 * C * D`), followed by row-major `inv_variances[C * D]` (`f32 * C * D`, strictly `> 0.0f`).
- Total payload bytes: `4 * C * (1 + 2 * D)`.

### `5` — Linear SVM (`OBCML_ALGO_LINEAR_SVM`)
- Same layout as Logistic Regression: `rows = (num_classes == 2) ? 1 : num_classes`.
- `biases[rows]` (`f32 * rows`), followed by row-major `weights[rows * num_features]` (`f32 * rows * D`).
- Total payload bytes: `4 * rows * (1 + D)`.

### `6` — Small Neural Network (`OBCML_ALGO_NEURAL_NETWORK`)
- **Header (8 B):** `num_layers` (`u32`, `1..4`), `task_kind` (`u32`: `0`=classification, `1`=regression).
- **Layer descriptors (`num_layers * 16` B):** Per layer `in_dim` (`u32`), `out_dim` (`u32`), `activation` (`u32`: `0=LINEAR`, `1=RELU`, `2=TANH`, `3=SIGMOID`, `4=SOFTMAX`), `reserved` (`u32 = 0`).
- **Layer weights/biases (sequential `l = 0 .. num_layers - 1`):** `biases[out_dim]` (`f32 * out_dim`), followed by row-major `weights[out_dim * in_dim]` (`f32 * out_dim * in_dim`).
