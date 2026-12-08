# C Code Quality & Safety Audit — OBC-ML Library

**Audit Scope:** Line-by-line inspection of `include/obcml/`, `src/core/`, `src/algorithms/`, and `src/platform/host/`.

---

## Summary of Findings

| ID | Severity | File & Function | Finding Summary | Resolution |
|---|---|---|---|---|
| CODE-01 | **MEDIUM** | `src/platform/host/host_timer.c` (`obcml_host_time_ns`) | `double` multiplication `(double)now.QuadPart * 1e9` loses precision past $2^{53}$ ticks on high-uptime Windows hosts. | **Fixed** (integer `sec`/`rem` split) |
| CODE-02 | **MEDIUM** | `src/algorithms/decision_tree.c` (`obcml_dt_validate`) | `model->max_depth` was stored without checking `max_depth < num_nodes`; multi-node cycles in hand-crafted unvalidated tables are caught at `predict()` rather than `validate()`. | **Partially Fixed** (`max_depth >= num_nodes` check added; O(1)-space cycle trade-off documented) |
| CODE-03 | **MEDIUM** | `src/platform/host/host_io.c` (`parse_csv_line`) | `isalpha(*p)` skipped any line starting with letters, silently hiding `NaN`/`Inf` telemetry rows; `strtol` lacked `ERANGE`/`INT32` bounds checks. | **Fixed** (header skip restricted to first non-empty line; `ERANGE` check added) |
| CODE-04 | **LOW** | `src/core/model_loader.c` (`obcml_read_*_le`) | Public little-endian read helpers lacked `src == NULL` guards against direct misuse. | **Fixed** (`NULL` check returns `0`) |
| CODE-05 | **LOW** | `src/core/memory_utils.c` (`obcml_memcpy_safe`) | Does not detect overlapping `dst`/`src` ranges (relies on non-overlapping contract). | Documented |
| CODE-06 | **LOW** | `src/algorithms/decision_tree.c` (`obcml_dt_memory_footprint`) | `sizeof(obcml_dt_model_t) + num_nodes * 16` lacks `size_t` overflow check if `num_nodes > ~268M` on 32-bit targets (unreachable via `load_from_buffer`). | Documented |
| CODE-07 | **VERIFIED** | `src/algorithms/decision_tree.c` (`obcml_dt_load_from_buffer`, `obcml_dt_predict`) | Overflow-safe payload size check, strict array bounds checks, `NaN`/`Inf` rejection, iterative stack-bounded loop, zero heap allocation. | Verified |

---

## Detailed Findings & Corrections

### CODE-01 [MEDIUM] — QPC Timestamp Precision Loss (`host_timer.c`)
- **Location:** [host_timer.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/platform/host/host_timer.c#L12-L31), `obcml_host_time_ns()`
- **Explanation:** Previously computed `((double)now.QuadPart * 1000000000.0) / (double)freq.QuadPart`. At a 10 MHz QPC frequency, `now.QuadPart * 10^9` exceeds $2^{53}$ after ~10.4 days of uptime, introducing sub-microsecond quantization jitter in IEEE-754 `double`.
- **Correction Applied:** Replaced with exact `uint64_t` quotient/remainder decomposition: `(ticks / hz) * 1000000000ULL + ((ticks % hz) * 1000000000ULL) / hz`.

### CODE-02 [MEDIUM] — Depth Metadata & Cycle Validation (`decision_tree.c`)
- **Location:** [decision_tree.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/decision_tree.c#L8-L66), `obcml_dt_validate()`
- **Explanation:**
  1. `obcml_dt_validate()` previously ignored `model->max_depth`, accepting corrupted headers claiming `max_depth >= num_nodes`.
  2. Multi-node cycles (e.g. `0 -> 1 -> 0` where `left_child != right_child`) passed `obcml_dt_validate()` because validating arbitrary graph acyclicity without assuming pre-order indexing requires $O(N)$ visited state (banned under zero-allocation / fixed-scratch design). `obcml_dt_predict()` guarantees termination via `for (step = 0U; step < model->num_nodes; ++step)` and returns `OBCML_ERR_CYCLE_DETECTED`.
- **Correction Applied:** Added `(model->max_depth >= model->num_nodes)` rejection in `obcml_dt_validate()`. Retained $O(1)$-space load validation + bounded runtime cycle guard; if strict pre-order DFS layout (`child > parent`) is enforced in OBCML v2, full acyclicity becomes $O(1)$ at load time.

### CODE-03 [MEDIUM] — Host CSV Header Skipping & Integer Parsing (`host_io.c`)
- **Location:** [host_io.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/platform/host/host_io.c#L59-L176), `parse_csv_line()`
- **Explanation:** Unconditional `isalpha(*p)` skipping caused any data row beginning with `NaN` or `Inf` to be silently discarded as a header row. Additionally, `strtol` lacked `errno == ERANGE` / `INT32` bounds verification, and line buffer is fixed at 4096 bytes.
- **Correction Applied:** Restricted alphabetic header skipping to the first non-empty line only (`allow_header`) and added `ERANGE` / `INT32_MIN..INT32_MAX` validation. Fixed `4096`-byte line buffer remains documented for host test CSVs.

### CODE-04 [LOW] — Unchecked `NULL` in Public Read Helpers (`model_loader.c`)
- **Location:** [model_loader.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/core/model_loader.c#L32-L78)
- **Explanation:** `obcml_read_u16_le`, `obcml_read_u32_le`, `obcml_read_i16_le`, `obcml_read_i32_le`, and `obcml_read_f32_le` are declared in public `obcml.h` without `NULL` pointer checks.
- **Correction Applied:** Added `if (src == NULL) { return 0; }` guards to all five helpers and added C unit assertions verifying `NULL` safety.

### CODE-07 [VERIFIED] — Pointer, Buffer, and Integer Overflow Safety
- **Files:** `src/algorithms/decision_tree.c`, `src/core/model_loader.c`, `src/core/numeric_utils.c`
- **Verification:**
  - `obcml_dt_load_from_buffer` checks `header.payload_size >= OBCML_DT_SUBHEADER_SIZE` before subtraction and checks `((size_t)header.payload_size - 16U) / 16U != (size_t)num_nodes` before multiplying `num_nodes * 16U`, preventing integer overflow on 32-bit `size_t`.
  - `obcml_dt_predict` checks `NULL` pointers, `num_features == model->num_features`, IEEE-754 finiteness on every feature before branching, and `next_idx` bounds before every node step.
  - Type punning avoids strict-aliasing UB by using `obcml_memcpy_safe()` rather than pointer casts.
