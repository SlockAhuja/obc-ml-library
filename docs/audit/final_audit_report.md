# Independent Technical Audit — Final Report

**Project:** ISRO RESPOND 2026 (`RES-VSSC-2026-019`) — Lightweight ML Library for Onboard Computers  
**Milestone Audited:** Milestone 1 (Decision Tree Classifier + Transpiler + Core Runtime)  
**Audit Date:** 2026-12-08  

---

## 1. Executive Verdict

**Milestone 1 is READY to be frozen as a verified host-based research prototype**, subject to the explicit qualification boundaries documented below.

Independent inspection and execution confirm that the reported verification claims were accurate in substance, while uncovering **one HIGH binary-format hardening gap** (`BIN-01`: header metadata outside CRC-32 coverage, deferred to OBCML v2 to preserve v1 wire compatibility), **one HIGH benchmark interpretation caveat** (`BENCH-01`: warm L1-cache host timing cannot be extrapolated to OBC WCET), and **four real implementation/tooling defects** (`CODE-01`/`BENCH-03` timer precision, `CODE-02` `max_depth` validation, `CODE-03` CSV `NaN` row skipping, `CODE-04` `NULL` guards in read helpers, plus `BENCH-02` single-trial benchmark jitter) that were **corrected and re-verified** during this audit.

---

## 2. Independent Verification Summary (Post-Correction)

| Check | Result | Scope & Environment |
|---|---|---|
| CMake Configuration & Release Build | **SUCCESS** | CMake `Release` configuration, `MSBuild 18.8.2`, Windows SDK `10.0.28000.0`, MSVC `19.51.36248.0` (`/W4 /WX`) |
| GCC Freestanding Build | **PASS** (0 warnings) | GCC `16.1.0` (`-ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic`) on all core & algorithm C files + `test_decision_tree.c` |
| CTest (`ctest -C Release`) | **2 / 2 PASS** | `decision_tree_c_unit_tests`, `decision_tree_end_to_end_demo` |
| C Unit & Edge Suite (`obcml_dt_test.exe`) | **94 / 94 assertions PASS** | Expanded from 50 to 94 assertions (both MSVC and GCC) |
| Pytest Suite (`tests/python/test_transpiler_and_c_parity.py`) | **11 / 11 PASS** | Windows, Python `3.12.10`, `pytest 9.1.1` (depth 0, depths 1..16, extreme values, ULP probes, C parity) |
| Combined Test Cases Reported | **13 PASS** | `2/2` CTest + `11/11` Python tests |
| Demo End-to-End Parity (`obcml_dt_demo.exe`) | **400 / 400 PASS** | Binary `.obcml` vs static ROM `telemetry_dt_model.h` (`memcmp == 0`) vs Scikit-learn |
| Multi-Trial Benchmark (`obcml_dt_bench.exe`, 5 × 10M inf) | **45.73 ns median** | `min=43.93 ns`, `mean=47.27 ns`, `max=52.17 ns`, `21,869,535 inf/s` (warm-cache host) |

### Windows Host Verification Execution Note (2026-12-08)
- **Verified Environment:** Windows, Python `3.12.10`, `pytest 9.1.1`, `MSBuild 18.8.2`, CMake `Release` configuration, Windows SDK `10.0.28000.0`.
- **Execution Directory Root Cause:** An initial build/test failure occurred solely because commands were executed from the parent folder rather than inside `obc-ml-library/`. Executing from `obc-ml-library/` succeeded cleanly (`13` total test cases passed: `2/2` CTest + `11/11` pytest) with **no source-code correction required** to resolve that issue.
- **Qualification Reminder:** Host verification does not constitute MISRA C compliance or target OBC verification.

---

## 3. Consolidated Findings Register

- **HIGH:**
  - `BIN-01` (`model_loader.c`, `model_converter.py`): `payload_crc32` protects payload bytes only, not the 32-byte header (`num_features`, `num_classes`, `flags`). *Recommendation:* Cover header + payload in `OBCML v2`.
  - `BENCH-01` (`bench_decision_tree.c`): Host warm-cache timings (`45.73 ns`) do not represent target OBC performance. *Recommendation:* Run cycle-accurate or board-level benchmarks once VSSC target processor is confirmed.
- **MEDIUM:**
  - `CODE-01` / `BENCH-03` (`host_timer.c`): `double` QPC nanosecond overflow risk — **Fixed**.
  - `CODE-02` (`decision_tree.c`): `max_depth >= num_nodes` unvalidated — **Fixed** (`max_depth` check added; $O(1)$-space general cycle trade-off documented).
  - `CODE-03` (`host_io.c`): Alphabetic CSV header skip hid `NaN`/`Inf` rows — **Fixed**.
  - `BENCH-02` (`bench_decision_tree.c`): Single-trial benchmark jitter — **Fixed** (5-trial min/median/mean/max).
  - `ARCH-04` (`include/obcml/*.h`): M2–M6 headers are stubs only — **Open (Planned)**.
  - `MATH-05` (`model_validator.py`): Python loader checks fewer node invariants than C `obcml_dt_validate()` — **Open (Low risk)**.
  - `PORT-02`, `PORT-03`, `PORT-04`: Big-endian execution, formal MISRA C static analysis, and Ada83 toolchain validation remain unexecuted.
- **LOW:**
  - `CODE-04` (`model_loader.c`): `NULL` guards in `obcml_read_*_le` — **Fixed**.
  - `CODE-05`, `CODE-06`, `MATH-03`, `BIN-05`, `PORT-05`, `ARCH-05`, `ARCH-06`: Documented in individual audit reports.

---

## 4. Research-Quality Assessment

### What Is Technically Novel / Distinguished Engineering
1. **Exact `float64 -> floor(float32)` Threshold Quantization (`MATH-01`):** Mathematically guarantees zero split-boundary divergence from Scikit-learn across all finite `float32` inputs while halving node threshold storage.
2. **Dual Canonical Deployment (`.obcml` + `*_model.h`) with Bit-Exact Parity:** Supports both zero-I/O ROM deployment and buffer-loaded model updates under a single validated C99 engine.

### What Is Standard Engineering Implementation
- Flat index-based tree array representation, IEEE 802.3 bitwise CRC-32, byte-level little-endian deserialization, and CMake/pytest harness.

### What Can Be Claimed in a Research Paper Today
- A portable, freestanding C99 Decision Tree inference prototype with zero dynamic heap allocation, deterministic bounded traversal, and verified `100%` prediction agreement against Scikit-learn across synthetic telemetry and multi-depth stress tests on a desktop x86_64 host.
- Compact model storage (`160` bytes `.obcml` vs `1,814` bytes pickle for the 7-node telemetry tree) and measured compiled freestanding core object size (`3,576 B` `.text`, `1,024 B` `.data` under GCC 16.1 `-O2`).

### What Must NOT Be Claimed
- Space qualification, flight readiness, or compatibility with any specific ISRO/VSSC OBC processor.
- MISRA C compliance or Ada83 compatibility (no formal MISRA static analyzer or Ada83 compiler has been run).
- Embedded WCET or real-time predictability on target hardware based on x86_64 host timings.

---

## 5. Individual Audit Reports

- [architecture_audit.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/audit/architecture_audit.md)
- [code_quality_audit.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/audit/code_quality_audit.md)
- [numerical_correctness_audit.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/audit/numerical_correctness_audit.md)
- [binary_format_audit.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/audit/binary_format_audit.md)
- [embedded_portability_audit.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/audit/embedded_portability_audit.md)
- [benchmark_audit.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/audit/benchmark_audit.md)
