# Benchmark & Memory Audit — OBC-ML Library

**Audit Scope:** Review of originally reported `45.83 ns/inference`, `21.82M inferences/sec`, `144 B` runtime footprint, and `160 B` binary size.

---

## Summary of Findings

| ID | Severity | Component | Finding Summary | Resolution |
|---|---|---|---|---|
| BENCH-01 | **HIGH** | `benchmarks/execution_time/bench_decision_tree.c` | Reported `45.83 ns/inference` (`21.82M/s`) reflects **warm L1-cache desktop x86_64 execution** on a tiny 7-node tree (`112 B`) and `9.6 KB` feature buffer; cannot be extrapolated to an OBC processor. | Clarified in output (`note=host_warm_cache_timing`) & audit report |
| BENCH-02 | **MEDIUM** | `benchmarks/execution_time/bench_decision_tree.c` | Original benchmark used a single batch run (observed `45.83 ns` initially, `41.16 ns` on second run — `10.2%` jitter) with no dispersion stats and discarded return value inside timed loop. | **Fixed** (5-trial min/median/mean/max + checked return code) |
| BENCH-03 | **MEDIUM** | `src/platform/host/host_timer.c` | QPC `double` conversion had 53-bit precision loss risk on high-uptime Windows hosts. | **Fixed** (exact integer split) |
| BENCH-04 | **MEDIUM** | `benchmarks/memory_usage/measure_memory.py`, `obcml_dt_memory_footprint` | `144 B` only counts `obcml_dt_model_t` + `nodes[]` on 64-bit host; omits `.text` code (~3.5 KB), `.data` (~1 KB), stack frame, and caller's `.obcml` staging buffer; `24 B` 32-bit struct size is an analytical estimate. | Documented |
| BENCH-05 | **VERIFIED** | `models/converted/telemetry_dt.obcml` | `160 B` binary size (`32 B` header + `16 B` sub-header + `112 B` nodes) is exact and verified on disk. | Verified |

---

## Detailed Benchmark Methodology Review

### 1. Execution Time (`45.83 ns/inference` / `21.82M inf/s` -> Updated 5-Trial Median `45.73 ns`)
- **Compiler Optimization:** Built under MSVC `19.51.36248.0` `Release` (`/O2` default in CMake Release), where `obcml_dt_predict` lives in static library `obcml.lib` (no LTCG/whole-program inlining across `.lib` boundary unless `/GL` is enabled, so call overhead is preserved).
- **Cache & Working Set Bias:** `112 B` of tree nodes and `400 * 6 * 4 = 9,600 B` of input features reside inside L1 data cache across `25,000` iterations. Branch predictors also learn the 4-class telemetry pattern across tight repeated loops.
- **Timer Resolution:** Windows `QueryPerformanceCounter` typically runs at 10 MHz (100 ns tick). Measuring a single `10,000,000`-inference trial (~450 ms) amortizes timer call and tick quantization error well below `0.001%`, so timer resolution is adequate, **but** OS scheduling & CPU frequency scaling caused a `10.2%` swing between single runs (`45.83 ns` vs `41.16 ns`).
- **Updated 5-Trial Measurement (`obcml_dt_bench.exe`, 5 trials × 25,000 × 400 = 50,000,000 total inferences):**
  - `min_ns_per_inference`: `43.93 ns`
  - `median_ns_per_inference`: `45.73 ns` (`21,869,535 inferences/sec`)
  - `mean_ns_per_inference`: `47.27 ns`
  - `max_ns_per_inference`: `52.17 ns`
  - `total_elapsed_ms`: `2363.563 ms`
- **Interpretation:** Valid strictly as a **host x86_64 warm-cache baseline** demonstrating low algorithmic overhead (3 integer/float comparisons per sample on average). Not representative of cycle-accurate OBC WCET.

### 2. Memory Footprint (`144 B` Runtime / `160 B` Binary)
- **What IS Measured:**
  - `telemetry_dt.obcml` file on disk: **160 bytes** (exact).
  - `obcml_dt_memory_footprint(&model)` on 64-bit host: `sizeof(obcml_dt_model_t) (32 B) + 7 * sizeof(obcml_dt_node_t) (112 B) =` **144 bytes** (exact).
  - Compiled GCC `-ffreestanding -O2` object sections (`size`):
    - `.text`: `960 + 316 + 996 + 1304 = 3,576 bytes`
    - `.data`: `1,024 bytes` (`model_loader.o`)
    - `.bss`: `0 bytes`
- **What is Estimated / Excluded from `144 B`:**
  - `24 B` handle size for 32-bit target (`measure_memory.py`) is an analytical layout estimate (not measured with a 32-bit cross-compiler).
  - Static caller buffers (`node_storage[]`, `raw_blob[]`) and stack frames (`obcml_dt_load_from_buffer` holds a 32-byte `obcml_model_header_t` + locals) are not included in `144 B`.
  - When deploying via `telemetry_dt_model.h`, `112 B` sits in `.rodata`/PROM and only `32 B` (host) / `24 B` est. (32-bit) sits in RAM, eliminating the `160 B` `.obcml` staging buffer completely.
