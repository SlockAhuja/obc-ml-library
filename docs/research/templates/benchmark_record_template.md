# Benchmark Record Template — OBC-ML Library

**Benchmark ID:** `BENCH-<ALGO>-<NNN>`  
**Date:** `YYYY-MM-DD`  
**Execution Domain:** `HOST_DESKTOP` | `TARGET_OBC` *(never mix or extrapolate across domains)*

---

## 1. Environment Specification

- **Platform / Processor:** `<e.g., Windows 11 x86_64 | LEON3 SPARC V8 @ XX MHz>`
- **Compiler & Flags:** `<exact compiler version, e.g., MSVC 19.51 Release /O2 | GCC 16.1 -ffreestanding -O2>`
- **Cache Condition:** `Warm-cache` | `Cold-cache` | `No cache (SRAM/PROM)`
- **Timer Source:** `<e.g., QueryPerformanceCounter | CLOCK_MONOTONIC | Target Cycle Counter>`

---

## 2. Latency & Throughput Measurements

| Pipeline Mode | Batch Size ($B$) | Trials × Iters × Samples | Min Latency | Median Latency | Mean Latency | Max Latency | Dispersion (IQR/Range) | Throughput (inf/s) |
|---|---|---|---|---|---|---|---|---|
| Sequential | `1` | | | | | | | |
| Batched | `<B>` | | | | | | | |
| Parallel *(if applicable)* | `<B>` | | | | | | | |
| Pipelined *(if applicable)* | `1` | | | | | | | |

---

## 3. Memory, Code Size & Power Footprint

| Component | Bytes | Measurement Source |
|---|---|---|
| `.obcml` Binary Size | | File size on disk |
| `*_model.h` `.rodata` Size | | `sizeof(nodes/weights)` / linker map |
| Runtime Handle + Scratch RAM | | `obcml_*_memory_footprint()` |
| Caller Staging Buffer (if binary-loaded) | | Application static array |
| Dynamic Heap Allocation | `0` | Verified static-only |
| Max Call-Stack Usage | | `-fstack-usage` / `TBD` |
| Compiled Core `.text` / `.data` / `.bss` | | `size` / linker `.map` |
| Energy per Inference | `N/A (Host)` | Physical power rail probe (Target OBC only) |

