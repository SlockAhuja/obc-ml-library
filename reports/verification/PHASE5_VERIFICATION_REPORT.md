# Phase 5 Consolidated Verification & Benchmark Record

**Recorded At:** 2026-12-08T11:30:46+05:30  
**Host OS:** Microsoft Windows 11 Pro (`10.0.26300`, 64-bit)  
**Host CPU:** AMD Ryzen 7 5800U with Radeon Graphics (8 cores / 16 logical, Max 1901 MHz)  
**Host RAM:** 14.83 GB  
**Toolchains Verified:**
- **CMake:** `4.4.0` (Visual Studio 18 2026 / MSBuild `18.8.2+ce25c0108`, Windows SDK `10.0.28000.0`)
- **GCC:** `gcc.exe (Rev5, Built by MSYS2 project) 16.1.0`
- **Python:** `3.12.10` (`pytest 9.1.1`)

---

## 1. Automated Verification Results

| Check | Command Executed | Raw Output File | Result |
| --- | --- | --- | --- |
| CMake Configure | `cmake -S . -B build` | [cmake_configure.log](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/reports/verification/cmake_configure.log) | **PASS** (Exit 0) |
| CMake Release Build | `cmake --build build --config Release` | [cmake_build_release.log](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/reports/verification/cmake_build_release.log) | **PASS** (0 errors, `/W4 /WX`) |
| CTest C Unit Suite | `ctest --test-dir build -C Release --output-on-failure` | [ctest_results.log](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/reports/verification/ctest_results.log) | **7/7 PASS** (`0.58s`) |
| Core Python + Static Parity Suite | `python -m pytest -v tests/python` | [pytest_core_results.log](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/reports/verification/pytest_core_results.log) | **33/33 PASS** (`15.37s`) |
| Isolated `MR-Cascade` Suite | `python -m pytest -v research/mr_cascade/tests` | [pytest_mr_cascade_results.log](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/reports/verification/pytest_mr_cascade_results.log) | **7/7 PASS** (`14.46s`) |
| Freestanding C99 Build (`-O2 -Werror`) | `gcc -ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic -Iinclude -c ...` | [gcc_freestanding_size.log](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/reports/verification/gcc_freestanding_size.log) | **PASS** (`15,588 B .text`, `1,024 B .data`, `0 B .bss`) |

---

## 2. Host Benchmark & Memory Archive
- **Execution Time Harness (`run_all_benchmarks.py`):** 60/20/20 train/val/locked-test split, 1,000 samples (`D=6`, `C=4`), 5 outer trials × 10,000 passes per C binary -> saved to [execution_time_benchmarks.json](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/reports/benchmarks/execution_time_benchmarks.json).
  - Archived Phase 5 run medians: Decision Tree `55.55 ns` (`1,056 B`), Linear Regression `60.86 ns` (`60 B`), Logistic Regression `94.07 ns` (`144 B`), Linear SVM `93.80 ns` (`144 B`), Gaussian Naive Bayes `96.21 ns` (`240 B`), Neural Network `540.84 ns` (`1,224 B`).
  - Baseline earlier host run recorded in [benchmarking_methodology.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/benchmarking_methodology.md): `48.43 ns`, `53.18 ns`, `81.81 ns`, `84.60 ns`, `95.29 ns`, `459.59 ns`.
  - Both runs show `1.0` C-vs-Python classification agreement and `3.52e-6` max relative regression error on `LinearRegression`. All timings are **Windows host measurements only**, not spacecraft OBC WCET.
- **Memory & Storage Harness (`measure_memory.py`):** Saved to [memory_usage_report.json](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/reports/benchmarks/memory_usage_report.json) (`telemetry_dt.obcml` = `160 B` vs Python pickle `1,814 B`, `11.34x` reduction, `0 B` dynamic heap).
