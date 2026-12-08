# Embedded Portability & Freestanding C99 Profile

## 1. Freestanding Core Architecture
The OBC-ML core runtime (`src/core/*.c` and `src/algorithms/*.c`) is written strictly in portable C99 with zero dependency on:
- Dynamic heap allocation (`malloc`, `calloc`, `realloc`, `free`)
- Standard C I/O (`stdio.h`, `FILE *`)
- External math libraries (`<math.h>` / `-lm`)
- OS threading, signals, or POSIX/Win32 syscalls

Only `<stddef.h>`, `<stdint.h>`, `<stdbool.h>` (when applicable), `<float.h>`, and internal project headers are used in the inference core. File I/O and high-resolution host timers are isolated exclusively under [src/platform/host/](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/platform/host/).

## 2. Verified Freestanding GCC Build & Object Footprint
All nine core and algorithm translation units were compiled standalone with `gcc -ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic -Iinclude -c` (GCC 16.1.0 UCRT64 on host) with **0 warnings / 0 errors**:

| Translation Unit | `.text` (B) | `.data` (B) | `.bss` (B) | Notes |
| --- | ---: | ---: | ---: | --- |
| `memory_utils.o` | 960 | 0 | 0 | Endian-safe LE decoders & CRC-32 |
| `numeric_utils.o` | 2,052 | 0 | 0 | Freestanding IEEE-754 `expf`/`sigmoidf`/`tanhf`/`softmax` |
| `model_loader.o` | 1,124 | 1,024 | 0 | `v1`/`v2` container validation + 256-entry CRC-32 LUT |
| `decision_tree.o` | 1,304 | 0 | 0 | Iterative DT classifier |
| `linear_regression.o` | 1,060 | 0 | 0 | Linear/Ridge/Lasso/ElasticNet regressor |
| `logistic_regression.o` | 2,600 | 0 | 0 | Binary & multiclass LR (`predict` + `predict_proba`) |
| `linear_svm.o` | 1,544 | 0 | 0 | Binary & OvR multiclass Linear SVM |
| `naive_bayes.o` | 1,788 | 0 | 0 | Gaussian NB (`predict` + `predict_proba`) |
| `neural_network.o` | 3,156 | 0 | 0 | 1–4 dense layer MLP + ping-pong caller scratch |
| **Total Core + M1–M6** | **15,588** | **1,024** | **0** | Total `.text` ~15.2 KiB, static RW data 1.0 KiB, 0 `.bss` |

## 3. Architectural Assumptions & Memory Discipline
- **IEEE-754 Binary32 Assumptions:** `float` (`obcml_real_t`) is assumed to follow IEEE-754 single-precision 32-bit representation (`sizeof(float) == 4`, quiet `NaN`/`Inf` exponent `0xFF`) for freestanding finiteness checks and `obcml_read_f32_le`.
- **Byte-Order Independence:** Header and parameter buffers are decoded explicitly byte-by-byte in little-endian order; runtime inference arrays assume host/target alignment of `float` (`obcml_real_t *`) when deserialized into caller-owned arrays or static headers.
- **Deterministic Memory Bounds:** Caller supplies all persistent model arrays and scratch buffers (e.g., `scratch_a`/`scratch_b` up to `256` floats = `1,024` B each for M6 MLP; `scores[256]` stack array inside M3/M5 `predict` where needed).
- **Iterative Bounded Loops:** No recursion anywhere in the inference runtime; loop bounds are explicitly validated (`num_nodes`, `max_depth`, `num_features`, `num_classes`, `num_layers`).

## 4. Target OBC Open Verification Questions (Pending VSSC Clarification)
Before cross-compiling for flight hardware, confirm the target onboard computer baseline:
1. **ISA & FPU:** e.g. SPARC V8 (LEON2/LEON3/LEON4), ARM Cortex-R, RISC-V, or custom indigenous OBC; presence/absence of hardware IEEE-754 FPU vs soft-float or Q-format fixed-point mandate.
2. **Endianness & Alignment:** Big-endian SPARC vs little-endian ARM/RISC-V (handled on buffer decode; strict alignment exceptions avoided by byte-wise decoding).
3. **Target Compiler & ABI:** GCC cross-compiler / RTEMS C toolchain / GNAT Ada compiler version and `-std` dialect (`C99` vs `C90`).
4. **Memory Budget & Qualification Standard:** Flash/SRAM partition sizes and exact MISRA C / DO-178C / ECSS verification criteria.

