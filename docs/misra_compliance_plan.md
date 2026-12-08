# MISRA C Compliance Plan & Static Analysis Preparation

> [!IMPORTANT]
> **Compliance Status Notice:** Formal MISRA C compliance (`MISRA C:2012` / `MISRA C:2023`) is **NOT** claimed in this release because no commercial MISRA checker (PC-lint Plus, Polyspace, Helix QAC, or LDRA) or cppcheck MISRA addon rule run has been executed against the source tree yet. This document defines the preparation baseline and anticipated audit items.

## 1. Current Defensive Subset Already Observed in Core C99
- Strict compiler warnings clean across MSVC (`/W4 /WX`) and GCC (`-ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic`).
- Fixed-width integers from `<stdint.h>` (`uint8_t`, `int16_t`, `int32_t`, `uint32_t`, `uint64_t`) with `U` suffixes on unsigned literals.
- No dynamic memory allocation (`malloc`/`free`), no recursion, no VLAs (`variable-length arrays`), and no `stdio.h` / `math.h` in `src/core/*.c` or `src/algorithms/*.c`.
- Single-entry validation checks on every public API (`NULL` pointer checks, array capacity checks, finite float checks, bounds checks).
- Single clean `obcml_status_t` return path pattern with explicit fallback defaults.

## 2. Known Anticipated MISRA C:2012 / 2023 Audit & Deviation Items
| Area | Location | Relevant Rule Family | Action / Deviation Plan |
| --- | --- | --- | --- |
| `<stdint.h>` C99 header | All `include/obcml/*.h` | MISRA C:2012 supports C99 | Keep C99 as project baseline; verify tool dialect setting `-std=c99` |
| IEEE-754 `memcpy` / bit-cast punning | `memory_utils.c`, `numeric_utils.c` (`obcml_is_finite_f32`, `obcml_read_f32_le`, `obcml_expf`) | Dir 4.6 / Rule 11.x / Rule 21.15 | Audit type-punning vs `memcpy` implementation; verify strict-aliasing safety under target compiler |
| Floating-point equality / bounds | `decision_tree.c`, `neural_network.c` | Rule 14.1 (float loop counter absent), float comparisons | Document intentional exact comparison rules (`x <= threshold`, finite range checks) |
| Multiple `return` statements | Core & algorithm validators | Rule 15.5 (Advisory: single point of exit) | Either retain early returns with formal project deviation or refactor validators to single `status` exit |
| `static inline` helper functions in `*_model.h` | Transpiler static header output | Rule 8.10 (`inline` functions shall be declared static) | Already emits `static inline` cleanly; verify `-std=c99` compatibility or add macro guard for strict C90 builds |
| Stack-allocated scratch buffers | `logistic_regression.c`, `naive_bayes.c` (`scores[256]`) | Stack usage analysis | Bound `MAX_CLASSES <= 256` (`1 KiB`); verify WCET/stack budget with target linker `.su` analysis |

## 3. Recommended Static Analysis Checker Configuration (`cppcheck --addon=misra` / Enterprise Template)
```json
{
  "script": "misra.json",
  "args": [
    "--std=c99",
    "--enable=all",
    "--inline-suppr",
    "-Iinclude"
  ],
  "include_dirs": ["include"],
  "targets": [
    "src/core/*.c",
    "src/algorithms/*.c"
  ],
  "excluded_from_misra": [
    "src/platform/host/*",
    "tests/c/*",
    "benchmarks/*"
  ]
}
```

## 4. Verification Gate Before Claiming Compliance
1. Run full MISRA C:2012/2023 rule scan over `include/obcml/*.h`, `src/core/*.c`, and `src/algorithms/*.c`.
2. Resolve or formally document every Mandatory, Required, and Advisory finding in a signed Deviation Matrix.
3. Archive raw checker XML/HTML reports under `docs/audit/` (not committed until actually executed).

