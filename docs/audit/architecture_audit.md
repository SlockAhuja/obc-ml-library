# Architecture Audit — OBC-ML Library (RES-VSSC-2026-019)

**Audit Scope:** Repository layout, offline/onboard separation, dependency isolation, module boundaries, public APIs, and extensibility for Milestones 2–6.

---

## Summary of Findings

| ID | Severity | Component / File | Finding Summary | Status |
|---|---|---|---|---|
| ARCH-01 | **VERIFIED** | `src/core/`, `src/algorithms/`, `transpiler/` | Strict separation between offline Python/Scikit-learn and C99 inference runtime. | Verified |
| ARCH-02 | **VERIFIED** | `include/obcml/obcml.h`, `decision_tree.h` | Zero dynamic memory allocation across all core and algorithm runtime APIs. | Verified |
| ARCH-03 | **VERIFIED** | `include/obcml/*.h`, `CMakeLists.txt` | Modular target separation (`obcml` vs `obcml_host`) isolates OS I/O and timers. | Verified |
| ARCH-04 | **MEDIUM** | `include/obcml/linear_regression.h`, `logistic_regression.h`, `naive_bayes.h`, `linear_svm.h`, `neural_network.h` | Planned M2–M6 headers declare APIs without backing `.c` implementations yet (stub headers only). | Open (Planned M2–M6) |
| ARCH-05 | **LOW** | `include/obcml/decision_tree.h`, `neural_network.h` | No unified polymorphic model dispatch container (`obcml_model_t` union) yet for multi-algorithm telecommand loading. | Open (Deferred) |
| ARCH-06 | **LOW** | `docs/architecture.md` vs base template | Added `docs/algorithms/decision_tree.md` and `docs/development_log.md` beyond base folder tree. | Documented |

---

## Detailed Findings

### ARCH-01 [VERIFIED] — Offline vs. Onboard Separation
- **Files:** [src/core/](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/core/model_loader.c), [src/algorithms/decision_tree.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/algorithms/decision_tree.c), [transpiler/decision_tree_converter.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/transpiler/decision_tree_converter.py)
- **Verification:** `obcml` library sources include only `<stdint.h>`, `<stddef.h>`, and `obcml/*.h`. Zero references to `<stdio.h>`, `<stdlib.h>`, `<string.h>`, `<math.h>`, NumPy, Scikit-learn, or TensorFlow exist inside `src/core/` or `src/algorithms/`.
- **Evidence:** Confirmed by compiling all `obcml` translation units with `gcc -ffreestanding -std=c99 -Wall -Wextra -Werror -pedantic`.

### ARCH-02 [VERIFIED] — Zero Dynamic Allocation & Platform Isolation
- **Files:** [CMakeLists.txt](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/CMakeLists.txt), [src/platform/host/host_io.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/platform/host/host_io.c), [src/platform/host/host_timer.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/src/platform/host/host_timer.c)
- **Verification:** `obcml` static library links no host I/O or OS timing libraries. File parsing and QPC/POSIX clock access are strictly isolated inside `obcml_host`. All runtime model structures operate on caller-supplied static buffers or `const` ROM arrays.

### ARCH-03 [VERIFIED] — Extensibility for Future Algorithms
- **Files:** [include/obcml/obcml.h](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/include/obcml/obcml.h), [transpiler/model_converter.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/transpiler/model_converter.py)
- **Verification:** `obcml_algo_id_t` (`1..6`) and `OBCMLHeader` cleanly decouple container framing/CRC-32 verification (`obcml_parse_and_verify_header`) from algorithm-specific payload decoders.

### ARCH-04 [MEDIUM] — Unimplemented Planned Algorithm Headers
- **Files:** `include/obcml/linear_regression.h`, `logistic_regression.h`, `naive_bayes.h`, `linear_svm.h`, `neural_network.h`
- **Explanation:** These headers declare structs and `*_predict()` prototypes for Milestones 2–6, but no corresponding `.c` files or `obcml_*_load_from_buffer()` deserializers exist yet. Linking against these symbols will fail until M2–M6 are implemented.
- **Recommended Correction:** Keep clearly marked as planned (as currently commented) and add `*_load_from_buffer` / `*_init_static` signatures alongside each implementation milestone.

### ARCH-05 [LOW] — Absence of Unified Runtime Dispatch Wrapper
- **Affected API:** `include/obcml/obcml.h`
- **Explanation:** Callers loading an unknown `.obcml` blob must inspect `obcml_parse_and_verify_header()` manually to dispatch on `algorithm_id` rather than calling a single tagged-union loader.
- **Recommended Correction:** Add an optional `obcml_model_t` tagged union wrapper once M2–M3 are implemented if dynamic model switching via telecommand is desired.
