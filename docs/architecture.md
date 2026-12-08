# System Architecture — OBC-ML Library (RES-VSSC-2026-019)

> **Status:** Host-based C99 Research Prototype (Milestone 1: Decision Tree).  
> **Disclaimer:** This software is an early research prototype. It is **not** flight-qualified, space-qualified, MISRA C certified, or Ada83 compiler-validated.

---

## 1. End-to-End Pipeline Architecture

The system separates **offline model development** (Python) from **onboard deterministic inference** (portable C, transitioning later to MISRA C / Ada83 and target OBC assembly optimizations):

```
+-------------------------------------------------------------------+
|                      OFFLINE HOST ENVIRONMENT                      |
|                                                                   |
|  Python Model Training (Scikit-learn / synthetic or telemetry)    |
|           |                                                       |
|           v                                                       |
|  Custom Model Transpiler (transpiler/decision_tree_converter.py)  |
|           |                                                       |
|           +---> Binary Representation (.obcml, CRC-32 protected)  |
|           +---> Static C Header Representation (*_model.h, ROM)   |
|           +---> Inspection Metadata (.json, offline debug only)   |
+-------------------------------------------------------------------+
            |
            v  (Zero external ML libraries beyond this boundary)
+-------------------------------------------------------------------+
|                   EMBEDDED ML INFERENCE RUNTIME                   |
|                                                                   |
|  Core Layer (src/core/)                                           |
|    - model_loader.c  : Endian-safe deserialization & CRC-32 check |
|    - numeric_utils.c : IEEE-754 finiteness checks & safe math     |
|    - memory_utils.c  : Freestanding memcpy/memset/validation      |
|                                                                   |
|  Algorithm Layer (src/algorithms/)                                |
|    - decision_tree.c : Bounded iterative tree traversal           |
|    - [Planned] linear_regression.c, logistic_regression.c,        |
|                naive_bayes.c, linear_svm.c, neural_network.c      |
|                                                                   |
|  Platform Abstraction Layer (src/platform/)                       |
|    - host/           : Desktop file I/O & high-res benchmark timer|
|    - [Future] obc/   : Target BSP / PROM / assembly hooks         |
+-------------------------------------------------------------------+
            |
            v  (Future Stages)
  MISRA C Compliance Hardening / Ada83 Port -> Target VSSC OBC
```

---

## 2. Architectural Design Principles

1. **Strict Offline / Runtime Separation:**
   - Python, NumPy, and Scikit-learn exist **only** in `transpiler/`, `tests/python/`, and offline training scripts.
   - `src/core/` and `src/algorithms/` depend **only** on C99 freestanding-compatible headers (`<stdint.h>`, `<stddef.h>`). They do not call `malloc`, `free`, `fopen`, `printf`, or any third-party math/ML library.

2. **Zero Dynamic Memory Allocation in Inference:**
   - All model structs (`obcml_dt_model_t`) operate over caller-supplied static buffers (`obcml_dt_node_t[]`) or compile-time `const` ROM arrays.
   - Worst-case RAM consumption is statically knowable at compile time or load time.

3. **Bounded Execution & No Recursion:**
   - Decision tree inference uses an explicit iterative loop bounded by `model->num_nodes` (and normally terminating within `model->max_depth + 1` steps).
   - Load-time validation checks structural invariants (node bounds, feature index bounds, class label bounds, finite thresholds, absence of self-loops, and bounded traversal depth) before inference is permitted.

4. **Portability to Future Targets (MISRA C & Ada83):**
   - Fixed-width integer types (`uint32_t`, `int32_t`, `int16_t`, `uint8_t`) and explicit single-precision IEEE-754 `float` (`obcml_real_t`) are used across all public APIs and binary schemas.
   - Binary deserialization decodes explicit little-endian byte offsets rather than casting raw byte buffers to structs, preventing unaligned memory faults and endianness mismatches on big-endian space processors (e.g., SPARC V8/LEON3 or PowerPC).
   - Flat index-based node tables (`int32_t left_child`, `int32_t right_child`) avoid pointer graphs, mapping directly to Ada83 fixed-size arrays of records.

5. **Dual Model Deployment Modes:**
   - **Buffer-Loaded Binary (`.obcml`):** Useful for host testing, golden cross-validation, and future telecommand model uploads into reserved SRAM.
   - **Static C Header (`*_model.h`):** Emits `static const` node arrays directly compilable into `.rodata`/PROM with zero deserialization overhead.

---

## 3. Structural Adjustments from Base Template

The project follows the prescribed `obc-ml-library/` layout with two minor additions documented here:
- `docs/algorithms/decision_tree.md`: Dedicated per-algorithm engineering dossier covering the 8 required documentation sections (formulation, I/O spec, representation, implementation, complexity, memory, test results, limitations).
- `docs/development_log.md`: Living engineering log tracking completed milestones, design decisions, unresolved questions (e.g., target OBC ISA/word-size), and next tasks.

