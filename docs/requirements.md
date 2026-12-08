# Software & System Requirements — OBC-ML Library (RES-VSSC-2026-019)

## 1. Functional Requirements

| ID | Requirement | Milestone |
|---|---|---|
| FR-01 | Provide an offline Python transpiler converting trained Scikit-learn models into lightweight OBCML representations. | M1 (Decision Tree) |
| FR-02 | Represent Decision Trees as flat, index-based node tables containing feature index, threshold, left/right child indices, and class label. | M1 |
| FR-03 | Provide a portable C runtime capable of loading `.obcml` binary models from caller-provided buffers without dynamic memory allocation. | M1 |
| FR-04 | Execute deterministic Decision Tree classification in C without external ML dependencies. | M1 |
| FR-05 | Support subsequent algorithms in staged releases: Linear Regression (M2), Logistic Regression (M3), Naive Bayes (M4), Linear SVM (M5), Small Neural Network 2–3 layers (M6). | M2–M6 |
| FR-06 | Maintain offline reference comparison verifying C runtime predictions against Python reference predictions. | M1–M6 |

---

## 2. Non-Functional & Embedded Engineering Requirements

| ID | Requirement | Rationale |
|---|---|---|
| NFR-01 | **Zero dynamic allocation (`malloc`/`calloc`/`free`) in core/algorithm runtime.** | Prevents heap fragmentation and non-deterministic allocation failures on OBCs. |
| NFR-02 | **Iterative control flow (no recursion).** | Guarantees bounded stack usage and predictable worst-case stack depth. |
| NFR-03 | **Explicit numerical precision (`float` / IEEE-754 32-bit `obcml_real_t`).** | Balances memory footprint against numerical accuracy across embedded targets. |
| NFR-04 | **Input & model boundary validation.** | Rejects `NULL` pointers, mismatched feature counts, `NaN`/`Inf` inputs, out-of-range node/feature indices, and corrupted binary payloads (via CRC-32). |
| NFR-05 | **Endian-safe binary deserialization.** | Allows host-generated `.obcml` files to load identically on little-endian and big-endian OBC architectures. |
| NFR-06 | **Freestanding C core (`src/core/`, `src/algorithms/`).** | Isolates OS/filesystem/clock calls into `src/platform/` for bare-metal or RTOS porting. |
| NFR-07 | **Design readiness for MISRA C and Ada83.** | Avoids pointer arithmetic tricks, recursion, VLAs, and dynamic dispatch; uses fixed-width types and flat record arrays. |

---

## 3. Compliance & Qualification Boundaries

- **MISRA C:** Code is structured with MISRA-friendly patterns (single-responsibility functions, explicit casts, fixed-width types, no dynamic memory), **but is NOT claimed MISRA C compliant** until checked with a qualified static analyzer (e.g., LDRA, Polyspace, PC-lint Plus, or Helix QAC) against a target subset (MISRA C:2012 / C:2023).
- **Ada83:** Data structures are designed to map cleanly to Ada83 static records and fixed arrays, **but Ada83 compatibility is NOT claimed** until implemented and compiled with a validated Ada83 compiler toolchain.
- **Flight Readiness:** This prototype is **not** flight-ready or space-qualified. Hardware-specific constraints (RAD750 / LEON3 / custom VSSC OBC word size, FPU availability, EDAC memory scrubbing, RTOS scheduling) remain open until target hardware specifications are confirmed.

