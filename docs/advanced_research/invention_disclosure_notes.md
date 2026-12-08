# Invention Disclosure & Confidentiality Notes — Phase 10

> **CONFIDENTIAL — INTERNAL RESEARCH TRACK ONLY**  
> **IP & Patentability Notice:** Patentability, novelty, inventive step, and ownership remain **unconfirmed**. Nothing in this repository constitutes legal advice or a formal patent filing.

---

## 1. Confidentiality & Disclosure Protocol

1. **No Premature Public Disclosure:**
   - Do **not** publish candidate algorithm calibration mechanisms, specific `MR-Cascade` hybrid gate architectures, or `OBCML v2` framing details in public blog posts, external presentations, open-access preprints, or public GitHub repositories/issues before formal IP review.
2. **Repository Hygiene:**
   - Keep all confidential invention records restricted to authorized team members and institutional/VSSC review channels.
3. **Required Pre-Publication Gate:**
   - Obtain formal **University IP Cell / Technology Transfer Office** review and consult a **registered patent agent/attorney** (assessing Indian Patents Act Section 3(k) + July 2025 IP India CRI Guidelines) prior to any external disclosure or conference submission.

---

## 2. Technical Component Inventory (For Internal IP Assessment Only)

Should Stage E–I experiments validate measurable technical advantages, the following *technical implementation* aspects (rather than abstract mathematical equations) should be presented for IP review:
1. **Deterministic Two-Stage Static Ping-Pong Architecture:** Zero-heap C99/MISRA-ready inference structure sharing a single bounded static activation buffer across Stage-1 logit-margin screening and Stage-2 dense layers with compile-time WCET bound $T_1 + T_2$.
2. **Envelope-Guarded Per-Class Asymmetric Early-Exit Controller:** Hardware-friendly integer/float boundary envelope check paired with per-class calibrated abstention thresholds that disable early exit on safety-critical fault classes without runtime `exp()`/`log()`.
3. **Header-Protected Compact Model Container (`OBCML v2` Proposed):** Fixed 32-byte little-endian descriptor binding dual header+payload CRC-32 protection to static `.rodata` parity.

---

## 3. Inventorship & Contribution Ledger *(Unassigned Until Confirmed)*

> Per inventorship rules, inventor names and contribution percentages are left **unassigned** until technical conception, experimental validation, and institutional attribution are formally verified.

| Inventor Role / Placeholder | Confirmed Name | Conceptual / Technical Contributions | Assigned Percentage | Sign-Off Status |
|---|---|---|---|---|
| Contributor 1 | `UNASSIGNED` | `TBD upon formal disclosure review` | `UNASSIGNED` | `Pending` |
| Contributor 2 | `UNASSIGNED` | `TBD upon formal disclosure review` | `UNASSIGNED` | `Pending` |
| Contributor 3 | `UNASSIGNED` | `TBD upon formal disclosure review` | `UNASSIGNED` | `Pending` |

---

## 4. Open Technical Questions Requiring Resolution

1. **VSSC Target Hardware & Toolchain:** Exact OBC CPU ISA, endianness, clock frequency, hardware FPU availability, SRAM/PROM budget, and Ada83/MISRA C compiler toolchain.
2. **Operational Telemetry Drift:** Acceptable mechanism when sensor readings drift slowly *inside* the static OOD box `[env_min, env_max]`.
3. **Margin Tie-Breaking Under `float32`:** Required safety buffer $\epsilon_{\text{f32}}$ around $\tau_c$ so host Python calibration and onboard C `float32` agree 100% on boundary samples.
4. **Regression Equivalent of `MR-Cascade`:** Whether continuous regression tasks (`T4`) benefit from an analogous input-space residual/variance gate (deferred until M2 Linear Regression baseline completes).

