# WCET and Complete Memory Analysis — `MR-Cascade`

**Strict Qualification Rule:** Neither $T_1 + T_2$ nor any analytical operation count is a verified Worst-Case Execution Time (WCET). True WCET can only be established on the confirmed target OBC processor/compiler/memory subsystem.

---

## 1. Exact Computational Complexity Breakdown

Let $D$ = `num_features`, $C$ = `num_classes`, $L$ = `num_layers` in Stage 2 with widths $d_0 = D, d_1, \dots, d_L = C$, and $W = \max(D, \max_l d_l)$.

| Pipeline Stage | Operations (`float32` / integer) | Loop Bound | Executed When |
|---|---|---|---|
| 1. Input Validation | $D$ IEEE-754 bitmask checks | Fixed $D$ | Always |
| 2. Scaling + Physical Range + $L_2^2$ OOD | $D$ subs + $2D$ muls + $D$ adds + $2D$ range cmps | Fixed $D$ | Always |
| 3. Stage-1 Linear Scorer | $C \cdot D$ MACs + $C$ finite checks + $2(C-1)$ cmps | Fixed $C \times D$ | Always |
| 4. Margin + Risk + OOD Gate | $1$ sub + $1$ finite check + $4$ cmps | $\mathcal{O}(1)$ | Always |
| 5. Stage-2 Dense MLP ($L$ layers) | $\sum_{l=1}^{L} d_{l-1} d_l$ MACs + $\sum_{l=1}^{L-1} d_l$ ReLU cmps + $C$ argmax cmps | Fixed $\sum d_{l-1} d_l$ | Only on Escalation ($1 - p_{\text{exit}}$) |

- **Best-Case Path (R1 Fast Exit):** $\text{MACs}_{\min} = (C + 2)D$.
- **Worst-Case Execution Path (R2/R3 Escalation to Stage 2):**
  $$\text{MACs}_{\max} = (C + 2)D + \sum_{l=1}^{L} d_{l-1} d_l.$$

### Illustrative Footprint Example (Analytical Only — $D=12, C=4$, Stage-2 MLP $12 \rightarrow 16 \rightarrow 16 \rightarrow 4$)
- Stage-1 MACs + OOD + Scaling: $(4 + 2)\times 12 = 72$ MACs.
- Stage-2 MACs: $12\times 16 + 16\times 16 + 16\times 4 = 192 + 256 + 64 = 512$ MACs.
- Analytical Worst-Case MACs: $584$ MACs (vs. $512$ standalone MLP = `+14.1%` worst-case overhead; if $p_{\text{exit}} = 0.80$, average MACs drop from $512$ to $72 + 0.20\times 512 = 174.4$ MACs — a `~66%` analytical MAC reduction, **subject to actual Stage-1/OOD gate overhead measurement**).

---

## 2. Complete Static Memory & Stack Budget

| Memory Component | Placement | Formula (Bytes) | Example ($D=12, C=4$, `12->16->16->4`) |
|---|---|---|---|
| Stage-1 Weights + Biases ($\tilde{\mathbf{W}}_1, \tilde{\mathbf{b}}_1$) | `.rodata` (ROM) or SRAM | $4 C (D + 1)$ | `208 B` |
| Scaling + Physical Bounds ($\boldsymbol{\mu}, \mathbf{s}, \mathbf{l}_{\text{phys}}, \mathbf{u}_{\text{phys}}$) | `.rodata` (ROM) or SRAM | $16 D$ | `192 B` |
| Calibration + OOD Params ($\boldsymbol{\tau}, \tau_{\text{OOD}}, \text{critical mask}$) | `.rodata` (ROM) or SRAM | $4 C + 8$ | `24 B` |
| Stage-2 Weights + Biases ($\mathbf{W}^{(l)}, \mathbf{b}^{(l)}$) | `.rodata` (ROM) or SRAM | $4 \sum_{l=1}^L (d_{l-1} + 1) d_l$ | `2,192 B` |
| Model Descriptor Structs (`obcml_mrc_model_t` + layer descs) | RAM | $\approx 64 + 16 L$ (est. 32-bit) | `~112 B` |
| Ping-Pong Scratch Buffers (`scratch_a[W], scratch_b[W]`) | Static RAM (`.bss`) | $8 \max(D, \max_l d_l)$ | `128 B` |
| Call Stack Frame (`predict` + `validate`, non-recursive) | Stack RAM | $\approx 64\text{–}160$ B (compiler-dependent, **TBD via `-fstack-usage`**) | `TBD` |
| Dynamic Heap Allocation (`malloc`/`free`) | Heap | **`0` B** | **`0` B** |

Total Example ROM Parameters: `2,616 B` (~`2.55 KB`); Runtime RAM (excluding ROM-placed constants): `~240 B` + stack frame!

---

## 3. Assumptions Required Before Any Verified WCET Claim

Treating $\text{Operations}_{\text{Stage1}} + \text{Operations}_{\text{Stage2}}$ as a verified WCET is **invalid** without target verification of:
1. **Confirmed Target OBC ISA & FPU Timing:** Whether `float32` add/mul executes in single-cycle pipelined hardware FPU, multi-cycle non-pipelined FPU (e.g., LEON3 GRFPU), or multi-hundred-cycle software `libgcc` soft-float traps.
2. **Memory Wait States & Cache State:** Instruction/data cache misses on Stage-2 weight fetches (`2.2 KB`) from slow radiation-hardened PROM/MRAM/EEPROM vs. zero-wait-state SRAM.
3. **Control-Flow & Branch Prediction Penalties:** Pipeline flushes at the Stage-1 exit branch, loop boundaries, and `NaN`/finiteness checks.
4. **Compiler Codegen & Interrupt Interference:** Exact compiler flags (`-O2` vs `-Os`), absence of unintended FPU exception traps on subnormals, and RTOS preemption/EDAC memory-scrubbing latency.
5. **Static WCET Analyzer / Hardware Measurement:** Verification using a static WCET tool (e.g., aiT / OTAWA) or hardware cycle-counter/oscilloscope trace on the target board.

