# Research Gap Analysis — Phase 3

**Objective:** Identify genuine, literature-verified technical gaps between existing embedded/adaptive ML methods and the operational constraints of spaceborne onboard computers (OBCs).

---

## 1. Candidate Problem Areas Investigated

We examined eight candidate engineering/research questions against published literature and Milestone 1 findings:

| Area Investigated | Literature & Empirical Assessment | Verified Gap? |
|---|---|---|
| 1. Unnecessary full computation for easy predictions | Confirmed in `BranchyNet` (2016), `Bolukbasi et al.` (2017), `Han et al.` (2021): in continuous spacecraft telemetry, most orbital samples lie comfortably inside nominal operating margins, yet static MLP/linear ensembles expend uniform MACs on every frame. | **YES (Core Gap)** |
| 2. Reliability & safety of adaptive computation | Confirmed in `Han et al.` (2021) & `Geifman & El-Yaniv` (2017): conventional early-exit models use symmetric heuristic thresholds (e.g., entropy) that can prematurely exit an ambiguous *safety-critical fault* sample as `NOMINAL`, causing missed faults (high FNR). | **YES (Core Gap)** |
| 3. Worst-case execution & predictable memory | Confirmed in `Han et al.` (2021) & `MCUNet` (2020): multi-branch early-exit DNNs have irregular dynamic execution graphs and activation buffers unsuitable for DO-178C/MISRA/Ada83 WCET bounds; conversely, tiny static trees (`Bonsai`, M1 DT) lack expressiveness on oblique/curved boundaries without depth bloat. | **YES (Core Gap)** |
| 4. Uncertainty handling without abstention dead-ends | `Geifman & El-Yaniv` (2017) abstain when uncertain, leaving closed-loop autonomy without a decision unless coupled to a deterministic Stage-2 fallback. | **YES (Supports H1)** |
| 5. Numerical instability under reduced precision | Real issue for `int8`/fixed-point (`CMSIS-NN`), but dynamic precision switching is premature before VSSC confirms FPU vs. non-FPU target ISA. | **Deferred** |
| 6. Compression causing accuracy degradation | Addressed by our accuracy-first gate policy; quantized/pruned parameters risk silent boundary shifts if not risk-calibrated. | **Addressed via Policy** |
| 7. Repeated calculations during inference | Addressed straightforwardly by offline algebraic folding (Logistic/NB/Linear) — standard engineering rather than an original algorithmic gap. | **Standard Optimization** |
| 8. Memory overhead from conventional pipelines | `OPS-SAT` (2022) & `CloudScout` (2020) rely on TensorFlow Lite / VPU runtimes; our freestanding C99 architecture already eliminates runtime ML dependencies (`0 B` heap). | **Solved by OBC-ML Core** |

---

## 2. Specific Technical Gap Statement (Supported by Literature)

> **Identified Research Gap:**  
> Existing resource-aware ML solutions split into two incompatible extremes for deterministic spacecraft OBCs:
> 1. **Static ultra-compact models** (e.g., axis-aligned Decision Trees like M1, or `Bonsai` / `ProtoNN`) fit tiny SRAM footprints with predictable WCET, but either sacrifice accuracy on correlated/non-linear telemetry boundaries or require deep node tables / transcendental `exp()` kernels.
> 2. **Multi-exit dynamic neural networks** (`BranchyNet`, `Bolukbasi et al.`, `EP4511766A1`) reduce average compute on easy inputs, but rely on large multi-branch CNN/DNN backbones, symmetric heuristic confidence gates that do not control **per-class false-negative risk** on critical fault classes, and runtime memory/scheduling patterns incompatible with zero-heap MISRA C / Ada83 embedded constraints.
>
> **Missing Capability:** A **deterministic, zero-heap, portable C99 two-stage adaptive inference framework** that pairs a fast Stage-1 predictor with **class-asymmetric, risk-calibrated escalation gates** and a shared static scratch-buffer Stage-2 non-linear refiner—achieving lower average compute and energy on nominal telemetry while enforcing bounded worst-case execution time ($T_{\text{WCET}} = T_1 + T_2$) and preserving critical-fault sensitivity.

---

## 3. Repository Alignment Notes (From Phase 1 Inspection)

Before experimenting on this track, note two baseline limitations observed in the existing Milestone 1 workspace:
1. The M1 `telemetry_train/test.csv` dataset is trivially separable (`100%` accuracy at depth 3 with 7 nodes), so comparative evaluation of original algorithms requires harder, non-linear, overlapping, and class-imbalanced benchmark tasks (defined in `experimental_design.md`).
2. `OBCML v1` CRC-32 leaves header metadata (`num_features`, `num_classes`, `flags`) unprotected (`BIN-01`); any future binary encoding for adaptive multi-stage models should adopt `OBCML v2` full-header + payload CRC protection.

