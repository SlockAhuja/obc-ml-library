# Advanced Original Algorithm Research Track — OBC-ML Library

**Project:** ISRO RESPOND Basket 2026 (`RES-VSSC-2026-019`) — Machine Learning Library for Onboard Computers  
**Track Status:** **Design & Formulation Complete — Offline Experiments Pending**  
**Relationship to Main OBC-ML Roadmap:** Independent research track running alongside Milestones 2–6 without altering or destabilizing the frozen Milestone 1 Decision Tree baseline.

---

## 1. Purpose

While the main `obc-ml-library` roadmap implements deterministic, standalone C99 inference kernels for six canonical algorithms (Decision Tree, Linear Regression, Logistic Regression, Gaussian Naive Bayes, Linear SVM, and 2–3 Layer Neural Networks), this research track investigates an **accuracy-first, resource-aware original inference architecture** tailored to the workload structure and safety constraints of satellite onboard computers (OBCs).

**Non-Negotiable Principle:** Prediction accuracy, critical-fault safety, and numerical reliability are hard acceptance requirements. Computation, memory, and energy optimizations are pursued strictly subject to preserving required prediction quality.

---

## 2. Repository Structure (`docs/advanced_research/`)

| Document | Phase Covered | Summary |
|---|---|---|
| [README.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/README.md) | Overview | Track scope, structure, status, and isolation from M1–M6 |
| [research_decision_record.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/research_decision_record.md) | Phases 1–2 | M1 repo audit synthesis, weighted decision matrix, primary/secondary/fallback selection |
| [literature_review.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/literature_review.md) | Phase 6A | Verified academic prior art (TinyML, early-exit, selective prediction, spaceborne ML) |
| [patent_prior_art_review.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/patent_prior_art_review.md) | Phase 6B | Verified USPTO/EP patent landscape & Indian Patents Act Sec. 3(k) / CRI analysis |
| [research_gap_analysis.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/research_gap_analysis.md) | Phase 3 | Literature-backed technical gaps & existing repo doc discrepancies |
| [novel_algorithm_hypotheses.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/novel_algorithm_hypotheses.md) | Phase 4 | Three candidate hypotheses (`MR-Cascade`, `OB-Tree`, `RG-PLR`) and selection |
| [mathematical_formulations.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/mathematical_formulations.md) | Phase 5 | Formal math, risk bounds, pseudocode, WCET, memory & C99/MISRA/Ada83 notes |
| [experimental_design.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/experimental_design.md) | Phase 7 | Leakage-free 3-way splits, baselines, accuracy/numerical/resource metrics |
| [comparative_results.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/comparative_results.md) | Phase 7 | Controlled results ledger (all metrics marked `PENDING` until execution) |
| [research_roadmap.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/research_roadmap.md) | Phase 8 | Staged roadmap (Stages A–J) independent of main M2–M6 delivery |
| [invention_disclosure_notes.md](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/docs/advanced_research/invention_disclosure_notes.md) | Phase 10 | Confidentiality protocol, inventorship template, IP review gate |

---

## 3. Current Status Summary

- **Phase 1 (Repo Assessment):** Complete — M1 Decision Tree verified frozen (`2/2` CTest, `94/94` C assertions, `11/11` pytest); documentation drift and `BIN-01` header CRC scope gap cataloged without touching M1 code.
- **Phases 2–5 (Decisions & Math):** Complete — Selected **Accuracy-Aware Adaptive Inference** (Primary) via **Margin-and-Risk-Calibrated Two-Stage Hybrid Cascade (`MR-Cascade`)**.
- **Phase 6 (Prior Art):** Complete — Grounded in primary peer-reviewed venues (ICML, NeurIPS, ICPR, CVPR, IEEE TPAMI, IEEE Aerospace, Remote Sensing) and verified patent publications (`EP4511766A1`, `US11983630B2`, `US11055872B1`, `US20180189613A1`, `US10489634B2`) plus Indian Patents Act Section 3(k) & IP India CRI Guidelines (2017 / 2025).
- **Phases 7–8 (Experiments & Implementation):** Protocol defined; experimental results explicitly marked **`PENDING`** until Milestones 2–6 and Stage D–I executions occur.

