# Prior-Art Overlap Matrix & M1 Consistency Audit

---

## Part A: Verified Literature & Patent Audit (Section 7)

All bibliographic identifiers below were verified against primary conference proceedings, journal records, or Google Patents / EPO / USPTO records. **No novelty or patent eligibility is claimed.**

### 1. Academic Literature Verification & Overlap Matrix

| Reference | Verified Metadata & Primary ID | Overlap With `MR-Cascade` | Remaining Technical Difference *(Subject to Empirical Proof)* |
|---|---|---|---|
| **Viola & Jones (2001)** *Rapid Object Detection using a Boosted Cascade of Simple Features* | IEEE CVPR 2001; DOI: `10.1109/CVPR.2001.990517` | Sequential early-reject cascade reducing average inference cost | Binary vision Haar-feature cascade with heuristic stage tuning; lacks multi-class logit margin, statistical FWER risk bounds, and OOD envelope guard |
| **Teerapittayanon, McDanel, Kung (2016)** *BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks* | IEEE ICPR 2016; DOI: `10.1109/ICPR.2016.7900006` | Early-exit gate bypassing deeper neural layers on confident inputs | Uses symmetric softmax entropy (requires `exp`/`log`) on multi-branch CNNs; lacks per-class asymmetric critical-fault calibration, OOD guard, and zero-heap C99/Ada83 structure |
| **Kumar, Goyal, Varma (2017)** *Resource-efficient Machine Learning in 2 KB RAM for the Internet of Things* (**Bonsai**) | ICML 2017, PMLR 70:1935–1944; `proceedings.mlr.press/v70/kumar17a.html` | Ultra-low-RAM tabular inference (`<= 2 KB`) | Single static sparse projected tree; does not dynamically escalate hard/OOD inputs or provide selective risk guarantees |
| **Gupta et al. (2017)** *ProtoNN: Compressed and Accurate kNN for Resource-scarce Devices* | ICML 2017, PMLR 70:1331–1340; `proceedings.mlr.press/v70/gupta17a.html` | Tiny-SRAM non-linear classification | Prototype RBF inference (`exp()` kernel, uniform cost per sample); no two-stage routing |
| **Bolukbasi et al. (2017)** *Adaptive Neural Networks for Efficient Inference* | ICML 2017, PMLR 70:527–536; `proceedings.mlr.press/v70/bolukbasi17a.html` | Cost-aware model selection routing inputs between cheap and expensive predictors | Optimizes average accuracy under expected budget; does not enforce per-class Clopper–Pearson fault bounds or explicit OOD escalation |
| **Geifman & El-Yaniv (2017)** *Selective Classification for Deep Neural Networks* | NeurIPS 2017; `10.48550/arXiv.1705.08500` | Finite-sample selective risk guarantees via confidence thresholding | Abstains completely (leaves input unclassified) rather than routing to a bounded Stage-2 onboard model; lacks OOD distance gating |
| **Clopper & Pearson (1934)** / **Hoeffding (1963)** / **Angelopoulos et al. (2021)** *Learn then Test* | *Biometrika* `10.1093/biomet/26.4.404`; *JASA* `10.1080/01621459.1963.10500830`; `arXiv:2110.01052` / `10.1214/24-AOAS1998` | Exact mathematical tools we **adopt** for fixed-sequence FWER risk calibration | Standard statistical calibration theory—used as our rigorous mathematical foundation rather than claimed as novel |
| **Lai et al. (2018)** *CMSIS-NN* / **Lin et al. (2020)** *MCUNet* | `10.48550/arXiv.1801.06601`; NeurIPS 2020 `10.48550/arXiv.2007.10319` | Static MCU SRAM/kernel optimization for embedded NNs | Arm Cortex-M SIMD specific, static execution; complementary if future target uses Arm |
| **Giuffrida et al. (2020)** *CloudScout* / **Labrèche et al. (2022)** *OPS-SAT* | *Remote Sensing* `10.3390/rs12142205`; IEEE AERO `10.1109/AERO53065.2022.9843402` | Spaceborne onboard ML (vision & telemetry FDIR) | Uses Movidius VPU or Linux TFLite on experimental payloads rather than freestanding zero-heap C99/Ada83 OBC runtime |
| **Han et al. (2021)** *Dynamic Neural Networks: A Survey* | *IEEE TPAMI*; `10.1109/TPAMI.2021.3117837` | Survey of dynamic depth/routing architectures | Explicitly highlights open gaps in worst-case predictability and calibration |

### 2. Patent Prior-Art Verification & Overlap Matrix

| Patent ID & Status | Verified Inventors / Assignee / Dates | Overlap With `MR-Cascade` | Technical Distinction *(Non-Legal Observation)* |
|---|---|---|---|
| **EP4511766A1** *(Published EP Application)* | A. P. Iyer, S. S. Gandhi; Microsoft Technology Licensing, LLC; Priority 2022-04-21, Filed 2023-03-24, Pub 2025-02-26 | Early-exit neural network inference with runtime profiling | Targets splitting DNNs across distributed/edge nodes using ARIMA workload forecasting for SLOs; not a zero-heap static ping-pong two-stage telemetry cascade |
| **US11983630B2** *(Granted US Patent)* | F. N. Iandola, H. S. Sidhu, Y. Hou; DeepScale / Tesla, Inc.; Priority 2018-09-03, Filed 2019-09-03, Granted 2024-05-14 | Reduced-bit embedded neural network inference | Focuses on bit-width reduction & overflow prevention in single-stage embedded CNNs; no confidence-gated Stage-1/Stage-2 routing |
| **US11055872B1** *(Granted US Patent)* | Y. Chen, D. Khosla, R. M. Uhlenbrock; HRL Laboratories, LLC; Filed 2018-01-30, Granted 2021-07-06 | Low-power multi-stage cascade using confidence criteria | Vision tracking cascade integrating multi-target tracking filters for UAV/UGV vision; not scalar OBC telemetry with risk-calibrated FNR gating |
| **US20180189613A1** *(Published US App)* | L. Wolf, A. Mushinsky; Ramot at Tel Aviv Univ.; Priority 2017-04-20, Filed 2018-03-01, Pub 2018-07-05 | Confidence-gated multi-stage neural cascade | Cascaded CNN filtering image bounding-box windows |
| **US10489634B2** *(Granted US Patent)* | I. Romanenko, A. Gorban, I. Tyukin; Apical Ltd / Univ. of Leicester / Arm Ltd; Priority GB 2016-09-27, Filed 2017-09-26, Granted 2019-11-26 | Lightweight first classifier + confidence-triggered heavier classifier | **Highest conceptual overlap** on general two-stage low-power screening + confidence escalation; however focused on image pipelines/offloading without Clopper–Pearson per-class risk control or OOD envelope escalation |

*Assessment:* **US10489634B2** and **Geifman & El-Yaniv (2017)** establish strong prior art on two-stage confidence-gated inference and selective risk bounds individually. Any potential future IP claim must undergo formal prior-art & Section 3(k) CRI examination by a patent professional—zero novelty or patentability is claimed here.

---

## Part B: Milestone 1 Consistency Audit (Section 8)

Comparing previously written project docs against the latest verified Windows host run (`2026-12-08`):

| Metric / Field | Value in `README.md` & `docs/algorithms/decision_tree.md` *(Pre-Audit)* | Latest Verified Windows Host Record (`docs/development_log.md`, `docs/audit/final_audit_report.md`) | Discrepancy Explanation |
|---|---|---|---|
| **C Unit Assertions** | `50 / 50` | **`94 / 94` passed** | Audit expanded `test_decision_tree.c` (+44 edge assertions) |
| **Python Pytest Cases** | `8 / 8` | **`11 / 11` passed** | Audit expanded `test_transpiler_and_c_parity.py` (+3 edge tests) |
| **CTest Cases** | `2 / 2` | **`2 / 2` passed** | Consistent (`13` total cases = `2` CTest + `11` pytest) |
| **Demo Parity** | `400 / 400` | **`400 / 400` + `memcmp == 0`** | Audit added bit-exact `memcmp` node table verification |
| **Host Latency (`obcml_dt_bench`)** | `45.83 ns` (`21.82M/s`, single run `458.257 ms`) | **`45.73 ns` median** (`min=43.93`, `mean=47.27`, `max=52.17 ns`, `21.87M/s`, 5 trials) | Audit upgraded single-run timer to 5-trial dispersion + fixed QPC `double` math |
| **Model Binary / RAM** | `160 B` `.obcml` / `144 B` host struct+nodes | **`160 B` `.obcml` / `144 B` host struct+nodes** | Consistent (`0 B` heap; `24 B` 32-bit handle remains analytical estimate) |
| **Build Toolchain Provenance** | MSVC `19.51` + GCC `16.1.0` | Windows, Python `3.12.10`, `pytest 9.1.1`, `MSBuild 18.8.2`, CMake `Release`, Windows SDK `10.0.28000.0` (plus GCC `16.1.0` `-ffreestanding`) | Recorded exact provenance; initial parent-folder invocation failure required no code edits |

*(Per strict protection rules, `README.md` and `docs/algorithms/decision_tree.md` were NOT modified during this phase; the discrepancy is logged here and in `research_decision_record.md`.)*

