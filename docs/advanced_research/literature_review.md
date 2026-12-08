# Literature Review — Adaptive, TinyML & Spaceborne Onboard Inference

All bibliographic metadata below was verified against primary conference proceedings, journals, or official preprint indices.

---

## 1. Summary Table of Verified Primary Literature

| # | Authors & Year | Exact Title | Venue / Publisher | DOI / Official URL | Core Contribution | Relevance to OBC-ML | Limitation Relevant to Our Gap |
|---:|---|---|---|---|---|---|---|
| 1 | P. Viola, M. Jones (2001) | *Rapid Object Detection using a Boosted Cascade of Simple Features* | IEEE CVPR 2001 | `10.1109/CVPR.2001.990517` | Boosted sequential classifier cascade rejecting easy negatives early | Foundational early-exit cascade reducing average compute | Hand-tuned cascade thresholds lack calibrated multi-class risk bounds and non-vision tabular telemetry design |
| 2 | S. Teerapittayanon, B. McDanel, H. T. Kung (2016) | *BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks* | IEEE ICPR 2016 | Institutional / arXiv (`arXiv:1709.01686`) | Attaches intermediate side-exit classifiers gated by output entropy | Core early-exit neural architecture concept | Targets multi-branch CNNs; symmetric entropy exits lack per-class false-negative risk guarantees; large memory overhead |
| 3 | A. Kumar, S. Goyal, M. Varma (2017) | *Resource-efficient Machine Learning in 2 KB RAM for the Internet of Things* (**Bonsai**) | ICML 2017, PMLR 70:1935–1944 | `https://proceedings.mlr.press/v70/kumar17a.html` | Single shallow sparse oblique tree with linear predictors at internal & leaf nodes in $\le 2\text{ KB}$ RAM | Proves sparse projection + tree inference fits tiny MCU SRAM | Fixed single-path model does not adaptively escalate uncertain samples; training relies on non-convex alternating optimization |
| 4 | C. Gupta et al. (2017) | *ProtoNN: Compressed and Accurate kNN for Resource-scarce Devices* | ICML 2017, PMLR 70:1331–1340 | `https://proceedings.mlr.press/v70/gupta17a.html` | Low-dimensional projection + sparse learned prototypes + RBF kernel for tiny SRAM | Demonstrates sub-16 KB non-linear classification | Requires `exp()` kernel evaluations at inference and uniform compute across all samples |
| 5 | T. Bolukbasi, J. Wang, O. Dekel, V. Saligrama (2017) | *Adaptive Neural Networks for Efficient Inference* | ICML 2017, PMLR 70:527–536 | `https://proceedings.mlr.press/v70/bolukbasi17a.html` | Formulates test-time network selection / early exit as budgeted policy optimization | Principled cost-accuracy trade-off formulation | Optimizes expected accuracy under average compute budget, not hard per-class safety constraints or Ada83/MISRA bounds |
| 6 | Y. Geifman, R. El-Yaniv (2017) | *Selective Classification for Deep Neural Networks* | NeurIPS 2017 | `10.48550/arXiv.1705.08500` | Constructs selective classifiers with guaranteed risk bounds at chosen coverage | Direct theoretical basis for calibrated abstention/escalation thresholds | Abstains completely rather than routing to a heavier onboard Stage-2 model for closed-loop resolution |
| 7 | L. Lai, N. Suda, V. Chandra (2018) | *CMSIS-NN: Efficient Neural Network Kernels for Arm Cortex-M CPUs* | arXiv preprint (Arm) | `10.48550/arXiv.1801.06601` | Fixed-point `q7`/`q15` SIMD NN kernels for Arm Cortex-M | Shows impact of processor-specific kernels on embedded NNs | Tied to Arm Cortex-M SIMD ISA; unsuitable as a portable baseline before VSSC OBC ISA confirmation |
| 8 | G. Giuffrida et al. (2020) | *CloudScout: A Deep Neural Network for On-Board Cloud Detection on Hyperspectral Images* | *Remote Sensing*, 12(14):2205 | `10.3390/rs12142205` | In-orbit CNN cloud detection for ESA $\Phi$-Sat-1 on Intel Movidius Myriad 2 VPU | Landmark demonstration of spaceborne ML inference | Relies on dedicated VPU accelerator & deep CNN, inapplicable to classical FPU-limited or general-purpose OBCs |
| 9 | J. Lin et al. (2020) | *MCUNet: Tiny Deep Learning on IoT Devices* | NeurIPS 2020 | `10.48550/arXiv.2007.10319` | Joint NAS (`TinyNAS`) + memory-scheduling runtime (`TinyEngine`) for SRAM-bound MCUs | Highlights peak-activation SRAM bottleneck in embedded NNs | Targets Arm Cortex-M code generation; does not address adaptive sample difficulty or safety-critical telemetry gating |
| 10 | Y. Han, G. Huang et al. (2021) | *Dynamic Neural Networks: A Survey* | *IEEE TPAMI* | `10.1109/TPAMI.2021.3117837` | Comprehensive taxonomy of sample-wise, spatial, and temporal dynamic networks | Formalizes dynamic depth/width/routing design space | Notes open challenges in worst-case latency, hardware predictability, and theoretical calibration guarantees |
| 11 | G. Labrèche et al. (2022) | *OPS-SAT Spacecraft Autonomy with TensorFlow Lite, Unsupervised Learning, and Online Machine Learning* | IEEE Aerospace Conference 2022 | `10.1109/AERO53065.2022.9843402` | Flight demonstrations of TFLite CNN, k-means, and FDIR telemetry ML on OPS-SAT | Real satellite FDIR telemetry ML precedent | Executed on an experimental Linux/ARM SoC CubeSat payload using TensorFlow Lite, not a zero-dependency C99/Ada83 OBC runtime |

---

## 2. Synthesis Across Literature Themes

1. **TinyML Static Models (`Bonsai`, `ProtoNN`, `MCUNet`, `CMSIS-NN`):** Optimize static footprint and kernel throughput, assuming uniform per-sample execution and often tying kernels to Arm Cortex-M SIMD (`int8`/`q7`).
2. **Dynamic / Early-Exit Inference (`BranchyNet`, `Bolukbasi et al.`, `Han et al.`):** Achieve large average compute savings by exiting easy samples early, yet rely primarily on deep CNN multi-exits and symmetric confidence heuristics without per-class critical fault guarantees or MISRA/Ada83 bounded execution.
3. **Selective Prediction (`Geifman & El-Yaniv`):** Provides rigorous risk-coverage bounds for abstention, but in autonomous spacecraft FDIR, abstaining without a fallback leaves the subsystem unclassified unless routed to a deterministic Stage-2 model.
4. **Spaceborne Onboard ML (`CloudScout`, `OPS-SAT`):** Confirms strong operational value of onboard telemetry FDIR and data screening, while exposing a gap for lightweight, dependency-free, predictable C/Ada inference on classical constrained OBCs.

