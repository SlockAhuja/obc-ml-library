# Patent Prior-Art & Indian Patent Eligibility Review

> **Legal Disclaimer:** This document is a technical prior-art survey prepared for research planning only. It does **not** constitute legal advice, a formal freedom-to-operate (FTO) opinion, or a guarantee of patentability in India or any foreign jurisdiction.

---

## 1. Verified Patent Records (USPTO / EPO)

| Publication No. | Authority | Title | Assignee / Inventors | Relevant Dates | Core Technical Contribution | Relevance & Differentiation Opportunity |
|---|---|---|---|---|---|---|
| **EP4511766A1** | EPO | *Deep neural networks (DNN) inference using practical early exit networks* | Microsoft Technology Licensing, LLC (A. Padmanabha Iyer, S. S. Gandhi) | Priority: 2022-04-21; Filed: 2023-03-24; Pub: 2025-02-26 | Splits early-exit DNNs across resources using online load profiling (ARIMA), runtime overhead estimation, and dynamic split-point optimization to meet SLO latency | Focuses on distributed/cloud or split DNN scheduling and SLO batch profiling; does **not** address deterministic zero-heap C99/Ada83 two-stage hybrid cascades with per-class fault risk calibration |
| **US11983630B2** | USPTO | *Neural networks for embedded devices* | Tesla, Inc. / DeepScale Inc. (F. N. Iandola, H. S. Sidhu, Y. Hou) | Granted | Embedded reduced-bit neural network architecture managing overflow and modifying filter masks/inputs to match constrained processor width | Focuses on static reduced-bit arithmetic/quantized CNNs; does **not** address confidence-calibrated two-stage heterogeneous escalation |
| **US11055872B1** | USPTO | *Real-time object recognition using cascaded features, deep learning and multi-target tracking* | HRL Laboratories, LLC | Granted | Multi-stage cascade combining lightweight feature extraction, deep learning, and tracking filters for low-power UAV/UGV vision | Domain-specific to visual multi-target tracking cascades; lacks tabular telemetry risk calibration and deterministic bounded OBC static-buffer architecture |
| **US20180189613A1** | USPTO | *Cascaded convolutional neural network* | L. Wolf, A. Mushinsky | Pub: 2018 | Cascaded CNN filtering low-confidence image windows before passing refined regions to deeper stages | Vision bounding-box cascade; inapplicable to scalar OBC telemetry classification/regression |
| **US10489634B2** | USPTO | *Image processing* | Assigned utility patent | Granted | Multi-stage image pipeline running a low-power local first classifier and invoking heavier local/remote classifiers based on confidence criteria | Focuses on image sensor pipelines and remote offloading rather than bounded onboard deterministic inference |

---

## 2. Indian Patent Eligibility Analysis (Patents Act, 1970 — Section 3(k) & CRI Guidelines)

### 2.1 Statutory Text
Under **Section 3(k) of the Indian Patents Act, 1970**, the following are excluded from patentability:
> *"a mathematical or business method or a computer programme per se or algorithms."*

### 2.2 Official IP India Guidance & Judicial Precedents
- **Revised CRI Guidelines (June 30, 2017):** Removed the rigid "novel hardware" requirement and directed examiners to assess claims as a whole based on substance rather than form.
- **Updated CRI Guidelines (July 29, 2025, Office of the CGPDTM, `www.ipindia.gov.in`):** Incorporated judicial jurisprudence and added explicit examination frameworks for AI, Machine Learning, IoT, and embedded inventions, emphasizing **"technical effect"** and **"technical contribution"** with structured tests and illustrative claim annexures.
- **Delhi High Court Precedents:**
  - *Ferid Allani v. Union of India* (2019): Clarified that computer-implemented inventions demonstrating a tangible **technical effect or technical contribution** are not barred *per se* under Section 3(k).
  - *Microsoft Technology Licensing LLC v. Assistant Controller* / *Blackberry Limited v. Controller of Patents*: Reinforced that improvements to the internal functioning, resource efficiency, memory management, or hardware efficacy of a computing system can satisfy the technical-effect threshold.

### 2.3 Distinction: Abstract Mathematical Algorithm vs. Potentially Patentable Technical Implementation

| Dimension | Likely Unpatentable under Sec. 3(k) (*Algorithm / Math per se*) | Potentially Patentable Technical Implementation *(Subject to Novelty/Inventive Step & Legal Review)* |
|---|---|---|
| **Focus of Claims** | Abstract decision rule $m(\mathbf{x}) \ge \tau_c$ or loss function optimization independent of machine architecture | Concrete onboard computing architecture coupling deterministic static-buffer ping-pong memory reuse, WCET-bounded two-stage routing, CRC-protected metadata/table framing, and hardware-coupled telemetry fault isolation |
| **Effect Demonstrated** | Pure mathematical accuracy score on a benchmark dataset | Measurable technical effect inside the embedded computer: deterministic worst-case latency bound, elimination of dynamic heap fragmentation, verified bounded SRAM/stack footprint, and energy/cycle reduction while enforcing critical fault-class safety |

*Note:* Patent eligibility, novelty, and non-obviousness remain **unconfirmed** and must be evaluated by a qualified Indian patent attorney/agent and university IP cell prior to any filing or public disclosure.

