# OBC-ML Library (`ISRO RESPOND 2026 — RES-VSSC-2026-019`)

**Lightweight, Dependency-Independent Machine Learning Inference Library for Onboard Computers (OBCs)**

OBC-ML provides a freestanding C99 inference runtime and an offline Python model transpiler supporting six core ML algorithms required by the VSSC OBC-ML problem statement, built with zero external runtime dependencies, zero dynamic heap allocation, strict IEEE-754 float32 safety checks, and CRC-32-protected `OBCML v1`/`v2` binary containers alongside static C ROM headers (`*_model.h`).

---

## Implemented Core Algorithms (Milestones 1–6)

| Milestone | Algorithm (`algorithm_id`) | Supported Scikit-learn Estimators | Container | Freestanding `.text` (GCC `-O2`) |
| --- | --- | --- | --- | ---: |
| **M1** | Decision Tree Classifier (`1`) | `DecisionTreeClassifier` | `OBCML v1` | 1,304 B |
| **M2** | Linear Regression (`2`) | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` | `OBCML v2` | 1,060 B |
| **M3** | Logistic Regression (`3`) | `LogisticRegression` (binary & multiclass) | `OBCML v2` | 2,600 B |
| **M4** | Linear SVM (`5`) | `LinearSVC`, binary `SVC(kernel='linear')` | `OBCML v2` | 1,544 B |
| **M5** | Gaussian Naive Bayes (`4`) | `GaussianNB` | `OBCML v2` | 1,788 B |
| **M6** | Small Neural Network (`6`) | `MLPClassifier`, `MLPRegressor` ($1\text{--}4$ layers, width $\le 256$) | `OBCML v2` | 3,156 B |

Combined core (`memory_utils.o`, `numeric_utils.o`, `model_loader.o`) + all 6 algorithm modules compile standalone with `gcc -ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic` at **15,588 B `.text`**, **1,024 B `.data`**, and **0 B `.bss`**.

---

## Repository Structure

```text
obc-ml-library/
├── include/obcml/               # Public C99 headers (obcml.h + M1..M6 APIs)
├── src/
│   ├── core/                    # CRC-32, LE unpacker, v1/v2 loader, freestanding math
│   ├── algorithms/              # Freestanding C99 inference implementations (M1..M6)
│   └── platform/host/           # Host file I/O & QPC timer utilities (isolated from core)
├── transpiler/                  # Unified transpiler & per-algorithm converters + validators
├── tests/
│   ├── c/                       # C99 unit & fault-injection suites (CTest)
│   └── python/                  # End-to-end Python-vs-C & static-header parity suites
├── benchmarks/execution_time/   # Host timing harness (obcml_eval_cli, run_all_benchmarks.py)
├── models/                      # Telemetry datasets & exported telemetry_dt sample artifacts
├── examples/                    # Telemetry Decision Tree demo & C example
├── reports/
│   ├── verification/            # Archived Phase 5 CTest, pytest, and GCC build logs
│   ├── benchmarks/              # Archived host latency & memory comparison JSONs
│   └── OBCML_PROJECT_GUIDE.pdf  # 32-page complete technical & beginner project guide
├── docs/
│   ├── algorithm_specifications/# Detailed M1..M6 mathematical & C specifications
│   ├── audit/                   # M1 independent technical audit reports
│   ├── OBCML_PROJECT_GUIDE.md   # Markdown source of the complete project guide
│   └── ...                      # Format, transpiler, portability, Ada83/MISRA plans, reports
└── research/mr_cascade/         # Isolated experimental MR-Cascade prototype (not in core runtime)
```

---

## Documentation & Verification Summary

- **Complete Project Guide:** [OBCML_PROJECT_GUIDE.md](docs/OBCML_PROJECT_GUIDE.md) | [OBCML_PROJECT_GUIDE.pdf](reports/OBCML_PROJECT_GUIDE.pdf) (32 pages)
- **Audit & Consolidation Reports:** [project_audit_report.md](docs/project_audit_report.md) | [core_completion_report.md](docs/core_completion_report.md) | [FINAL_CONSOLIDATION_REPORT.md](docs/FINAL_CONSOLIDATION_REPORT.md)
- **Archived Verification Results (2026-12-08 Windows 11 Host):**
  - `ctest --test-dir build -C Release --output-on-failure`: **7/7 Passed**
  - `python -m pytest -v tests/python`: **33/33 Passed**
  - `python -m pytest -v research/mr_cascade/tests`: **7/7 Passed** (isolated research track)
  - `gcc -ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic`: **0 errors** (`15,588 B .text`, `1,024 B .data`, `0 B .bss`)

---

## Build & Verification (Windows Host)

Install offline Python development dependencies:
```powershell
python -m pip install -r requirements-dev.txt
```

Configure, build, and verify C & Python parity suites:
```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
python -m pytest -v tests/python
python -m pytest -v research/mr_cascade/tests
```

Run cross-algorithm host benchmarks & memory comparison:
```powershell
python benchmarks/execution_time/run_all_benchmarks.py
python benchmarks/memory_usage/measure_memory.py
```

Transpile a trained Scikit-learn pickle model using the unified CLI:
```powershell
python transpiler/unified_transpiler.py path/to/model.pkl output_dir my_model
```

---

## Scope & Qualification Boundaries

- **Core Readiness:** Verified on Windows 11 AMD64 (AMD Ryzen 7 5800U, MSVC/MSBuild `18.8.2`, GCC `16.1.0` UCRT64 `-ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic`, CMake `4.4.0`, Python `3.12.10`).
- **Pending Target Hardware / Standards Gates:** Formal MISRA C static analysis, Ada83 compiler build verification, and spacecraft OBC hardware/ISS WCET timing are **not yet executed** (see [ada83_porting_plan.md](docs/ada83_porting_plan.md), [misra_compliance_plan.md](docs/misra_compliance_plan.md), and [embedded_portability.md](docs/embedded_portability.md)).
- **Research Isolation:** `research/mr_cascade/` remains standalone for experimental evaluation and does not alter core OBC-ML inference. Core software completion does not equal spaceflight readiness.
