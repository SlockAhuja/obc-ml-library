# OBC-ML Core Library Benchmarking Methodology & Host Observations

> [!WARNING]
> **Host vs Target Disclaimer:** All execution-time benchmarks below were measured on a **Windows 11 AMD64 desktop host** running compiled MSVC Release binaries (`obcml_dt_bench.exe` and `obcml_eval_cli.exe`). Desktop CPU caches, clock scaling, and superscalar pipelines are **not** representative of radiation-hardened OBC processors (e.g., LEON3/SPARC or Cortex-R). Target OBC timing requires hardware or cycle-accurate ISS execution.

## 1. Measurement Protocol
Script: [run_all_benchmarks.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/benchmarks/execution_time/run_all_benchmarks.py)
- Uses strict `Train / Validation / Locked-Test` splits (60% / 20% / 20% of 1,000 synthetic samples, `num_features = 6`, `num_classes = 4` for classification) — inference latency and numerical parity are measured only on the locked 200-sample test split.
- Each compiled C binary executes `10,000` outer iterations over the locked test rows in-process (`QueryPerformanceCounter` timer on Windows).
- Five independent outer trials are executed per algorithm; **min**, **median**, and **max** ns/inference are recorded instead of relying on single-run averages.
- Binary container sizes (`.obcml` bytes), runtime handle/parameter RAM footprints (`memory_footprint`), and freestanding GCC `.o` section sizes (`size`) are recorded alongside C vs Python prediction parity.

## 2. Observed Host Benchmark Summary (`D = 6`, `C = 4`, 5 Trials x 10,000 Passes)
| Algorithm | Container | Binary (B) | Runtime RAM (B) | Min (ns) | Median (ns) | Max (ns) | C vs Python Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Decision Tree (`max_depth=5`, 63 nodes) | `OBCML v1` | 1,056 | 1,040 | 47.63 | 48.43 | 54.19 | Agreement = 1.0 (0/293 mismatches incl. probes) |
| Linear Regression | `OBCML v2` | 60 | 40 | 51.47 | 53.18 | 67.30 | Max Rel Error = `3.52e-6` |
| Logistic Regression | `OBCML v2` | 144 | 136 | 81.08 | 81.81 | 83.12 | Agreement = 1.0 |
| Linear SVM | `OBCML v2` | 144 | 136 | 81.23 | 84.60 | 97.73 | Agreement = 1.0 |
| Gaussian Naive Bayes | `OBCML v2` | 240 | 240 | 92.53 | 95.29 | 107.48 | Agreement = 1.0 |
| Neural Network (`6->16->8->4`) | `OBCML v2` | 1,224 | 1,256 | 455.48 | 459.59 | 463.51 | Agreement = 1.0 |

## 3. Compiled Freestanding Object Footprint (`gcc -ffreestanding -std=c99 -O2`)
- Core infrastructure (`memory_utils.o` + `numeric_utils.o` + `model_loader.o`): **4,136 B `.text`**, **1,024 B `.data`**, **0 B `.bss`**.
- Algorithms combined (`decision_tree.o` through `neural_network.o`): **11,452 B `.text`**, **0 B `.data`**, **0 B `.bss`**.
- **Combined Core + All 6 Algorithms:** **15,588 B `.text`** (`~15.2 KiB`), **1,024 B `.data`** (`1.0 KiB`), **0 B `.bss`**.

