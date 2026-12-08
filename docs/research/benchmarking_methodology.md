# Benchmarking Methodology — OBC-ML Library

**Strict Reporting Rule:** Never fabricate measurements, and never extrapolate desktop host timings to spacecraft onboard processors. Host benchmarks and target OBC measurements must always be recorded and labeled separately.

---

## 1. Mandatory Measurement Suite

Every algorithm and implementation variant must record:

| Category | Required Metric | Measurement Tool / Method |
|---|---|---|
| **Latency (Single-Inference)** | Median, Minimum, Maximum, Mean, IQR / StdDev (ns or $\mu\text{s}$ per inference) | Host: `obcml_host_time_ns()` across $\ge 5$ independent timed trials after warmup; Target OBC: hardware cycle counter / GPIO + oscilloscope |
| **Throughput** | Inferences / second (sequential $B=1$ and batched $B>1$ reported separately) | Computed from measured batch/trial elapsed time |
| **RAM Usage** | Runtime model handle + static node/weight/scratch arrays + caller staging buffer (bytes), dynamic heap (`0` bytes) | `sizeof(...)`, `obcml_*_memory_footprint()`, linker `.map` `.data` + `.bss` |
| **Stack Usage** | Maximum call-stack depth (bytes) per inference and per load call | Compiler `-fstack-usage` (GCC) / static call-tree stack bound (Target OBC) |
| **Flash / Model Storage** | `.obcml` binary file bytes vs. `*_model.h` `.rodata` bytes vs. Scikit-learn pickle bytes | Exact file size on disk and linker `.rodata` section |
| **Code Size** | Compiled `.text`, `.data`, `.bss` per object file (`memory_utils.o`, `numeric_utils.o`, `model_loader.o`, `<algo>.o`) | `size` / `objdump` / linker map under explicit optimization level (`-O2`, `-Os`) |
| **Energy per Inference** | $\text{mJ}$ or $\mu\text{J}$ per inference (**only when physically measurable**) | Current shunt / INA219 / power analyzer on target board (`N/A` on desktop host—never guessed) |

---

## 2. Host vs. Target OBC Measurement Discipline

### 2.1 Host Desktop Benchmarks (x86_64 / Windows / Linux)
- **What Host Benchmarks Measure:** Algorithmic relative efficiency, compiler codegen quality, cache-friendly memory layout, and comparative speedups between C implementation variants.
- **Required Controls:**
  1. Explicitly state CPU model (if known), OS, compiler version, build type (`Release` / `-O2` / `-Os`), and whether timing is **warm-cache** (repeated small working set) or **cold-cache** (large shuffled array exceeding L2/L3 cache).
  2. Run at least `5` independent trials after warmup and report **median, min, max, and dispersion** (never a single unverified run).
  3. Keep `volatile` sink / checksum accumulation so the compiler cannot dead-code-eliminate the inference call.
  4. Verify inference return codes (`OBCML_OK`) so error paths are not silently timed.
- **Explicit Host Disclaimer:** Host desktop CPUs have out-of-order superscalar pipelines, branch predictors, multi-level caches, and multi-GHz clocks absent on rad-hard OBCs. Host numbers **must never** be scaled linearly by clock frequency to predict OBC execution time.

### 2.2 Target OBC / Hardware-in-the-Loop Benchmarks (Future Stage)
- Measured directly on the confirmed VSSC target hardware or cycle-accurate simulator using deterministic RTOS/bare-metal execution (interrupts masked or accounted for, instruction/data cache state explicitly configured—cold vs. warm).
- Both **Average Execution Time (AET)** and **Observed Worst-Case Execution Time (WCET)** across worst-case branch paths (e.g., deepest Decision Tree path) must be recorded.

---

## 3. Baseline Reference (Milestone 1 Telemetry Decision Tree)

- **Host Environment:** Windows 11, MSVC `19.51.36248.0` (`Release`), `5` trials × `10,000,000` inferences (warm L1 cache, `7` nodes, `max_depth=3`).
- **Observed Latency:** `min = 43.93 ns`, `median = 45.73 ns`, `mean = 47.27 ns`, `max = 52.17 ns` (`21,869,535 inferences/sec`).
- **Storage & Code Size:** `.obcml = 160 B`, runtime handle + nodes `= 144 B` (host) / `0 B` heap; GCC `16.1.0 -ffreestanding -O2` `.text = 3,576 B`, `.data = 1,024 B`.
- **Target OBC Status:** `Not yet measured (target hardware unconfirmed)`.

