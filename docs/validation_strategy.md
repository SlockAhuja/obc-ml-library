# OBC-ML Core Library Validation Strategy

## 1. Multi-Tiered Verification Framework
Every algorithm (Milestones 1 through 6) and container layer (`OBCML v1`/`v2`) is validated across four concrete layers:

### Layer A — C99 Unit, Boundary & Corruption Tests (CTest)
Compiled with MSVC (`/W4 /WX`) and verified via CTest (`ctest --test-dir build -C Release --output-on-failure`, 7/7 targets):
- `decision_tree_c_unit_tests` ([test_decision_tree.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/c/test_decision_tree.c)) + `decision_tree_end_to_end_demo`
- `linear_regression_c_unit_tests` ([test_linear_regression.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/c/test_linear_regression.c))
- `logistic_regression_c_unit_tests` ([test_logistic_regression.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/c/test_logistic_regression.c))
- `linear_svm_c_unit_tests` ([test_linear_svm.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/c/test_linear_svm.c))
- `naive_bayes_c_unit_tests` ([test_naive_bayes.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/c/test_naive_bayes.c))
- `neural_network_c_unit_tests` ([test_neural_network.c](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/c/test_neural_network.c))

Coverage per C suite includes: exact mathematical test vectors, `OBCML v1`/`v2` buffer deserialization, bit-flip tampering (`header_crc32` & `payload_crc32` mismatch), truncated buffer/bad magic checks, `NULL` pointers, `NaN`/`Inf` inputs, capacity rejections, and deterministic memory footprint checks.

### Layer B — Python Reference vs C99 Runtime Parity (pytest)
Verified end-to-end across all 6 algorithms by transpiling Scikit-learn models to `.obcml` and executing the compiled C inference binary (`obcml_eval_cli.exe` / C parity runner) over test and boundary inputs:
- [test_transpiler_and_c_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_transpiler_and_c_parity.py) (Decision Tree, telemetry model, depth-0, boundary probes, extreme values, CRC tampering, non-contiguous label rejection)
- [test_linear_regression_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_linear_regression_parity.py) (`LinearRegression`, `Ridge`, multi-target rejection)
- [test_logistic_regression_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_logistic_regression_parity.py) (`C = 2, 3, 5` class + probability parity)
- [test_linear_svm_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_linear_svm_parity.py) (binary `LinearSVC`, binary `SVC(kernel='linear')`, 4-class `LinearSVC`, multiclass OvO rejection)
- [test_naive_bayes_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_naive_bayes_parity.py) (`C = 2, 4` class + constant-feature zero-variance safeguard)
- [test_neural_network_parity.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_neural_network_parity.py) (`MLPClassifier` with `relu`/`tanh`/`logistic` for `C = 2, 3, 4`, `MLPRegressor`, depth > 4 rejection)

### Layer C — Binary Container vs Static Header (`*_model.h`) Compilation Parity
- M1 Decision Tree static header parity: exercised directly in `decision_tree_end_to_end_demo` via generated `telemetry_dt_model.h`.
- M2–M6 static header parity: [test_unified_transpiler.py](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/tests/python/test_unified_transpiler.py) compiles all five generated static C headers (`st_*_model.h`) with GCC (`-std=c99 -O2 -Wall -Wextra -Werror`) and asserts exact agreement with binary `.obcml` predictions from `obcml_eval_cli.exe`.

### Layer D — Freestanding C99 Build Check
All 9 runtime modules (`src/core/*.c` + `src/algorithms/*.c`) compile cleanly with `gcc -ffreestanding -std=c99 -O2 -Wall -Wextra -Werror -pedantic` without `<stdio.h>` or `<math.h>`.

## 2. Separation of Research Track (`MR-Cascade`)
Experimental `MR-Cascade` tests ([research/mr_cascade/tests/](file:///c:/Users/OM/OneDrive/Desktop/sem%205/ISRO(NakshatraX)/obc-ml-library/research/mr_cascade/tests/)) remain isolated from the core runtime and are regression-checked independently (`7/7` tests).
