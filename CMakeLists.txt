cmake_minimum_required(VERSION 3.16)
project(obc_ml_library VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Strict warning flags (portable across GCC/Clang and MSVC)
if(MSVC)
    add_compile_options(/W4 /WX /D_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -Werror -pedantic)
endif()

# Core freestanding-compatible ML runtime (zero stdio/stdlib/ML library dependencies)
add_library(obcml STATIC
    src/core/memory_utils.c
    src/core/numeric_utils.c
    src/core/model_loader.c
    src/algorithms/decision_tree.c
    src/algorithms/linear_regression.c
    src/algorithms/logistic_regression.c
    src/algorithms/linear_svm.c
    src/algorithms/naive_bayes.c
    src/algorithms/neural_network.c
)
target_include_directories(obcml PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Host platform utilities (file I/O, CSV loader, monotonic timer)
add_library(obcml_host STATIC
    src/platform/host/host_io.c
    src/platform/host/host_timer.c
)
target_include_directories(obcml_host PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/host
)
target_link_libraries(obcml_host PUBLIC obcml)

# Decision Tree Demo (binary + static ROM header parity)
add_executable(obcml_dt_demo
    examples/decision_tree_demo/main.c
)
target_include_directories(obcml_dt_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/models/converted
)
target_link_libraries(obcml_dt_demo PRIVATE obcml obcml_host)

# C Unit & Boundary Tests
add_executable(obcml_dt_test
    tests/c/test_decision_tree.c
)
target_link_libraries(obcml_dt_test PRIVATE obcml)

add_executable(obcml_linreg_test
    tests/c/test_linear_regression.c
)
target_link_libraries(obcml_linreg_test PRIVATE obcml)

add_executable(obcml_logreg_test
    tests/c/test_logistic_regression.c
)
target_link_libraries(obcml_logreg_test PRIVATE obcml)

add_executable(obcml_lsvm_test
    tests/c/test_linear_svm.c
)
target_link_libraries(obcml_lsvm_test PRIVATE obcml)

add_executable(obcml_nb_test
    tests/c/test_naive_bayes.c
)
target_link_libraries(obcml_nb_test PRIVATE obcml)

add_executable(obcml_nn_test
    tests/c/test_neural_network.c
)
target_link_libraries(obcml_nn_test PRIVATE obcml)

# Execution Time & Memory Benchmark CLIs
add_executable(obcml_dt_bench
    benchmarks/execution_time/bench_decision_tree.c
)
target_link_libraries(obcml_dt_bench PRIVATE obcml obcml_host)

add_executable(obcml_eval_cli
    benchmarks/execution_time/obcml_eval_cli.c
)
target_link_libraries(obcml_eval_cli PRIVATE obcml obcml_host)

enable_testing()
add_test(NAME decision_tree_c_unit_tests COMMAND obcml_dt_test)
add_test(NAME linear_regression_c_unit_tests COMMAND obcml_linreg_test)
add_test(NAME logistic_regression_c_unit_tests COMMAND obcml_logreg_test)
add_test(NAME linear_svm_c_unit_tests COMMAND obcml_lsvm_test)
add_test(NAME naive_bayes_c_unit_tests COMMAND obcml_nb_test)
add_test(NAME neural_network_c_unit_tests COMMAND obcml_nn_test)
add_test(
    NAME decision_tree_end_to_end_demo
    COMMAND obcml_dt_demo
        ${CMAKE_CURRENT_SOURCE_DIR}/models/converted/telemetry_dt.obcml
        ${CMAKE_CURRENT_SOURCE_DIR}/models/input/telemetry_test_sklearn_ref.csv
)

