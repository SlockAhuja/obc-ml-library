/**
 * @file obcml_eval_cli.c
 * @brief Host evaluation & benchmarking CLI for OBC-ML algorithms (grows sequentially M1..M6).
 *
 * Usage:
 *   obcml_eval_cli <algo:linreg|logreg|lsvm|nb|nn> <model.obcml> <features.csv> [iterations] [out_preds.csv]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "host_io.h"
#include "host_timer.h"
#include "obcml/linear_regression.h"
#include "obcml/logistic_regression.h"
#include "obcml/linear_svm.h"
#include "obcml/naive_bayes.h"
#include "obcml/neural_network.h"

#define CLI_MAX_BLOB_BYTES 262144U
#define CLI_MAX_ROWS       8192U
#define CLI_MAX_FEATURES   256U
#define CLI_MAX_WEIGHTS    65536U

int main(int argc, char **argv)
{
    static uint8_t raw_blob[CLI_MAX_BLOB_BYTES];
    static float features[CLI_MAX_ROWS * CLI_MAX_FEATURES];
    static obcml_real_t weight_storage[CLI_MAX_WEIGHTS];
    static double preds_f64[CLI_MAX_ROWS];

    const char *algo;
    const char *model_path;
    const char *csv_path;
    uint32_t iterations = 1U;
    const char *out_path = NULL;
    size_t blob_len = 0U;
    int num_rows = 0;
    uint32_t iter;
    int row;

    if (argc < 4) {
        fprintf(stderr, "Usage: %s <algo> <model.obcml> <features.csv> [iterations] [out.csv]\n", argv[0]);
        return 2;
    }
    algo = argv[1];
    model_path = argv[2];
    csv_path = argv[3];
    if (argc >= 5) {
        long it = strtol(argv[4], NULL, 10);
        if (it > 0) {
            iterations = (uint32_t)it;
        }
    }
    if (argc >= 6) {
        out_path = argv[5];
    }

    if (obcml_host_read_file(model_path, raw_blob, sizeof(raw_blob), &blob_len) != 0) {
        fprintf(stderr, "ERROR: Unable to read model: %s\n", model_path);
        return 1;
    }

    if (strcmp(algo, "linreg") == 0) {
        obcml_linreg_model_t model;
        obcml_status_t st = obcml_linreg_load_from_buffer(
            &model, raw_blob, blob_len, weight_storage, CLI_MAX_WEIGHTS
        );
        uint64_t t0;
        uint64_t t1;
        volatile obcml_real_t sink = 0.0f;

        if (st != OBCML_OK) {
            fprintf(stderr, "ERROR: linreg load failed (%s)\n", obcml_status_str(st));
            return 1;
        }
        num_rows = obcml_host_read_csv_features(
            csv_path, features, NULL, CLI_MAX_ROWS, model.num_features, 0
        );
        if (num_rows <= 0) {
            fprintf(stderr, "ERROR: CSV read failed\n");
            return 1;
        }
        for (row = 0; row < num_rows; ++row) {
            obcml_real_t val = 0.0f;
            st = obcml_linreg_predict(
                &model, &features[(size_t)row * model.num_features], model.num_features, &val
            );
            if (st != OBCML_OK) {
                fprintf(stderr, "ERROR: predict failed at row %d (%s)\n", row, obcml_status_str(st));
                return 1;
            }
            preds_f64[row] = (double)val;
        }
        t0 = obcml_host_time_ns();
        for (iter = 0U; iter < iterations; ++iter) {
            for (row = 0; row < num_rows; ++row) {
                obcml_real_t val = 0.0f;
                (void)obcml_linreg_predict(
                    &model, &features[(size_t)row * model.num_features], model.num_features, &val
                );
                sink += val;
            }
        }
        t1 = obcml_host_time_ns();
        (void)sink;

        if (out_path != NULL) {
            FILE *fp = fopen(out_path, "w");
            if (fp == NULL) {
                return 1;
            }
            for (row = 0; row < num_rows; ++row) {
                fprintf(fp, "%.9g\n", preds_f64[row]);
            }
            fclose(fp);
        }

        {
            uint64_t total_inf = (uint64_t)iterations * (uint64_t)num_rows;
            double ns_per_inf = (total_inf > 0ULL) ? ((double)(t1 - t0) / (double)total_inf) : 0.0;
            printf("algo=linreg binary_bytes=%zu runtime_bytes=%zu ns_per_inference=%.2f\n",
                   blob_len, obcml_linreg_memory_footprint(&model), ns_per_inf);
        }
        return 0;
    }

    if (strcmp(algo, "logreg") == 0) {
        obcml_logreg_model_t model;
        obcml_status_t st = obcml_logreg_load_from_buffer(
            &model, raw_blob, blob_len, weight_storage, CLI_MAX_WEIGHTS
        );
        uint64_t t0;
        uint64_t t1;
        volatile int32_t sink = 0;

        if (st != OBCML_OK) {
            fprintf(stderr, "ERROR: logreg load failed (%s)\n", obcml_status_str(st));
            return 1;
        }
        num_rows = obcml_host_read_csv_features(
            csv_path, features, NULL, CLI_MAX_ROWS, model.num_features, 0
        );
        if (num_rows <= 0) {
            return 1;
        }
        for (row = 0; row < num_rows; ++row) {
            int32_t cls = -1;
            st = obcml_logreg_predict(
                &model, &features[(size_t)row * model.num_features], model.num_features, &cls
            );
            if (st != OBCML_OK) {
                return 1;
            }
            preds_f64[row] = (double)cls;
        }
        t0 = obcml_host_time_ns();
        for (iter = 0U; iter < iterations; ++iter) {
            for (row = 0; row < num_rows; ++row) {
                int32_t cls = -1;
                (void)obcml_logreg_predict(
                    &model, &features[(size_t)row * model.num_features], model.num_features, &cls
                );
                sink ^= cls;
            }
        }
        t1 = obcml_host_time_ns();
        (void)sink;

        if (out_path != NULL) {
            FILE *fp = fopen(out_path, "w");
            if (fp == NULL) {
                return 1;
            }
            for (row = 0; row < num_rows; ++row) {
                fprintf(fp, "%d\n", (int)preds_f64[row]);
            }
            fclose(fp);
        }
        {
            uint64_t total_inf = (uint64_t)iterations * (uint64_t)num_rows;
            double ns_per_inf = (total_inf > 0ULL) ? ((double)(t1 - t0) / (double)total_inf) : 0.0;
            printf("algo=logreg binary_bytes=%zu runtime_bytes=%zu ns_per_inference=%.2f\n",
                   blob_len, obcml_logreg_memory_footprint(&model), ns_per_inf);
        }
        return 0;
    }

    if (strcmp(algo, "lsvm") == 0) {
        obcml_lsvm_model_t model;
        obcml_status_t st = obcml_lsvm_load_from_buffer(
            &model, raw_blob, blob_len, weight_storage, CLI_MAX_WEIGHTS
        );
        uint64_t t0;
        uint64_t t1;
        volatile int32_t sink = 0;

        if (st != OBCML_OK) {
            fprintf(stderr, "ERROR: lsvm load failed (%s)\n", obcml_status_str(st));
            return 1;
        }
        num_rows = obcml_host_read_csv_features(
            csv_path, features, NULL, CLI_MAX_ROWS, model.num_features, 0
        );
        if (num_rows <= 0) {
            return 1;
        }
        for (row = 0; row < num_rows; ++row) {
            int32_t cls = -1;
            st = obcml_lsvm_predict(
                &model, &features[(size_t)row * model.num_features], model.num_features, &cls
            );
            if (st != OBCML_OK) {
                return 1;
            }
            preds_f64[row] = (double)cls;
        }
        t0 = obcml_host_time_ns();
        for (iter = 0U; iter < iterations; ++iter) {
            for (row = 0; row < num_rows; ++row) {
                int32_t cls = -1;
                (void)obcml_lsvm_predict(
                    &model, &features[(size_t)row * model.num_features], model.num_features, &cls
                );
                sink ^= cls;
            }
        }
        t1 = obcml_host_time_ns();
        (void)sink;

        if (out_path != NULL) {
            FILE *fp = fopen(out_path, "w");
            if (fp == NULL) {
                return 1;
            }
            for (row = 0; row < num_rows; ++row) {
                fprintf(fp, "%d\n", (int)preds_f64[row]);
            }
            fclose(fp);
        }
        {
            uint64_t total_inf = (uint64_t)iterations * (uint64_t)num_rows;
            double ns_per_inf = (total_inf > 0ULL) ? ((double)(t1 - t0) / (double)total_inf) : 0.0;
            printf("algo=lsvm binary_bytes=%zu runtime_bytes=%zu ns_per_inference=%.2f\n",
                   blob_len, obcml_lsvm_memory_footprint(&model), ns_per_inf);
        }
        return 0;
    }

    if (strcmp(algo, "nb") == 0) {
        obcml_nb_model_t model;
        obcml_status_t st = obcml_nb_load_from_buffer(
            &model, raw_blob, blob_len, weight_storage, CLI_MAX_WEIGHTS
        );
        uint64_t t0;
        uint64_t t1;
        volatile int32_t sink = 0;

        if (st != OBCML_OK) {
            fprintf(stderr, "ERROR: nb load failed (%s)\n", obcml_status_str(st));
            return 1;
        }
        num_rows = obcml_host_read_csv_features(
            csv_path, features, NULL, CLI_MAX_ROWS, model.num_features, 0
        );
        if (num_rows <= 0) {
            return 1;
        }
        for (row = 0; row < num_rows; ++row) {
            int32_t cls = -1;
            st = obcml_nb_predict(
                &model, &features[(size_t)row * model.num_features], model.num_features, &cls
            );
            if (st != OBCML_OK) {
                return 1;
            }
            preds_f64[row] = (double)cls;
        }
        t0 = obcml_host_time_ns();
        for (iter = 0U; iter < iterations; ++iter) {
            for (row = 0; row < num_rows; ++row) {
                int32_t cls = -1;
                (void)obcml_nb_predict(
                    &model, &features[(size_t)row * model.num_features], model.num_features, &cls
                );
                sink ^= cls;
            }
        }
        t1 = obcml_host_time_ns();
        (void)sink;

        if (out_path != NULL) {
            FILE *fp = fopen(out_path, "w");
            if (fp == NULL) {
                return 1;
            }
            for (row = 0; row < num_rows; ++row) {
                fprintf(fp, "%d\n", (int)preds_f64[row]);
            }
            fclose(fp);
        }
        {
            uint64_t total_inf = (uint64_t)iterations * (uint64_t)num_rows;
            double ns_per_inf = (total_inf > 0ULL) ? ((double)(t1 - t0) / (double)total_inf) : 0.0;
            printf("algo=nb binary_bytes=%zu runtime_bytes=%zu ns_per_inference=%.2f\n",
                   blob_len, obcml_nb_memory_footprint(&model), ns_per_inf);
        }
        return 0;
    }

    if ((strcmp(algo, "nn") == 0) || (strcmp(algo, "nn_reg") == 0)) {
        static obcml_dense_layer_t layer_storage[OBCML_NN_MAX_LAYERS];
        static obcml_real_t scratch_a[OBCML_NN_MAX_WIDTH];
        static obcml_real_t scratch_b[OBCML_NN_MAX_WIDTH];
        int is_reg = (strcmp(algo, "nn_reg") == 0) ? 1 : 0;
        obcml_nn_model_t model;
        obcml_status_t st = obcml_nn_load_from_buffer(
            &model, raw_blob, blob_len, layer_storage, OBCML_NN_MAX_LAYERS,
            weight_storage, CLI_MAX_WEIGHTS
        );
        uint64_t t0;
        uint64_t t1;
        volatile double sink = 0.0;

        if (st != OBCML_OK) {
            fprintf(stderr, "ERROR: nn load failed (%s)\n", obcml_status_str(st));
            return 1;
        }
        num_rows = obcml_host_read_csv_features(
            csv_path, features, NULL, CLI_MAX_ROWS, model.num_features, 0
        );
        if (num_rows <= 0) {
            return 1;
        }
        for (row = 0; row < num_rows; ++row) {
            if (is_reg != 0) {
                obcml_real_t val = 0.0f;
                st = obcml_nn_predict_regress(
                    &model, &features[(size_t)row * model.num_features], model.num_features,
                    scratch_a, scratch_b, OBCML_NN_MAX_WIDTH, &val
                );
                if (st != OBCML_OK) {
                    return 1;
                }
                preds_f64[row] = (double)val;
            } else {
                int32_t cls = -1;
                st = obcml_nn_predict(
                    &model, &features[(size_t)row * model.num_features], model.num_features,
                    scratch_a, scratch_b, OBCML_NN_MAX_WIDTH, &cls
                );
                if (st != OBCML_OK) {
                    return 1;
                }
                preds_f64[row] = (double)cls;
            }
        }
        t0 = obcml_host_time_ns();
        for (iter = 0U; iter < iterations; ++iter) {
            for (row = 0; row < num_rows; ++row) {
                if (is_reg != 0) {
                    obcml_real_t val = 0.0f;
                    (void)obcml_nn_predict_regress(
                        &model, &features[(size_t)row * model.num_features], model.num_features,
                        scratch_a, scratch_b, OBCML_NN_MAX_WIDTH, &val
                    );
                    sink += (double)val;
                } else {
                    int32_t cls = -1;
                    (void)obcml_nn_predict(
                        &model, &features[(size_t)row * model.num_features], model.num_features,
                        scratch_a, scratch_b, OBCML_NN_MAX_WIDTH, &cls
                    );
                    sink += (double)cls;
                }
            }
        }
        t1 = obcml_host_time_ns();
        (void)sink;

        if (out_path != NULL) {
            FILE *fp = fopen(out_path, "w");
            if (fp == NULL) {
                return 1;
            }
            for (row = 0; row < num_rows; ++row) {
                if (is_reg != 0) {
                    fprintf(fp, "%.9g\n", preds_f64[row]);
                } else {
                    fprintf(fp, "%d\n", (int)preds_f64[row]);
                }
            }
            fclose(fp);
        }
        {
            uint64_t total_inf = (uint64_t)iterations * (uint64_t)num_rows;
            double ns_per_inf = (total_inf > 0ULL) ? ((double)(t1 - t0) / (double)total_inf) : 0.0;
            printf("algo=%s binary_bytes=%zu runtime_bytes=%zu macs=%llu ns_per_inference=%.2f\n",
                   algo, blob_len, obcml_nn_memory_footprint(&model),
                   (unsigned long long)obcml_nn_mac_count(&model), ns_per_inf);
        }
        return 0;
    }

    fprintf(stderr, "ERROR: Unknown algorithm '%s'\n", algo);
    return 2;
}
