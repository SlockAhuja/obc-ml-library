/**
 * @file bench_decision_tree.c
 * @brief Execution-time, memory-footprint, and CSV cross-validation CLI for
 * Decision Tree.
 *
 * Usage:
 *   obcml_dt_bench <model.obcml> <features.csv> [has_label_col:0|1]
 * [iterations] [out_preds.csv]
 */

#include <stdio.h>
#include <stdlib.h>

#include "host_io.h"
#include "host_timer.h"
#include "obcml/decision_tree.h"

#define BENCH_MAX_MODEL_BYTES 262144U
#define BENCH_MAX_NODES 16384U
#define BENCH_MAX_ROWS 16384U
#define BENCH_MAX_FEATURES 128U

#define BENCH_TRIALS 5U

static void sort_doubles(double *arr, uint32_t n) {
  uint32_t i;
  uint32_t j;
  for (i = 0U; i < n; ++i) {
    for (j = i + 1U; j < n; ++j) {
      if (arr[j] < arr[i]) {
        double tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
      }
    }
  }
}

int main(int argc, char **argv) {
  static uint8_t raw_blob[BENCH_MAX_MODEL_BYTES];
  static obcml_dt_node_t node_storage[BENCH_MAX_NODES];
  static float features[BENCH_MAX_ROWS * BENCH_MAX_FEATURES];
  static int32_t labels[BENCH_MAX_ROWS];
  static int32_t preds[BENCH_MAX_ROWS];

  const char *model_path;
  const char *csv_path;
  int has_label_col = 1;
  uint32_t iterations = 5000U;
  const char *out_preds_path = NULL;

  size_t blob_len = 0U;
  obcml_dt_model_t model;
  obcml_status_t status;
  int num_rows;
  uint32_t trial;
  uint32_t iter;
  int row;
  double trial_ns[BENCH_TRIALS];
  double total_elapsed_ms = 0.0;
  double sum_ns = 0.0;
  volatile int32_t sink = 0;

  if (argc < 3) {
    fprintf(stderr,
            "Usage: %s <model.obcml> <features.csv> [has_label_col] "
            "[iterations] [out_preds.csv]\n",
            argv[0]);
    return 2;
  }

  model_path = argv[1];
  csv_path = argv[2];
  if (argc >= 4) {
    has_label_col = atoi(argv[3]);
  }
  if (argc >= 5) {
    long it = strtol(argv[4], NULL, 10);
    if (it > 0) {
      iterations = (uint32_t)it;
    }
  }
  if (argc >= 6) {
    out_preds_path = argv[5];
  }

  if (obcml_host_read_file(model_path, raw_blob, sizeof(raw_blob), &blob_len) !=
      0) {
    fprintf(stderr, "ERROR: Unable to read model: %s\n", model_path);
    return 1;
  }

  status = obcml_dt_load_from_buffer(&model, raw_blob, blob_len, node_storage,
                                     BENCH_MAX_NODES);
  if (status != OBCML_OK) {
    fprintf(stderr, "ERROR: Failed to load model (%s)\n",
            obcml_status_str(status));
    return 1;
  }

  if (model.num_features > BENCH_MAX_FEATURES) {
    fprintf(stderr,
            "ERROR: Model features (%u) exceed BENCH_MAX_FEATURES (%u)\n",
            model.num_features, BENCH_MAX_FEATURES);
    return 1;
  }

  num_rows =
      obcml_host_read_csv_features(csv_path, features, labels, BENCH_MAX_ROWS,
                                   model.num_features, has_label_col);
  if (num_rows <= 0) {
    fprintf(stderr, "ERROR: Failed to read CSV rows from %s\n", csv_path);
    return 1;
  }

  /* Warmup pass and record predictions. */
  for (row = 0; row < num_rows; ++row) {
    status = obcml_dt_predict(
        &model, &features[(size_t)row * (size_t)model.num_features],
        model.num_features, &preds[row]);
    if (status != OBCML_OK) {
      fprintf(stderr, "ERROR: Prediction failed at row %d (%s)\n", row,
              obcml_status_str(status));
      return 1;
    }
  }

  if (out_preds_path != NULL) {
    FILE *fp = fopen(out_preds_path, "w");
    if (fp == NULL) {
      fprintf(stderr, "ERROR: Cannot write output predictions to %s\n",
              out_preds_path);
      return 1;
    }
    for (row = 0; row < num_rows; ++row) {
      fprintf(fp, "%d\n", (int)preds[row]);
    }
    fclose(fp);
  }

  /* Multi-trial timed loop (warm-cache host timing). */
  for (trial = 0U; trial < BENCH_TRIALS; ++trial) {
    uint64_t t_start = obcml_host_time_ns();
    for (iter = 0U; iter < iterations; ++iter) {
      for (row = 0; row < num_rows; ++row) {
        int32_t out_c = 0;
        obcml_status_t rc = obcml_dt_predict(
            &model, &features[(size_t)row * (size_t)model.num_features],
            model.num_features, &out_c);
        if (rc != OBCML_OK) {
          fprintf(stderr, "ERROR: Prediction failed during benchmark (%s)\n",
                  obcml_status_str(rc));
          return 1;
        }
        sink ^= out_c;
      }
    }
    {
      uint64_t t_end = obcml_host_time_ns();
      uint64_t total_inferences = (uint64_t)iterations * (uint64_t)num_rows;
      uint64_t elapsed_ns = (t_end >= t_start) ? (t_end - t_start) : 0ULL;
      trial_ns[trial] = (total_inferences > 0ULL)
                            ? ((double)elapsed_ns / (double)total_inferences)
                            : 0.0;
      total_elapsed_ms += (double)elapsed_ns / 1e6;
      sum_ns += trial_ns[trial];
    }
  }
  (void)sink;

  sort_doubles(trial_ns, BENCH_TRIALS);
  {
    uint64_t per_trial_inferences = (uint64_t)iterations * (uint64_t)num_rows;
    double mean_ns = sum_ns / (double)BENCH_TRIALS;
    double median_ns = trial_ns[BENCH_TRIALS / 2U];
    double min_ns = trial_ns[0];
    double max_ns = trial_ns[BENCH_TRIALS - 1U];
    double inf_per_sec = (median_ns > 0.0) ? (1e9 / median_ns) : 0.0;

    printf("model_path=%s\n", model_path);
    printf("binary_bytes=%zu\n", blob_len);
    printf("runtime_model_bytes=%zu\n", obcml_dt_memory_footprint(&model));
    printf("num_features=%u\n", model.num_features);
    printf("num_classes=%u\n", model.num_classes);
    printf("num_nodes=%u\n", model.num_nodes);
    printf("max_depth=%u\n", model.max_depth);
    printf("samples=%d\n", num_rows);
    printf("iterations_per_trial=%u\n", iterations);
    printf("trials=%u\n", BENCH_TRIALS);
    printf("inferences_per_trial=%llu\n", (unsigned long long)per_trial_inferences);
    printf("total_elapsed_ms=%.3f\n", total_elapsed_ms);
    printf("min_ns_per_inference=%.2f\n", min_ns);
    printf("median_ns_per_inference=%.2f\n", median_ns);
    printf("mean_ns_per_inference=%.2f\n", mean_ns);
    printf("max_ns_per_inference=%.2f\n", max_ns);
    printf("ns_per_inference=%.2f\n", median_ns);
    printf("inferences_per_sec=%.0f\n", inf_per_sec);
    printf("note=host_warm_cache_timing\n");
  }

  return 0;
}
