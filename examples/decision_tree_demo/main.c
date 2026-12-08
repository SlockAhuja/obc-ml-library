/**
 * @file main.c
 * @brief End-to-end Decision Tree demonstration (binary .obcml + static ROM header).
 */

#include <stdio.h>
#include <string.h>

#include "obcml/decision_tree.h"
#include "host_io.h"
#include "telemetry_dt_model.h"

#define DEMO_MAX_MODEL_BYTES 65536U
#define DEMO_MAX_NODES       2048U
#define DEMO_MAX_ROWS        2048U
#define DEMO_NUM_FEATURES    6U

static const char *class_name(int32_t cls)
{
    switch (cls) {
        case 0: return "NOMINAL";
        case 1: return "THERMAL_WARNING";
        case 2: return "POWER_FAULT";
        case 3: return "ATTITUDE_ANOMALY";
        default: return "UNKNOWN";
    }
}

int main(int argc, char **argv)
{
    static uint8_t raw_blob[DEMO_MAX_MODEL_BYTES];
    static obcml_dt_node_t node_storage[DEMO_MAX_NODES];
    static float features[DEMO_MAX_ROWS * DEMO_NUM_FEATURES];
    static int32_t ref_labels[DEMO_MAX_ROWS];

    const char *model_path = "models/converted/telemetry_dt.obcml";
    const char *csv_path = "models/input/telemetry_test_sklearn_ref.csv";
    size_t blob_len = 0U;
    obcml_dt_model_t bin_model;
    obcml_dt_model_t rom_model;
    obcml_status_t status;
    int num_rows;
    int row;
    int mismatches_vs_sklearn = 0;
    int mismatches_bin_vs_rom = 0;

    if (argc >= 2) {
        model_path = argv[1];
    }
    if (argc >= 3) {
        csv_path = argv[2];
    }

    printf("=== ISRO RESPOND 2026 (RES-VSSC-2026-019) Decision Tree Demo ===\n");

    /* 1. Load .obcml binary model into static buffer (no heap allocation). */
    if (obcml_host_read_file(model_path, raw_blob, sizeof(raw_blob), &blob_len) != 0) {
        fprintf(stderr, "ERROR: Failed to read model file: %s\n", model_path);
        return 1;
    }

    status = obcml_dt_load_from_buffer(&bin_model, raw_blob, blob_len, node_storage, DEMO_MAX_NODES);
    if (status != OBCML_OK) {
        fprintf(stderr, "ERROR: obcml_dt_load_from_buffer failed: %s\n", obcml_status_str(status));
        return 1;
    }

    /* 2. Initialize compile-time static ROM model from telemetry_dt_model.h. */
    status = telemetry_dt_init(&rom_model);
    if (status != OBCML_OK) {
        fprintf(stderr, "ERROR: telemetry_dt_init failed: %s\n", obcml_status_str(status));
        return 1;
    }

    printf("Loaded binary model : %s (%zu bytes)\n", model_path, blob_len);
    printf("Tree geometry       : features=%u, classes=%u, nodes=%u, max_depth=%u\n",
           bin_model.num_features, bin_model.num_classes, bin_model.num_nodes, bin_model.max_depth);
    printf("Runtime footprint   : %zu bytes (handle=%zu B + nodes=%u * %zu B)\n",
           obcml_dt_memory_footprint(&bin_model),
           sizeof(obcml_dt_model_t),
           bin_model.num_nodes,
           sizeof(obcml_dt_node_t));

    /* 3. Load test telemetry CSV containing Scikit-learn reference predictions. */
    num_rows = obcml_host_read_csv_features(
        csv_path, features, ref_labels, DEMO_MAX_ROWS, DEMO_NUM_FEATURES, 1
    );
    if (num_rows <= 0) {
        fprintf(stderr, "ERROR: Failed to read test CSV: %s\n", csv_path);
        return 1;
    }

    /* 4. Execute inference on every test vector and compare against Scikit-learn & ROM. */
    for (row = 0; row < num_rows; ++row) {
        int32_t pred_bin = -1;
        int32_t pred_rom = -1;
        const float *x = &features[(size_t)row * DEMO_NUM_FEATURES];

        status = obcml_dt_predict(&bin_model, x, DEMO_NUM_FEATURES, &pred_bin);
        if (status != OBCML_OK) {
            fprintf(stderr, "ERROR: Inference failed at row %d: %s\n", row, obcml_status_str(status));
            return 1;
        }

        status = obcml_dt_predict(&rom_model, x, DEMO_NUM_FEATURES, &pred_rom);
        if (status != OBCML_OK) {
            fprintf(stderr, "ERROR: ROM inference failed at row %d: %s\n", row, obcml_status_str(status));
            return 1;
        }

        if (pred_bin != ref_labels[row]) {
            ++mismatches_vs_sklearn;
        }
        if (pred_bin != pred_rom) {
            ++mismatches_bin_vs_rom;
        }

        if (row < 5) {
            printf("  Sample[%d]: V=%.2f I=%.2f T=%.2f G=%.3f ST=%.2f RW=%.0f -> C=%d (%s), Sklearn=%d\n",
                   row, x[0], x[1], x[2], x[3], x[4], x[5],
                   pred_bin, class_name(pred_bin), ref_labels[row]);
        }
    }

    printf("Cross-validation    : %d / %d matched Scikit-learn (mismatches=%d)\n",
           num_rows - mismatches_vs_sklearn, num_rows, mismatches_vs_sklearn);
    printf("Binary vs ROM parity: %d / %d matched (mismatches=%d)\n",
           num_rows - mismatches_bin_vs_rom, num_rows, mismatches_bin_vs_rom);

    if ((bin_model.num_nodes != rom_model.num_nodes) ||
        (memcmp(bin_model.nodes, rom_model.nodes,
                (size_t)bin_model.num_nodes * sizeof(obcml_dt_node_t)) != 0)) {
        fprintf(stderr, "ERROR: Binary and ROM node tables differ bit-wise!\n");
        return 1;
    }
    printf("Node table bit-parity: VERIFIED (%u nodes identical)\n", bin_model.num_nodes);

    return ((mismatches_vs_sklearn == 0) && (mismatches_bin_vs_rom == 0)) ? 0 : 1;
}

