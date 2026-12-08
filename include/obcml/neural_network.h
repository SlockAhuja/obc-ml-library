/**
 * @file neural_network.h
 * @brief Portable, zero-allocation Small Neural Network (2-3 dense layers) API (Milestone 6).
 */

#ifndef OBCML_NEURAL_NETWORK_H
#define OBCML_NEURAL_NETWORK_H

#include "obcml/obcml.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Explicitly bounded maximum dense architecture dimensions. */
#define OBCML_NN_MAX_LAYERS   ((uint32_t)4U)
#define OBCML_NN_MAX_WIDTH    ((uint32_t)256U)
#define OBCML_NN_MAX_FEATURES ((uint32_t)256U)

typedef enum {
    OBCML_ACT_LINEAR  = 0,
    OBCML_ACT_RELU    = 1,
    OBCML_ACT_TANH    = 2,
    OBCML_ACT_SIGMOID = 3,
    OBCML_ACT_SOFTMAX = 4
} obcml_activation_t;

typedef struct {
    uint32_t            in_dim;
    uint32_t            out_dim;
    obcml_activation_t  activation;
    const obcml_real_t *weights; /**< Row-major [out_dim x in_dim] */
    const obcml_real_t *biases;  /**< Length [out_dim] */
} obcml_dense_layer_t;

typedef struct {
    uint32_t                   num_layers;
    uint32_t                   num_features;
    uint32_t                   num_classes; /**< 1 for regression; >= 2 for classification */
    const obcml_dense_layer_t *layers;
} obcml_nn_model_t;

obcml_status_t obcml_nn_validate(const obcml_nn_model_t *model);

obcml_status_t obcml_nn_init_static(
    obcml_nn_model_t *model,
    uint32_t num_layers,
    uint32_t num_features,
    uint32_t num_classes,
    const obcml_dense_layer_t *layers
);

obcml_status_t obcml_nn_load_from_buffer(
    obcml_nn_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_dense_layer_t *layer_storage,
    uint32_t max_layers,
    obcml_real_t *param_storage,
    uint32_t max_params
);

/**
 * @brief Forward pass returning the final layer output vector of length out_dim.
 *
 * Requires caller-supplied non-overlapping @p scratch_a and @p scratch_b each of
 * capacity @p scratch_cap >= max(in_dim, out_dim) across all layers.
 */
obcml_status_t obcml_nn_forward(
    const obcml_nn_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *scratch_a,
    obcml_real_t *scratch_b,
    uint32_t scratch_cap,
    obcml_real_t *out_values,
    uint32_t max_out
);

obcml_status_t obcml_nn_predict(
    const obcml_nn_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *scratch_a,
    obcml_real_t *scratch_b,
    uint32_t scratch_cap,
    int32_t *out_class
);

obcml_status_t obcml_nn_predict_regress(
    const obcml_nn_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *scratch_a,
    obcml_real_t *scratch_b,
    uint32_t scratch_cap,
    obcml_real_t *out_value
);

uint64_t obcml_nn_mac_count(const obcml_nn_model_t *model);

size_t obcml_nn_memory_footprint(const obcml_nn_model_t *model);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_NEURAL_NETWORK_H */
