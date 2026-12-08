/**
 * @file neural_network.c
 * @brief Portable, zero-allocation Small Dense Neural Network inference engine (2-3 layers).
 */

#include "obcml/neural_network.h"

static int32_t nn_valid_activation(obcml_activation_t act, uint32_t layer_idx, uint32_t num_layers)
{
    if ((act < OBCML_ACT_LINEAR) || (act > OBCML_ACT_SOFTMAX)) {
        return 0;
    }
    if ((act == OBCML_ACT_SOFTMAX) && ((layer_idx + 1U) != num_layers)) {
        return 0;
    }
    return 1;
}

obcml_status_t obcml_nn_validate(const obcml_nn_model_t *model)
{
    uint32_t l;
    uint32_t expected_in;
    uint32_t final_out;

    if ((model == NULL) || (model->layers == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_layers == 0U) || (model->num_layers > OBCML_NN_MAX_LAYERS) ||
        (model->num_features == 0U) || (model->num_features > OBCML_NN_MAX_FEATURES) ||
        (model->num_classes == 0U)  || (model->num_classes > OBCML_NN_MAX_WIDTH)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    expected_in = model->num_features;
    for (l = 0U; l < model->num_layers; ++l) {
        const obcml_dense_layer_t *layer = &model->layers[l];
        uint32_t o;
        uint32_t i;

        if ((layer->weights == NULL) || (layer->biases == NULL)) {
            return OBCML_ERR_NULL_POINTER;
        }
        if ((layer->in_dim != expected_in) ||
            (layer->in_dim == 0U) || (layer->in_dim > OBCML_NN_MAX_WIDTH) ||
            (layer->out_dim == 0U) || (layer->out_dim > OBCML_NN_MAX_WIDTH)) {
            return OBCML_ERR_INVALID_MODEL;
        }
        if (nn_valid_activation(layer->activation, l, model->num_layers) == 0) {
            return OBCML_ERR_INVALID_MODEL;
        }

        for (o = 0U; o < layer->out_dim; ++o) {
            if (obcml_is_finite(layer->biases[o]) == 0) {
                return OBCML_ERR_INVALID_MODEL;
            }
            for (i = 0U; i < layer->in_dim; ++i) {
                if (obcml_is_finite(layer->weights[((size_t)o * layer->in_dim) + i]) == 0) {
                    return OBCML_ERR_INVALID_MODEL;
                }
            }
        }
        expected_in = layer->out_dim;
    }

    final_out = model->layers[model->num_layers - 1U].out_dim;
    if (model->num_classes == 1U) {
        if (final_out != 1U) {
            return OBCML_ERR_INVALID_MODEL;
        }
    } else if (model->num_classes == 2U) {
        if ((final_out != 1U) && (final_out != 2U)) {
            return OBCML_ERR_INVALID_MODEL;
        }
    } else if (final_out != model->num_classes) {
        return OBCML_ERR_INVALID_MODEL;
    }

    return OBCML_OK;
}

obcml_status_t obcml_nn_init_static(
    obcml_nn_model_t *model,
    uint32_t num_layers,
    uint32_t num_features,
    uint32_t num_classes,
    const obcml_dense_layer_t *layers)
{
    if ((model == NULL) || (layers == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    model->num_layers   = num_layers;
    model->num_features = num_features;
    model->num_classes  = num_classes;
    model->layers       = layers;

    return obcml_nn_validate(model);
}

obcml_status_t obcml_nn_load_from_buffer(
    obcml_nn_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_dense_layer_t *layer_storage,
    uint32_t max_layers,
    obcml_real_t *param_storage,
    uint32_t max_params)
{
    obcml_model_header_t header;
    obcml_status_t status;
    const uint8_t *payload;
    uint32_t num_layers;
    size_t offset;
    size_t total_floats = 0U;
    uint32_t l;
    size_t param_cursor = 0U;

    if ((model == NULL) || (buf == NULL) || (layer_storage == NULL) || (param_storage == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    status = obcml_parse_and_verify_header(buf, buf_len, &header);
    if (status != OBCML_OK) {
        return status;
    }
    if (header.algorithm_id != (uint16_t)OBCML_ALGO_NEURAL_NETWORK) {
        return OBCML_ERR_UNSUPPORTED_ALGO;
    }
    if ((header.flags & OBCML_FLAG_FLOAT32) == 0U) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((size_t)header.payload_size < 8U) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    payload = &buf[OBCML_HEADER_SIZE];
    num_layers = obcml_read_u32_le(&payload[0]);
    if ((num_layers == 0U) || (num_layers > OBCML_NN_MAX_LAYERS)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_layers > max_layers) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    offset = 8U + ((size_t)num_layers * 16U);
    if ((size_t)header.payload_size < offset) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    /* Parse layer descriptors and check exact payload size without overflow. */
    for (l = 0U; l < num_layers; ++l) {
        const uint8_t *desc = &payload[8U + ((size_t)l * 16U)];
        uint32_t in_d  = obcml_read_u32_le(&desc[0]);
        uint32_t out_d = obcml_read_u32_le(&desc[4]);
        uint32_t act   = obcml_read_u32_le(&desc[8]);
        size_t layer_floats;

        if ((in_d == 0U) || (in_d > OBCML_NN_MAX_WIDTH) ||
            (out_d == 0U) || (out_d > OBCML_NN_MAX_WIDTH)) {
            return OBCML_ERR_INVALID_MODEL;
        }
        layer_storage[l].in_dim     = in_d;
        layer_storage[l].out_dim    = out_d;
        layer_storage[l].activation = (obcml_activation_t)act;

        layer_floats = (size_t)out_d + ((size_t)out_d * (size_t)in_d);
        if (layer_floats > (size_t)max_params - total_floats) {
            return OBCML_ERR_BUFFER_TOO_SMALL;
        }
        total_floats += layer_floats;
    }

    if (((size_t)header.payload_size - offset) / 4U != total_floats) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((size_t)header.payload_size != (offset + (total_floats * 4U))) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    /* Deserialize biases and weights into param_storage. */
    for (l = 0U; l < num_layers; ++l) {
        uint32_t in_d  = layer_storage[l].in_dim;
        uint32_t out_d = layer_storage[l].out_dim;
        size_t w_count = (size_t)out_d * (size_t)in_d;
        size_t k;

        layer_storage[l].biases = &param_storage[param_cursor];
        for (k = 0U; k < (size_t)out_d; ++k) {
            param_storage[param_cursor++] = obcml_read_f32_le(&payload[offset]);
            offset += 4U;
        }

        layer_storage[l].weights = &param_storage[param_cursor];
        for (k = 0U; k < w_count; ++k) {
            param_storage[param_cursor++] = obcml_read_f32_le(&payload[offset]);
            offset += 4U;
        }
    }

    return obcml_nn_init_static(
        model, num_layers, header.num_features, header.num_classes, layer_storage
    );
}

obcml_status_t obcml_nn_forward(
    const obcml_nn_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *scratch_a,
    obcml_real_t *scratch_b,
    uint32_t scratch_cap,
    obcml_real_t *out_values,
    uint32_t max_out)
{
    obcml_status_t status;
    uint32_t l;
    uint32_t i;
    obcml_real_t *cur_in;
    obcml_real_t *cur_out;
    uint32_t final_dim;

    if ((model == NULL) || (features == NULL) || (scratch_a == NULL) ||
        (scratch_b == NULL) || (out_values == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (scratch_a == scratch_b) {
        return OBCML_ERR_INVALID_INPUT;
    }
    if (model->layers == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_layers == 0U) || (model->num_layers > OBCML_NN_MAX_LAYERS) ||
        (model->num_features == 0U) || (model->num_features > OBCML_NN_MAX_FEATURES)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_features != model->num_features) {
        return OBCML_ERR_FEATURE_MISMATCH;
    }
    if (scratch_cap < num_features) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    status = obcml_validate_features(features, num_features);
    if (status != OBCML_OK) {
        return status;
    }

    for (l = 0U; l < model->num_layers; ++l) {
        if ((model->layers[l].in_dim > scratch_cap) ||
            (model->layers[l].out_dim > scratch_cap)) {
            return OBCML_ERR_BUFFER_TOO_SMALL;
        }
    }
    final_dim = model->layers[model->num_layers - 1U].out_dim;
    if (max_out < final_dim) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    for (i = 0U; i < num_features; ++i) {
        scratch_a[i] = features[i];
    }

    cur_in  = scratch_a;
    cur_out = scratch_b;

    for (l = 0U; l < model->num_layers; ++l) {
        const obcml_dense_layer_t *layer = &model->layers[l];
        uint32_t o;

        if ((layer->weights == NULL) || (layer->biases == NULL)) {
            return OBCML_ERR_NULL_POINTER;
        }

        for (o = 0U; o < layer->out_dim; ++o) {
            obcml_real_t acc = layer->biases[o];
            const obcml_real_t *w_row = &layer->weights[(size_t)o * layer->in_dim];

            for (i = 0U; i < layer->in_dim; ++i) {
                acc += w_row[i] * cur_in[i];
            }
            if (obcml_is_finite(acc) == 0) {
                return OBCML_ERR_INVALID_INPUT;
            }

            switch (layer->activation) {
                case OBCML_ACT_LINEAR:
                    cur_out[o] = acc;
                    break;
                case OBCML_ACT_RELU:
                    cur_out[o] = (acc > 0.0f) ? acc : 0.0f;
                    break;
                case OBCML_ACT_TANH:
                    cur_out[o] = obcml_tanhf(acc);
                    break;
                case OBCML_ACT_SIGMOID:
                    cur_out[o] = obcml_sigmoidf(acc);
                    break;
                case OBCML_ACT_SOFTMAX:
                    cur_out[o] = acc;
                    break;
                default:
                    return OBCML_ERR_INVALID_MODEL;
            }
        }

        if (layer->activation == OBCML_ACT_SOFTMAX) {
            status = obcml_softmax(cur_out, layer->out_dim, cur_in);
            if (status != OBCML_OK) {
                return status;
            }
            for (o = 0U; o < layer->out_dim; ++o) {
                cur_out[o] = cur_in[o];
            }
        }

        {
            obcml_real_t *tmp = cur_in;
            cur_in = cur_out;
            cur_out = tmp;
        }
    }

    for (i = 0U; i < final_dim; ++i) {
        out_values[i] = cur_in[i];
    }

    return OBCML_OK;
}

obcml_status_t obcml_nn_predict(
    const obcml_nn_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *scratch_a,
    obcml_real_t *scratch_b,
    uint32_t scratch_cap,
    int32_t *out_class)
{
    obcml_real_t out_vals[OBCML_NN_MAX_WIDTH];
    obcml_status_t status;
    uint32_t out_dim;
    uint32_t i;
    int32_t best_c = 0;

    if ((model == NULL) || (out_class == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_classes < 2U) || (model->layers == NULL) || (model->num_layers == 0U)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    status = obcml_nn_forward(
        model, features, num_features, scratch_a, scratch_b, scratch_cap,
        out_vals, OBCML_NN_MAX_WIDTH
    );
    if (status != OBCML_OK) {
        return status;
    }

    out_dim = model->layers[model->num_layers - 1U].out_dim;
    if ((model->num_classes == 2U) && (out_dim == 1U)) {
        obcml_activation_t act = model->layers[model->num_layers - 1U].activation;
        if (act == OBCML_ACT_SIGMOID) {
            *out_class = (out_vals[0] >= 0.5f) ? 1 : 0;
        } else {
            *out_class = (out_vals[0] > 0.0f) ? 1 : 0;
        }
        return OBCML_OK;
    }

    for (i = 1U; i < out_dim; ++i) {
        if (out_vals[i] > out_vals[best_c]) {
            best_c = (int32_t)i;
        }
    }

    *out_class = best_c;
    return OBCML_OK;
}

obcml_status_t obcml_nn_predict_regress(
    const obcml_nn_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *scratch_a,
    obcml_real_t *scratch_b,
    uint32_t scratch_cap,
    obcml_real_t *out_value)
{
    obcml_real_t out_vals[1];
    obcml_status_t status;

    if ((model == NULL) || (out_value == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_classes != 1U) || (model->layers == NULL) || (model->num_layers == 0U) ||
        (model->layers[model->num_layers - 1U].out_dim != 1U)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    status = obcml_nn_forward(
        model, features, num_features, scratch_a, scratch_b, scratch_cap, out_vals, 1U
    );
    if (status != OBCML_OK) {
        return status;
    }

    *out_value = out_vals[0];
    return OBCML_OK;
}

uint64_t obcml_nn_mac_count(const obcml_nn_model_t *model)
{
    uint64_t total = 0ULL;
    uint32_t l;

    if ((model == NULL) || (model->layers == NULL)) {
        return 0ULL;
    }
    for (l = 0U; l < model->num_layers; ++l) {
        total += (uint64_t)model->layers[l].in_dim * (uint64_t)model->layers[l].out_dim;
    }
    return total;
}

size_t obcml_nn_memory_footprint(const obcml_nn_model_t *model)
{
    size_t total;
    uint32_t l;

    if ((model == NULL) || (model->layers == NULL)) {
        return 0U;
    }
    total = sizeof(obcml_nn_model_t) + ((size_t)model->num_layers * sizeof(obcml_dense_layer_t));
    for (l = 0U; l < model->num_layers; ++l) {
        size_t params = (size_t)model->layers[l].out_dim * ((size_t)model->layers[l].in_dim + 1U);
        total += params * sizeof(obcml_real_t);
    }
    return total;
}

