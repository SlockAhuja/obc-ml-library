/**
 * @file linear_svm.c
 * @brief Portable, zero-allocation Binary & OvR Multiclass Linear SVM engine.
 */

#include "obcml/linear_svm.h"

static uint32_t lsvm_row_count(uint32_t num_classes)
{
    return (num_classes == 2U) ? 1U : num_classes;
}

obcml_status_t obcml_lsvm_validate(const obcml_lsvm_model_t *model)
{
    uint32_t rows;
    uint32_t r;
    uint32_t j;

    if ((model == NULL) || (model->weights == NULL) || (model->biases == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_LSVM_MAX_FEATURES) ||
        (model->num_classes < 2U)   || (model->num_classes > OBCML_LSVM_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    rows = lsvm_row_count(model->num_classes);
    for (r = 0U; r < rows; ++r) {
        if (obcml_is_finite(model->biases[r]) == 0) {
            return OBCML_ERR_INVALID_MODEL;
        }
        for (j = 0U; j < model->num_features; ++j) {
            if (obcml_is_finite(model->weights[((size_t)r * model->num_features) + j]) == 0) {
                return OBCML_ERR_INVALID_MODEL;
            }
        }
    }

    return OBCML_OK;
}

obcml_status_t obcml_lsvm_init_static(
    obcml_lsvm_model_t *model,
    uint32_t num_features,
    uint32_t num_classes,
    const obcml_real_t *weights,
    const obcml_real_t *biases)
{
    if ((model == NULL) || (weights == NULL) || (biases == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    model->num_features = num_features;
    model->num_classes  = num_classes;
    model->weights      = weights;
    model->biases       = biases;

    return obcml_lsvm_validate(model);
}

obcml_status_t obcml_lsvm_load_from_buffer(
    obcml_lsvm_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_real_t *param_storage,
    uint32_t max_params)
{
    obcml_model_header_t header;
    obcml_status_t status;
    uint32_t rows;
    size_t total_floats;
    size_t i;
    const uint8_t *payload;

    if ((model == NULL) || (buf == NULL) || (param_storage == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    status = obcml_parse_and_verify_header(buf, buf_len, &header);
    if (status != OBCML_OK) {
        return status;
    }
    if (header.algorithm_id != (uint16_t)OBCML_ALGO_LINEAR_SVM) {
        return OBCML_ERR_UNSUPPORTED_ALGO;
    }
    if ((header.flags & OBCML_FLAG_FLOAT32) == 0U) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((header.num_features == 0U) || (header.num_features > OBCML_LSVM_MAX_FEATURES) ||
        (header.num_classes < 2U)   || (header.num_classes > OBCML_LSVM_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    rows = lsvm_row_count(header.num_classes);
    total_floats = (size_t)rows * ((size_t)header.num_features + 1U);
    if (total_floats > (size_t)max_params) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }
    if (((size_t)header.payload_size / 4U) != total_floats) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((size_t)header.payload_size != (total_floats * 4U)) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    payload = &buf[OBCML_HEADER_SIZE];
    for (i = 0U; i < total_floats; ++i) {
        param_storage[i] = obcml_read_f32_le(&payload[i * 4U]);
    }

    return obcml_lsvm_init_static(
        model,
        header.num_features,
        header.num_classes,
        &param_storage[rows],
        &param_storage[0]
    );
}

obcml_status_t obcml_lsvm_decision_function(
    const obcml_lsvm_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_scores,
    uint32_t max_scores)
{
    obcml_status_t status;
    uint32_t rows;
    uint32_t r;
    uint32_t j;

    if ((model == NULL) || (features == NULL) || (out_scores == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->weights == NULL) || (model->biases == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_LSVM_MAX_FEATURES) ||
        (model->num_classes < 2U)   || (model->num_classes > OBCML_LSVM_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_features != model->num_features) {
        return OBCML_ERR_FEATURE_MISMATCH;
    }

    rows = lsvm_row_count(model->num_classes);
    if (max_scores < rows) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    status = obcml_validate_features(features, num_features);
    if (status != OBCML_OK) {
        return status;
    }

    for (r = 0U; r < rows; ++r) {
        obcml_real_t acc = model->biases[r];
        const obcml_real_t *w_row = &model->weights[(size_t)r * model->num_features];
        for (j = 0U; j < model->num_features; ++j) {
            acc += w_row[j] * features[j];
        }
        if (obcml_is_finite(acc) == 0) {
            return OBCML_ERR_INVALID_INPUT;
        }
        out_scores[r] = acc;
    }

    return OBCML_OK;
}

obcml_status_t obcml_lsvm_predict(
    const obcml_lsvm_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    int32_t *out_class)
{
    obcml_real_t scores[OBCML_LSVM_MAX_CLASSES];
    obcml_status_t status;
    uint32_t rows;
    uint32_t r;
    int32_t best_c = 0;

    if (out_class == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }

    status = obcml_lsvm_decision_function(
        model, features, num_features, scores, OBCML_LSVM_MAX_CLASSES
    );
    if (status != OBCML_OK) {
        return status;
    }

    if (model->num_classes == 2U) {
        *out_class = (scores[0] > 0.0f) ? 1 : 0;
        return OBCML_OK;
    }

    rows = model->num_classes;
    for (r = 1U; r < rows; ++r) {
        if (scores[r] > scores[best_c]) {
            best_c = (int32_t)r;
        }
    }

    *out_class = best_c;
    return OBCML_OK;
}

size_t obcml_lsvm_memory_footprint(const obcml_lsvm_model_t *model)
{
    uint32_t rows;
    if (model == NULL) {
        return 0U;
    }
    rows = lsvm_row_count(model->num_classes);
    return sizeof(obcml_lsvm_model_t) +
           ((size_t)rows * ((size_t)model->num_features + 1U) * sizeof(obcml_real_t));
}

