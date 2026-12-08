/**
 * @file linear_regression.c
 * @brief Portable, zero-allocation Linear Regression inference engine.
 */

#include "obcml/linear_regression.h"

obcml_status_t obcml_linreg_validate(const obcml_linreg_model_t *model)
{
    uint32_t i;

    if ((model == NULL) || (model->weights == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_LINREG_MAX_FEATURES)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (obcml_is_finite(model->intercept) == 0) {
        return OBCML_ERR_INVALID_MODEL;
    }

    for (i = 0U; i < model->num_features; ++i) {
        if (obcml_is_finite(model->weights[i]) == 0) {
            return OBCML_ERR_INVALID_MODEL;
        }
    }

    return OBCML_OK;
}

obcml_status_t obcml_linreg_init_static(
    obcml_linreg_model_t *model,
    uint32_t num_features,
    obcml_real_t intercept,
    const obcml_real_t *weights)
{
    if ((model == NULL) || (weights == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    model->num_features = num_features;
    model->intercept    = intercept;
    model->weights      = weights;

    return obcml_linreg_validate(model);
}

obcml_status_t obcml_linreg_load_from_buffer(
    obcml_linreg_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_real_t *weight_storage,
    uint32_t max_features)
{
    obcml_model_header_t header;
    obcml_status_t status;
    const uint8_t *payload;
    obcml_real_t intercept;
    uint32_t i;
    size_t expected_payload;

    if ((model == NULL) || (buf == NULL) || (weight_storage == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    status = obcml_parse_and_verify_header(buf, buf_len, &header);
    if (status != OBCML_OK) {
        return status;
    }

    if (header.algorithm_id != (uint16_t)OBCML_ALGO_LINEAR_REGRESSION) {
        return OBCML_ERR_UNSUPPORTED_ALGO;
    }
    if ((header.flags & OBCML_FLAG_FLOAT32) == 0U) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((header.num_features == 0U) || (header.num_features > OBCML_LINREG_MAX_FEATURES)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (header.num_features > max_features) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    /* Payload layout: intercept (4 B) + weights[num_features] (4 * D B). */
    if ((size_t)header.payload_size < 4U) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if (((size_t)header.payload_size - 4U) / 4U != (size_t)header.num_features) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    expected_payload = 4U + ((size_t)header.num_features * 4U);
    if ((size_t)header.payload_size != expected_payload) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    payload = &buf[OBCML_HEADER_SIZE];
    intercept = obcml_read_f32_le(&payload[0]);
    for (i = 0U; i < header.num_features; ++i) {
        weight_storage[i] = obcml_read_f32_le(&payload[4U + ((size_t)i * 4U)]);
    }

    return obcml_linreg_init_static(model, header.num_features, intercept, weight_storage);
}

obcml_status_t obcml_linreg_predict(
    const obcml_linreg_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_value)
{
    obcml_status_t status;
    obcml_real_t acc;
    uint32_t i;

    if ((model == NULL) || (features == NULL) || (out_value == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (model->weights == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_LINREG_MAX_FEATURES)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_features != model->num_features) {
        return OBCML_ERR_FEATURE_MISMATCH;
    }

    status = obcml_validate_features(features, num_features);
    if (status != OBCML_OK) {
        return status;
    }

    acc = model->intercept;
    for (i = 0U; i < model->num_features; ++i) {
        acc += model->weights[i] * features[i];
    }

    if (obcml_is_finite(acc) == 0) {
        return OBCML_ERR_INVALID_INPUT;
    }

    *out_value = acc;
    return OBCML_OK;
}

size_t obcml_linreg_memory_footprint(const obcml_linreg_model_t *model)
{
    if (model == NULL) {
        return 0U;
    }
    return sizeof(obcml_linreg_model_t) + ((size_t)model->num_features * sizeof(obcml_real_t));
}

