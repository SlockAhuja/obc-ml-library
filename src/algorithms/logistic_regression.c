/**
 * @file logistic_regression.c
 * @brief Portable, zero-allocation Binary & Multiclass Logistic Regression engine.
 */

#include "obcml/logistic_regression.h"

static uint32_t logreg_row_count(uint32_t num_classes)
{
    return (num_classes == 2U) ? 1U : num_classes;
}

obcml_status_t obcml_logreg_validate(const obcml_logreg_model_t *model)
{
    uint32_t rows;
    uint32_t r;
    uint32_t j;

    if ((model == NULL) || (model->weights == NULL) || (model->biases == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_LOGREG_MAX_FEATURES) ||
        (model->num_classes < 2U)   || (model->num_classes > OBCML_LOGREG_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    rows = logreg_row_count(model->num_classes);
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

obcml_status_t obcml_logreg_init_static(
    obcml_logreg_model_t *model,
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

    return obcml_logreg_validate(model);
}

obcml_status_t obcml_logreg_load_from_buffer(
    obcml_logreg_model_t *model,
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

    if (header.algorithm_id != (uint16_t)OBCML_ALGO_LOGISTIC_REGRESSION) {
        return OBCML_ERR_UNSUPPORTED_ALGO;
    }
    if ((header.flags & OBCML_FLAG_FLOAT32) == 0U) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((header.num_features == 0U) || (header.num_features > OBCML_LOGREG_MAX_FEATURES) ||
        (header.num_classes < 2U)   || (header.num_classes > OBCML_LOGREG_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    rows = logreg_row_count(header.num_classes);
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

    return obcml_logreg_init_static(
        model,
        header.num_features,
        header.num_classes,
        &param_storage[rows],
        &param_storage[0]
    );
}

obcml_status_t obcml_logreg_predict(
    const obcml_logreg_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    int32_t *out_class)
{
    obcml_status_t status;
    uint32_t rows;
    uint32_t r;
    uint32_t j;
    obcml_real_t best_z = 0.0f;
    int32_t best_c = 0;

    if ((model == NULL) || (features == NULL) || (out_class == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->weights == NULL) || (model->biases == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_LOGREG_MAX_FEATURES) ||
        (model->num_classes < 2U)   || (model->num_classes > OBCML_LOGREG_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_features != model->num_features) {
        return OBCML_ERR_FEATURE_MISMATCH;
    }

    status = obcml_validate_features(features, num_features);
    if (status != OBCML_OK) {
        return status;
    }

    if (model->num_classes == 2U) {
        obcml_real_t z = model->biases[0];
        for (j = 0U; j < model->num_features; ++j) {
            z += model->weights[j] * features[j];
        }
        if (obcml_is_finite(z) == 0) {
            return OBCML_ERR_INVALID_INPUT;
        }
        *out_class = (z > 0.0f) ? 1 : 0;
        return OBCML_OK;
    }

    rows = model->num_classes;
    for (r = 0U; r < rows; ++r) {
        obcml_real_t z = model->biases[r];
        const obcml_real_t *w_row = &model->weights[(size_t)r * model->num_features];
        for (j = 0U; j < model->num_features; ++j) {
            z += w_row[j] * features[j];
        }
        if (obcml_is_finite(z) == 0) {
            return OBCML_ERR_INVALID_INPUT;
        }
        if ((r == 0U) || (z > best_z)) {
            best_z = z;
            best_c = (int32_t)r;
        }
    }

    *out_class = best_c;
    return OBCML_OK;
}

obcml_status_t obcml_logreg_predict_proba(
    const obcml_logreg_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_probs,
    uint32_t max_classes,
    int32_t *out_class)
{
    obcml_status_t status;
    obcml_real_t logits[OBCML_LOGREG_MAX_CLASSES];
    uint32_t r;
    uint32_t j;
    int32_t best_c = 0;

    if ((model == NULL) || (features == NULL) || (out_probs == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->weights == NULL) || (model->biases == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_LOGREG_MAX_FEATURES) ||
        (model->num_classes < 2U)   || (model->num_classes > OBCML_LOGREG_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_features != model->num_features) {
        return OBCML_ERR_FEATURE_MISMATCH;
    }
    if (max_classes < model->num_classes) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    status = obcml_validate_features(features, num_features);
    if (status != OBCML_OK) {
        return status;
    }

    if (model->num_classes == 2U) {
        obcml_real_t z = model->biases[0];
        obcml_real_t p1;
        for (j = 0U; j < model->num_features; ++j) {
            z += model->weights[j] * features[j];
        }
        if (obcml_is_finite(z) == 0) {
            return OBCML_ERR_INVALID_INPUT;
        }
        p1 = obcml_sigmoidf(z);
        out_probs[0] = 1.0f - p1;
        out_probs[1] = p1;
        if (out_class != NULL) {
            *out_class = (z > 0.0f) ? 1 : 0;
        }
        return OBCML_OK;
    }

    for (r = 0U; r < model->num_classes; ++r) {
        obcml_real_t z = model->biases[r];
        const obcml_real_t *w_row = &model->weights[(size_t)r * model->num_features];
        for (j = 0U; j < model->num_features; ++j) {
            z += w_row[j] * features[j];
        }
        if (obcml_is_finite(z) == 0) {
            return OBCML_ERR_INVALID_INPUT;
        }
        logits[r] = z;
        if ((r == 0U) || (z > logits[best_c])) {
            best_c = (int32_t)r;
        }
    }

    status = obcml_softmax(logits, model->num_classes, out_probs);
    if (status != OBCML_OK) {
        return status;
    }
    if (out_class != NULL) {
        *out_class = best_c;
    }
    return OBCML_OK;
}

size_t obcml_logreg_memory_footprint(const obcml_logreg_model_t *model)
{
    uint32_t rows;
    if (model == NULL) {
        return 0U;
    }
    rows = logreg_row_count(model->num_classes);
    return sizeof(obcml_logreg_model_t) +
           ((size_t)rows * ((size_t)model->num_features + 1U) * sizeof(obcml_real_t));
}

