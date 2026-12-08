/**
 * @file naive_bayes.c
 * @brief Portable, zero-allocation Gaussian Naive Bayes inference engine.
 */

#include "obcml/naive_bayes.h"

obcml_status_t obcml_nb_validate(const obcml_nb_model_t *model)
{
    uint32_t c;
    uint32_t j;

    if ((model == NULL) ||
        (model->class_log_constants == NULL) ||
        (model->means == NULL) ||
        (model->inv_variances == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_NB_MAX_FEATURES) ||
        (model->num_classes < 2U)   || (model->num_classes > OBCML_NB_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    for (c = 0U; c < model->num_classes; ++c) {
        if (obcml_is_finite(model->class_log_constants[c]) == 0) {
            return OBCML_ERR_INVALID_MODEL;
        }
        for (j = 0U; j < model->num_features; ++j) {
            size_t idx = ((size_t)c * model->num_features) + j;
            obcml_real_t iv = model->inv_variances[idx];
            if ((obcml_is_finite(model->means[idx]) == 0) ||
                (obcml_is_finite(iv) == 0) ||
                (iv <= 0.0f)) {
                return OBCML_ERR_INVALID_MODEL;
            }
        }
    }

    return OBCML_OK;
}

obcml_status_t obcml_nb_init_static(
    obcml_nb_model_t *model,
    uint32_t num_features,
    uint32_t num_classes,
    const obcml_real_t *class_log_constants,
    const obcml_real_t *means,
    const obcml_real_t *inv_variances)
{
    if ((model == NULL) || (class_log_constants == NULL) ||
        (means == NULL) || (inv_variances == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    model->num_features        = num_features;
    model->num_classes         = num_classes;
    model->class_log_constants = class_log_constants;
    model->means               = means;
    model->inv_variances       = inv_variances;

    return obcml_nb_validate(model);
}

obcml_status_t obcml_nb_load_from_buffer(
    obcml_nb_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_real_t *param_storage,
    uint32_t max_params)
{
    obcml_model_header_t header;
    obcml_status_t status;
    size_t matrix_floats;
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
    if (header.algorithm_id != (uint16_t)OBCML_ALGO_NAIVE_BAYES) {
        return OBCML_ERR_UNSUPPORTED_ALGO;
    }
    if ((header.flags & OBCML_FLAG_FLOAT32) == 0U) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((header.num_features == 0U) || (header.num_features > OBCML_NB_MAX_FEATURES) ||
        (header.num_classes < 2U)   || (header.num_classes > OBCML_NB_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    matrix_floats = (size_t)header.num_classes * (size_t)header.num_features;
    total_floats = (size_t)header.num_classes + (2U * matrix_floats);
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

    return obcml_nb_init_static(
        model,
        header.num_features,
        header.num_classes,
        &param_storage[0],
        &param_storage[header.num_classes],
        &param_storage[(size_t)header.num_classes + matrix_floats]
    );
}

static obcml_status_t nb_compute_log_joints(
    const obcml_nb_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_log_joints,
    int32_t *out_best_class)
{
    obcml_status_t status;
    uint32_t c;
    uint32_t j;
    obcml_real_t best_val = 0.0f;
    int32_t best_c = 0;

    if ((model == NULL) || (features == NULL) || (out_log_joints == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->class_log_constants == NULL) ||
        (model->means == NULL) ||
        (model->inv_variances == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > OBCML_NB_MAX_FEATURES) ||
        (model->num_classes < 2U)   || (model->num_classes > OBCML_NB_MAX_CLASSES)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_features != model->num_features) {
        return OBCML_ERR_FEATURE_MISMATCH;
    }

    status = obcml_validate_features(features, num_features);
    if (status != OBCML_OK) {
        return status;
    }

    for (c = 0U; c < model->num_classes; ++c) {
        size_t offset = (size_t)c * model->num_features;
        obcml_real_t quad = 0.0f;
        obcml_real_t log_j;

        for (j = 0U; j < model->num_features; ++j) {
            obcml_real_t diff = features[j] - model->means[offset + j];
            quad += diff * diff * model->inv_variances[offset + j];
        }
        log_j = model->class_log_constants[c] - (0.5f * quad);
        if (obcml_is_finite(log_j) == 0) {
            return OBCML_ERR_INVALID_INPUT;
        }
        out_log_joints[c] = log_j;
        if ((c == 0U) || (log_j > best_val)) {
            best_val = log_j;
            best_c = (int32_t)c;
        }
    }

    if (out_best_class != NULL) {
        *out_best_class = best_c;
    }
    return OBCML_OK;
}

obcml_status_t obcml_nb_predict(
    const obcml_nb_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    int32_t *out_class)
{
    obcml_real_t log_joints[OBCML_NB_MAX_CLASSES];

    if (out_class == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    return nb_compute_log_joints(model, features, num_features, log_joints, out_class);
}

obcml_status_t obcml_nb_predict_proba(
    const obcml_nb_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_probs,
    uint32_t max_classes,
    int32_t *out_class)
{
    obcml_real_t log_joints[OBCML_NB_MAX_CLASSES];
    obcml_status_t status;
    int32_t best_c = 0;

    if (out_probs == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model != NULL) && (max_classes < model->num_classes)) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    status = nb_compute_log_joints(model, features, num_features, log_joints, &best_c);
    if (status != OBCML_OK) {
        return status;
    }
    status = obcml_softmax(log_joints, model->num_classes, out_probs);
    if (status != OBCML_OK) {
        return status;
    }
    if (out_class != NULL) {
        *out_class = best_c;
    }
    return OBCML_OK;
}

size_t obcml_nb_memory_footprint(const obcml_nb_model_t *model)
{
    size_t mat;
    if (model == NULL) {
        return 0U;
    }
    mat = (size_t)model->num_classes * (size_t)model->num_features;
    return sizeof(obcml_nb_model_t) +
           (((size_t)model->num_classes + (2U * mat)) * sizeof(obcml_real_t));
}

