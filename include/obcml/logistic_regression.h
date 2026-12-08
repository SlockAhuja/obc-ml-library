/**
 * @file logistic_regression.h
 * @brief Portable, zero-allocation Binary & Multiclass Logistic Regression API (Milestone 3).
 */

#ifndef OBCML_LOGISTIC_REGRESSION_H
#define OBCML_LOGISTIC_REGRESSION_H

#include "obcml/obcml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OBCML_LOGREG_MAX_FEATURES ((uint32_t)32767U)
#define OBCML_LOGREG_MAX_CLASSES  ((uint32_t)256U)

typedef struct {
    uint32_t            num_features;
    uint32_t            num_classes;
    const obcml_real_t *weights; /**< Row-major: (num_classes == 2 ? 1 : num_classes) x num_features */
    const obcml_real_t *biases;  /**< Length: (num_classes == 2 ? 1 : num_classes) */
} obcml_logreg_model_t;

obcml_status_t obcml_logreg_validate(const obcml_logreg_model_t *model);

obcml_status_t obcml_logreg_init_static(
    obcml_logreg_model_t *model,
    uint32_t num_features,
    uint32_t num_classes,
    const obcml_real_t *weights,
    const obcml_real_t *biases
);

/**
 * @brief Load OBCML v1/v2 Logistic Regression model into caller-provided @p param_storage.
 *
 * @param max_params Capacity of @p param_storage in floats (>= rows * (num_features + 1)).
 */
obcml_status_t obcml_logreg_load_from_buffer(
    obcml_logreg_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_real_t *param_storage,
    uint32_t max_params
);

obcml_status_t obcml_logreg_predict(
    const obcml_logreg_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    int32_t *out_class
);

obcml_status_t obcml_logreg_predict_proba(
    const obcml_logreg_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_probs,
    uint32_t max_classes,
    int32_t *out_class
);

size_t obcml_logreg_memory_footprint(const obcml_logreg_model_t *model);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_LOGISTIC_REGRESSION_H */
