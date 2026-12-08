/**
 * @file naive_bayes.h
 * @brief Portable, zero-allocation Gaussian Naive Bayes API (Milestone 5).
 */

#ifndef OBCML_NAIVE_BAYES_H
#define OBCML_NAIVE_BAYES_H

#include "obcml/obcml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OBCML_NB_MAX_FEATURES ((uint32_t)32767U)
#define OBCML_NB_MAX_CLASSES  ((uint32_t)256U)

typedef struct {
    uint32_t            num_features;
    uint32_t            num_classes;
    const obcml_real_t *class_log_constants; /**< Precomputed log P(y=c) - 0.5 * sum log(2*pi*var) [C] */
    const obcml_real_t *means;               /**< Row-major [C x D] */
    const obcml_real_t *inv_variances;       /**< Row-major 1/var [C x D], strictly > 0 */
} obcml_nb_model_t;

obcml_status_t obcml_nb_validate(const obcml_nb_model_t *model);

obcml_status_t obcml_nb_init_static(
    obcml_nb_model_t *model,
    uint32_t num_features,
    uint32_t num_classes,
    const obcml_real_t *class_log_constants,
    const obcml_real_t *means,
    const obcml_real_t *inv_variances
);

/**
 * @brief Load Gaussian Naive Bayes model into caller-provided @p param_storage.
 *
 * @param max_params Capacity in floats (>= num_classes * (1 + 2 * num_features)).
 */
obcml_status_t obcml_nb_load_from_buffer(
    obcml_nb_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_real_t *param_storage,
    uint32_t max_params
);

obcml_status_t obcml_nb_predict(
    const obcml_nb_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    int32_t *out_class
);

obcml_status_t obcml_nb_predict_proba(
    const obcml_nb_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_probs,
    uint32_t max_classes,
    int32_t *out_class
);

size_t obcml_nb_memory_footprint(const obcml_nb_model_t *model);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_NAIVE_BAYES_H */
