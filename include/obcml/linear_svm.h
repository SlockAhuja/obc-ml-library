/**
 * @file linear_svm.h
 * @brief Portable, zero-allocation Binary & OvR Multiclass Linear SVM API (Milestone 4).
 */

#ifndef OBCML_LINEAR_SVM_H
#define OBCML_LINEAR_SVM_H

#include "obcml/obcml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OBCML_LSVM_MAX_FEATURES ((uint32_t)32767U)
#define OBCML_LSVM_MAX_CLASSES  ((uint32_t)256U)

typedef struct {
    uint32_t            num_features;
    uint32_t            num_classes;
    const obcml_real_t *weights; /**< Row-major: (num_classes == 2 ? 1 : num_classes) x num_features */
    const obcml_real_t *biases;  /**< Length: (num_classes == 2 ? 1 : num_classes) */
} obcml_lsvm_model_t;

obcml_status_t obcml_lsvm_validate(const obcml_lsvm_model_t *model);

obcml_status_t obcml_lsvm_init_static(
    obcml_lsvm_model_t *model,
    uint32_t num_features,
    uint32_t num_classes,
    const obcml_real_t *weights,
    const obcml_real_t *biases
);

obcml_status_t obcml_lsvm_load_from_buffer(
    obcml_lsvm_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_real_t *param_storage,
    uint32_t max_params
);

obcml_status_t obcml_lsvm_decision_function(
    const obcml_lsvm_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_scores,
    uint32_t max_scores
);

obcml_status_t obcml_lsvm_predict(
    const obcml_lsvm_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    int32_t *out_class
);

size_t obcml_lsvm_memory_footprint(const obcml_lsvm_model_t *model);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_LINEAR_SVM_H */
