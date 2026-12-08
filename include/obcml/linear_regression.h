/**
 * @file linear_regression.h
 * @brief Portable, zero-allocation Linear Regression inference API (Milestone 2).
 */

#ifndef OBCML_LINEAR_REGRESSION_H
#define OBCML_LINEAR_REGRESSION_H

#include "obcml/obcml.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Maximum supported input features for Linear Regression. */
#define OBCML_LINREG_MAX_FEATURES ((uint32_t)32767U)

typedef struct {
    uint32_t            num_features;
    obcml_real_t        intercept;
    const obcml_real_t *weights;
} obcml_linreg_model_t;

obcml_status_t obcml_linreg_validate(const obcml_linreg_model_t *model);

obcml_status_t obcml_linreg_init_static(
    obcml_linreg_model_t *model,
    uint32_t num_features,
    obcml_real_t intercept,
    const obcml_real_t *weights
);

obcml_status_t obcml_linreg_load_from_buffer(
    obcml_linreg_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_real_t *weight_storage,
    uint32_t max_features
);

obcml_status_t obcml_linreg_predict(
    const obcml_linreg_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    obcml_real_t *out_value
);

size_t obcml_linreg_memory_footprint(const obcml_linreg_model_t *model);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_LINEAR_REGRESSION_H */
