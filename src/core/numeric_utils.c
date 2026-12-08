/**
 * @file numeric_utils.c
 * @brief IEEE-754 single-precision finiteness and feature vector validation.
 */

#include "obcml/obcml.h"

/* Enforce 32-bit IEEE-754 scalar assumption at compile time. */
typedef char obcml_check_f32_size[(sizeof(obcml_real_t) == 4U) ? 1 : -1];

int32_t obcml_is_finite(obcml_real_t x)
{
    uint32_t bits = 0U;
    (void)obcml_memcpy_safe(&bits, sizeof(bits), &x, sizeof(x));

    /* IEEE-754 binary32: exponent is bits [30:23]; all-ones (0xFF) is Inf or NaN. */
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        return 0;
    }
    return 1;
}

obcml_status_t obcml_validate_features(const obcml_real_t *features, uint32_t num_features)
{
    uint32_t i;

    if (features == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (num_features == 0U) {
        return OBCML_ERR_FEATURE_MISMATCH;
    }

    for (i = 0U; i < num_features; ++i) {
        if (obcml_is_finite(features[i]) == 0) {
            return OBCML_ERR_INVALID_INPUT;
        }
    }

    return OBCML_OK;
}

obcml_real_t obcml_expf(obcml_real_t x)
{
    /* Cody-Waite range reduction: x = k * ln(2) + r, |r| <= ln(2)/2 */
    const obcml_real_t inv_ln2 = 1.4426950408889634f;
    const obcml_real_t ln2_hi  = 0.6931457519531250f;
    const obcml_real_t ln2_lo  = 1.4286067653301870e-6f;
    obcml_real_t kf;
    int32_t k;
    obcml_real_t r;
    obcml_real_t poly;
    uint32_t pow2_bits;
    obcml_real_t scale = 1.0f;

    if (obcml_is_finite(x) == 0) {
        uint32_t raw = 0U;
        (void)obcml_memcpy_safe(&raw, sizeof(raw), &x, sizeof(x));
        if ((raw & 0x007FFFFFU) != 0U) {
            return x; /* NaN propagates */
        }
        return ((raw & 0x80000000U) != 0U) ? 0.0f : x; /* -Inf -> 0, +Inf -> +Inf */
    }

    if (x <= -88.0f) {
        return 0.0f;
    }
    if (x >= 88.0f) {
        uint32_t flt_max_bits = 0x7F7FFFFFU;
        obcml_real_t flt_max = 0.0f;
        (void)obcml_memcpy_safe(&flt_max, sizeof(flt_max), &flt_max_bits, sizeof(flt_max_bits));
        return flt_max;
    }

    kf = x * inv_ln2;
    k = (kf >= 0.0f) ? (int32_t)(kf + 0.5f) : (int32_t)(kf - 0.5f);
    r = (x - ((obcml_real_t)k * ln2_hi)) - ((obcml_real_t)k * ln2_lo);

    /* Degree-7 Taylor polynomial over |r| <= 0.3466 (truncation err < 1e-8) */
    poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
           r * (0.041666668f + r * (0.008333334f + r * (0.0013888889f +
           r * 0.0001984127f))))));

    if (k < -126) {
        return 0.0f;
    }
    if (k > 127) {
        uint32_t flt_max_bits = 0x7F7FFFFFU;
        obcml_real_t flt_max = 0.0f;
        (void)obcml_memcpy_safe(&flt_max, sizeof(flt_max), &flt_max_bits, sizeof(flt_max_bits));
        return flt_max;
    }

    pow2_bits = (uint32_t)(k + 127) << 23U;
    (void)obcml_memcpy_safe(&scale, sizeof(scale), &pow2_bits, sizeof(pow2_bits));
    return poly * scale;
}

obcml_real_t obcml_sigmoidf(obcml_real_t x)
{
    if (obcml_is_finite(x) == 0) {
        return 0.0f;
    }
    if (x >= 0.0f) {
        obcml_real_t e = obcml_expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        obcml_real_t e = obcml_expf(x);
        return e / (1.0f + e);
    }
}

obcml_real_t obcml_tanhf(obcml_real_t x)
{
    obcml_real_t abs_x;
    obcml_real_t e;
    obcml_real_t res;

    if (obcml_is_finite(x) == 0) {
        return 0.0f;
    }
    abs_x = (x < 0.0f) ? (-x) : x;
    if (abs_x >= 10.0f) {
        return (x < 0.0f) ? -1.0f : 1.0f;
    }
    if (abs_x < 1.0e-4f) {
        obcml_real_t x2 = x * x;
        return x * (1.0f - (x2 * 0.33333334f));
    }
    e = obcml_expf(-2.0f * abs_x);
    res = (1.0f - e) / (1.0f + e);
    return (x < 0.0f) ? (-res) : res;
}

obcml_status_t obcml_softmax(
    const obcml_real_t *logits,
    uint32_t len,
    obcml_real_t *out_probs)
{
    uint32_t i;
    obcml_real_t max_val;
    obcml_real_t sum = 0.0f;

    if ((logits == NULL) || (out_probs == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (len == 0U) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (obcml_validate_features(logits, len) != OBCML_OK) {
        return OBCML_ERR_INVALID_INPUT;
    }

    max_val = logits[0];
    for (i = 1U; i < len; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }

    for (i = 0U; i < len; ++i) {
        obcml_real_t e = obcml_expf(logits[i] - max_val);
        out_probs[i] = e;
        sum += e;
    }

    if ((obcml_is_finite(sum) == 0) || (sum <= 0.0f)) {
        return OBCML_ERR_INVALID_INPUT;
    }

    for (i = 0U; i < len; ++i) {
        out_probs[i] /= sum;
    }

    return OBCML_OK;
}

