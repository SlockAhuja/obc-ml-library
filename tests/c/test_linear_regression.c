/**
 * @file test_linear_regression.c
 * @brief Unit, boundary, overflow, and loader tests for Linear Regression (M2) and OBCML v2.
 */

#include <stdio.h>

#include "obcml/linear_regression.h"

static int g_run = 0;
static int g_fail = 0;

#define ASSERT_TRUE(c)                                                          \
    do {                                                                        \
        ++g_run;                                                                \
        if (!(c)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #c);      \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

#define ASSERT_EQ(exp, act)                                                     \
    do {                                                                        \
        int32_t _e = (int32_t)(exp);                                            \
        int32_t _a = (int32_t)(act);                                            \
        ++g_run;                                                                \
        if (_e != _a) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: exp %d got %d\n",                    \
                    __FILE__, __LINE__, (int)_e, (int)_a);                      \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

static obcml_real_t bits_to_f32(uint32_t bits)
{
    obcml_real_t out = 0.0f;
    (void)obcml_memcpy_safe(&out, sizeof(out), &bits, sizeof(bits));
    return out;
}

static void write_u16_le(uint8_t *dst, uint16_t v)
{
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8U) & 0xFFU);
}

static void write_u32_le(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8U) & 0xFFU);
    dst[2] = (uint8_t)((v >> 16U) & 0xFFU);
    dst[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static void write_f32_le(uint8_t *dst, obcml_real_t v)
{
    uint32_t raw = 0U;
    (void)obcml_memcpy_safe(&raw, sizeof(raw), &v, sizeof(v));
    write_u32_le(dst, raw);
}

static size_t build_linreg_v2_blob(
    uint8_t *buf,
    uint32_t num_features,
    obcml_real_t intercept,
    const obcml_real_t *weights)
{
    uint32_t payload_size = 4U + (num_features * 4U);
    uint8_t *payload = &buf[OBCML_HEADER_SIZE];
    uint32_t i;
    uint32_t pcrc;
    uint32_t hcrc;

    write_f32_le(&payload[0], intercept);
    for (i = 0U; i < num_features; ++i) {
        write_f32_le(&payload[4U + (i * 4U)], weights[i]);
    }
    pcrc = obcml_crc32(payload, payload_size);

    buf[0] = OBCML_MAGIC_0;
    buf[1] = OBCML_MAGIC_1;
    buf[2] = OBCML_MAGIC_2;
    buf[3] = OBCML_MAGIC_3;
    write_u16_le(&buf[4], OBCML_FORMAT_VERSION_V2);
    write_u16_le(&buf[6], (uint16_t)OBCML_ALGO_LINEAR_REGRESSION);
    write_u32_le(&buf[8], num_features);
    write_u32_le(&buf[12], 1U);
    write_u32_le(&buf[16], payload_size);
    write_u32_le(&buf[20], pcrc);
    write_u32_le(&buf[24], OBCML_FLAG_FLOAT32);
    hcrc = obcml_crc32(buf, 28U);
    write_u32_le(&buf[28], hcrc);

    return OBCML_HEADER_SIZE + (size_t)payload_size;
}

static obcml_real_t abs_f32(obcml_real_t x)
{
    return (x < 0.0f) ? (-x) : x;
}

int main(void)
{
    static const obcml_real_t w[3] = { 2.0f, -3.5f, 0.25f };
    obcml_linreg_model_t model;
    obcml_real_t storage[8];
    uint8_t blob[128];
    size_t blob_len;
    obcml_real_t x[3] = { 4.0f, 2.0f, 8.0f };
    obcml_real_t out = 0.0f;

    /* 1. Static init & prediction: 1.5 + 2*4 - 3.5*2 + 0.25*8 = 4.5 */
    ASSERT_EQ(OBCML_OK, obcml_linreg_init_static(&model, 3U, 1.5f, w));
    ASSERT_EQ(OBCML_OK, obcml_linreg_predict(&model, x, 3U, &out));
    ASSERT_TRUE(abs_f32(out - 4.5f) < 1e-6f);
    ASSERT_TRUE(obcml_linreg_memory_footprint(&model) == sizeof(obcml_linreg_model_t) + 3U * sizeof(obcml_real_t));

    /* 2. OBCML v2 binary load & header CRC tamper protection */
    blob_len = build_linreg_v2_blob(blob, 3U, 1.5f, w);
    ASSERT_EQ(OBCML_OK, obcml_linreg_load_from_buffer(&model, blob, blob_len, storage, 8U));
    ASSERT_EQ(OBCML_OK, obcml_linreg_predict(&model, x, 3U, &out));
    ASSERT_TRUE(abs_f32(out - 4.5f) < 1e-6f);

    /* Tamper num_features (offset 8) -> caught by v2 header CRC! */
    blob[8] ^= 0x04U;
    ASSERT_EQ(OBCML_ERR_CRC_MISMATCH, obcml_linreg_load_from_buffer(&model, blob, blob_len, storage, 8U));
    blob[8] ^= 0x04U;

    /* Buffer too small */
    ASSERT_EQ(OBCML_ERR_BUFFER_TOO_SMALL, obcml_linreg_load_from_buffer(&model, blob, blob_len, storage, 2U));

    /* 3. Numerical edge & error handling */
    {
        obcml_real_t x_nan[3] = { 1.0f, bits_to_f32(0x7FC00000U), 1.0f };
        obcml_real_t x_inf[3] = { bits_to_f32(0x7F800000U), 1.0f, 1.0f };
        obcml_real_t x_ovf[3] = { bits_to_f32(0x7F7FFFFFU), 1.0f, 1.0f };
        obcml_real_t bad_w[3] = { 1.0f, bits_to_f32(0x7FC00000U), 1.0f };
        obcml_linreg_model_t bad_m;

        ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_linreg_predict(&model, x_nan, 3U, &out));
        ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_linreg_predict(&model, x_inf, 3U, &out));
        ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_linreg_predict(&model, x_ovf, 3U, &out));
        ASSERT_EQ(OBCML_ERR_FEATURE_MISMATCH, obcml_linreg_predict(&model, x, 2U, &out));
        ASSERT_EQ(OBCML_ERR_NULL_POINTER, obcml_linreg_predict(NULL, x, 3U, &out));
        ASSERT_EQ(OBCML_ERR_NULL_POINTER, obcml_linreg_predict(&model, NULL, 3U, &out));
        ASSERT_EQ(OBCML_ERR_NULL_POINTER, obcml_linreg_predict(&model, x, 3U, NULL));

        ASSERT_EQ(OBCML_ERR_INVALID_MODEL, obcml_linreg_init_static(&bad_m, 3U, 0.0f, bad_w));
        ASSERT_EQ(OBCML_ERR_INVALID_MODEL, obcml_linreg_init_static(&bad_m, 0U, 0.0f, w));
        ASSERT_EQ(OBCML_ERR_INVALID_MODEL, obcml_linreg_init_static(&bad_m, 32768U, 0.0f, w));
    }

    printf("Linear Regression C Tests: %d assertions run, %d failed.\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

