/**
 * @file test_naive_bayes.c
 * @brief Unit, zero-variance guard, probability, boundary, and error tests for Gaussian Naive Bayes (M5).
 */

#include <stdio.h>

#include "obcml/naive_bayes.h"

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

static obcml_real_t abs_f32(obcml_real_t x) { return (x < 0.0f) ? (-x) : x; }

static obcml_real_t bits_to_f32(uint32_t bits)
{
    obcml_real_t out = 0.0f;
    (void)obcml_memcpy_safe(&out, sizeof(out), &bits, sizeof(bits));
    return out;
}

int main(void)
{
    static const obcml_real_t lc[2] = { -2.531024f, -2.531024f };
    static const obcml_real_t mu[4] = { 0.0f, 0.0f, 5.0f, 5.0f };
    static const obcml_real_t iv[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    obcml_nb_model_t model;
    obcml_real_t probs[2];
    int32_t cls = -1;
    obcml_real_t x0[2] = { 0.2f, -0.1f };
    obcml_real_t x1[2] = { 4.8f, 5.1f };
    obcml_real_t x_nan[2] = { bits_to_f32(0x7FC00000U), 0.0f };

    ASSERT_EQ(OBCML_OK, obcml_nb_init_static(&model, 2U, 2U, lc, mu, iv));
    ASSERT_EQ(OBCML_OK, obcml_nb_predict(&model, x0, 2U, &cls));
    ASSERT_EQ(0, cls);
    ASSERT_EQ(OBCML_OK, obcml_nb_predict_proba(&model, x1, 2U, probs, 2U, &cls));
    ASSERT_EQ(1, cls);
    ASSERT_TRUE((probs[1] > 0.99f) && (abs_f32((probs[0] + probs[1]) - 1.0f) < 1e-5f));
    ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_nb_predict(&model, x_nan, 2U, &cls));

    /* Reject zero or negative inverse variance */
    {
        static const obcml_real_t bad_iv_zero[4] = { 1.0f, 0.0f, 1.0f, 1.0f };
        static const obcml_real_t bad_iv_neg[4]  = { 1.0f, -1.0f, 1.0f, 1.0f };
        obcml_nb_model_t bad;
        ASSERT_EQ(OBCML_ERR_INVALID_MODEL, obcml_nb_init_static(&bad, 2U, 2U, lc, mu, bad_iv_zero));
        ASSERT_EQ(OBCML_ERR_INVALID_MODEL, obcml_nb_init_static(&bad, 2U, 2U, lc, mu, bad_iv_neg));
    }

    printf("Naive Bayes C Tests: %d assertions run, %d failed.\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

