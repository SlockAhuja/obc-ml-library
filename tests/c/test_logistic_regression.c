/**
 * @file test_logistic_regression.c
 * @brief Unit, sigmoid/softmax stability, boundary, and loader tests for Logistic Regression (M3).
 */

#include <stdio.h>

#include "obcml/logistic_regression.h"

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
    /* 1. Freestanding expf / sigmoidf / tanhf / softmax accuracy & stability */
    ASSERT_TRUE(abs_f32(obcml_expf(0.0f) - 1.0f) < 1e-6f);
    ASSERT_TRUE(abs_f32(obcml_expf(1.0f) - 2.7182818f) < 1e-5f);
    ASSERT_TRUE(abs_f32(obcml_expf(-1.0f) - 0.36787944f) < 1e-6f);
    ASSERT_TRUE(obcml_expf(-200.0f) == 0.0f);
    ASSERT_TRUE(abs_f32(obcml_sigmoidf(0.0f) - 0.5f) < 1e-6f);
    ASSERT_TRUE(obcml_sigmoidf(100.0f) == 1.0f);
    ASSERT_TRUE(obcml_sigmoidf(-100.0f) == 0.0f);
    ASSERT_TRUE(abs_f32(obcml_tanhf(0.0f)) < 1e-7f);
    ASSERT_TRUE(obcml_tanhf(50.0f) == 1.0f);
    ASSERT_TRUE(obcml_tanhf(-50.0f) == -1.0f);

    {
        obcml_real_t logits[3] = { 1000.0f, 1001.0f, 999.0f };
        obcml_real_t probs[3] = { 0.0f, 0.0f, 0.0f };
        ASSERT_EQ(OBCML_OK, obcml_softmax(logits, 3U, probs));
        ASSERT_TRUE(abs_f32((probs[0] + probs[1] + probs[2]) - 1.0f) < 1e-5f);
        ASSERT_TRUE((probs[1] > probs[0]) && (probs[0] > probs[2]));
    }

    /* 2. Binary Logistic Regression */
    {
        static const obcml_real_t bw[2] = { 2.0f, -1.0f };
        static const obcml_real_t bb[1] = { -0.5f };
        obcml_logreg_model_t bm;
        obcml_real_t probs[2];
        int32_t cls = -1;
        obcml_real_t x_pos[2] = { 2.0f, 1.0f };  /* z = 2.5 > 0 -> class 1 */
        obcml_real_t x_zero[2] = { 0.25f, 0.0f }; /* z = 0.0 -> class 0 */
        obcml_real_t x_nan[2] = { bits_to_f32(0x7FC00000U), 0.0f };

        ASSERT_EQ(OBCML_OK, obcml_logreg_init_static(&bm, 2U, 2U, bw, bb));
        ASSERT_EQ(OBCML_OK, obcml_logreg_predict(&bm, x_pos, 2U, &cls));
        ASSERT_EQ(1, cls);
        ASSERT_EQ(OBCML_OK, obcml_logreg_predict(&bm, x_zero, 2U, &cls));
        ASSERT_EQ(0, cls);
        ASSERT_EQ(OBCML_OK, obcml_logreg_predict_proba(&bm, x_pos, 2U, probs, 2U, &cls));
        ASSERT_EQ(1, cls);
        ASSERT_TRUE((probs[1] > 0.9f) && (abs_f32((probs[0] + probs[1]) - 1.0f) < 1e-6f));
        ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_logreg_predict(&bm, x_nan, 2U, &cls));
        ASSERT_EQ(OBCML_ERR_BUFFER_TOO_SMALL, obcml_logreg_predict_proba(&bm, x_pos, 2U, probs, 1U, &cls));
    }

    /* 3. Multiclass Logistic Regression */
    {
        static const obcml_real_t mw[6] = { 1.0f, 0.0f,  0.0f, 1.0f,  -1.0f, -1.0f };
        static const obcml_real_t mb[3] = { 0.0f, 0.0f, 0.0f };
        obcml_logreg_model_t mm;
        obcml_real_t probs[3];
        int32_t cls = -1;
        obcml_real_t x2[2] = { -2.0f, -2.0f };

        ASSERT_EQ(OBCML_OK, obcml_logreg_init_static(&mm, 2U, 3U, mw, mb));
        ASSERT_EQ(OBCML_OK, obcml_logreg_predict_proba(&mm, x2, 2U, probs, 3U, &cls));
        ASSERT_EQ(2, cls);
        ASSERT_TRUE(probs[2] > 0.95f);
        ASSERT_EQ(OBCML_ERR_INVALID_MODEL, obcml_logreg_init_static(&mm, 2U, 1U, mw, mb));
    }

    printf("Logistic Regression C Tests: %d assertions run, %d failed.\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

