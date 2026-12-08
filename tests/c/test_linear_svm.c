/**
 * @file test_linear_svm.c
 * @brief Unit, decision-score, boundary, and error tests for Linear SVM (M4).
 */

#include <stdio.h>

#include "obcml/linear_svm.h"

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
    static const obcml_real_t bw[2] = { 1.5f, -2.0f };
    static const obcml_real_t bb[1] = { 0.5f };
    obcml_lsvm_model_t bm;
    obcml_real_t scores[3];
    int32_t cls = -1;
    obcml_real_t x1[2] = { 2.0f, 1.0f };   /* 0.5 + 3.0 - 2.0 = 1.5 -> class 1 */
    obcml_real_t x0[2] = { 1.0f, 1.0f };   /* 0.5 + 1.5 - 2.0 = 0.0 -> class 0 */
    obcml_real_t x_nan[2] = { 1.0f, bits_to_f32(0x7FC00000U) };

    ASSERT_EQ(OBCML_OK, obcml_lsvm_init_static(&bm, 2U, 2U, bw, bb));
    ASSERT_EQ(OBCML_OK, obcml_lsvm_decision_function(&bm, x1, 2U, scores, 3U));
    ASSERT_TRUE(abs_f32(scores[0] - 1.5f) < 1e-6f);
    ASSERT_EQ(OBCML_OK, obcml_lsvm_predict(&bm, x1, 2U, &cls));
    ASSERT_EQ(1, cls);
    ASSERT_EQ(OBCML_OK, obcml_lsvm_predict(&bm, x0, 2U, &cls));
    ASSERT_EQ(0, cls);
    ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_lsvm_predict(&bm, x_nan, 2U, &cls));
    ASSERT_EQ(OBCML_ERR_BUFFER_TOO_SMALL, obcml_lsvm_decision_function(&bm, x1, 2U, scores, 0U));

    {
        static const obcml_real_t mw[6] = { 1.0f, 0.0f,  0.0f, 1.0f,  -1.0f, -1.0f };
        static const obcml_real_t mb[3] = { 0.0f, 0.25f, -0.5f };
        obcml_lsvm_model_t mm;
        obcml_real_t xm[2] = { 0.1f, 0.5f };
        ASSERT_EQ(OBCML_OK, obcml_lsvm_init_static(&mm, 2U, 3U, mw, mb));
        ASSERT_EQ(OBCML_OK, obcml_lsvm_predict(&mm, xm, 2U, &cls));
        ASSERT_EQ(1, cls);
        ASSERT_EQ(OBCML_ERR_FEATURE_MISMATCH, obcml_lsvm_predict(&mm, xm, 1U, &cls));
    }

    printf("Linear SVM C Tests: %d assertions run, %d failed.\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

