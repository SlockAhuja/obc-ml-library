/**
 * @file test_neural_network.c
 * @brief Unit, activation, dimension, ping-pong scratch, overflow, and loader tests for M6 NN.
 */

#include <stdio.h>

#include "obcml/neural_network.h"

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
    /* 3-layer network: 2 -> 3 (ReLU) -> 2 (Tanh) -> 3 (Softmax) */
    static const obcml_real_t l0_b[3] = { 0.1f, -0.2f, 0.0f };
    static const obcml_real_t l0_w[6] = { 1.0f, 0.5f,  -1.0f, 1.0f,  0.2f, 0.3f };
    static const obcml_real_t l1_b[2] = { 0.0f, 0.1f };
    static const obcml_real_t l1_w[6] = { 1.0f, -0.5f, 0.2f,  0.1f, 0.8f, -0.3f };
    static const obcml_real_t l2_b[3] = { 0.0f, 0.0f, 0.0f };
    static const obcml_real_t l2_w[6] = { 2.0f, -1.0f,  -1.0f, 2.0f,  0.1f, 0.1f };
    static const obcml_dense_layer_t layers[3] = {
        { 2U, 3U, OBCML_ACT_RELU,    l0_w, l0_b },
        { 3U, 2U, OBCML_ACT_TANH,    l1_w, l1_b },
        { 2U, 3U, OBCML_ACT_SOFTMAX, l2_w, l2_b }
    };

    obcml_nn_model_t model;
    obcml_real_t scratch_a[4];
    obcml_real_t scratch_b[4];
    obcml_real_t probs[3];
    int32_t cls = -1;
    obcml_real_t x[2] = { 2.0f, 1.0f };
    obcml_real_t x_nan[2] = { bits_to_f32(0x7FC00000U), 1.0f };
    obcml_real_t x_ovf[2] = { bits_to_f32(0x7F7FFFFFU), 1.0f };

    ASSERT_EQ(OBCML_OK, obcml_nn_init_static(&model, 3U, 2U, 3U, layers));
    ASSERT_TRUE(obcml_nn_mac_count(&model) == 18ULL);
    ASSERT_EQ(OBCML_OK, obcml_nn_forward(&model, x, 2U, scratch_a, scratch_b, 4U, probs, 3U));
    ASSERT_TRUE(abs_f32((probs[0] + probs[1] + probs[2]) - 1.0f) < 1e-5f);
    ASSERT_EQ(OBCML_OK, obcml_nn_predict(&model, x, 2U, scratch_a, scratch_b, 4U, &cls));
    ASSERT_EQ(0, cls);

    /* Guard checks */
    ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_nn_predict(&model, x_nan, 2U, scratch_a, scratch_b, 4U, &cls));
    ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_nn_predict(&model, x_ovf, 2U, scratch_a, scratch_b, 4U, &cls));
    ASSERT_EQ(OBCML_ERR_INVALID_INPUT, obcml_nn_predict(&model, x, 2U, scratch_a, scratch_a, 4U, &cls)); /* aliased scratch */
    ASSERT_EQ(OBCML_ERR_BUFFER_TOO_SMALL, obcml_nn_predict(&model, x, 2U, scratch_a, scratch_b, 2U, &cls));
    ASSERT_EQ(OBCML_ERR_FEATURE_MISMATCH, obcml_nn_predict(&model, x, 1U, scratch_a, scratch_b, 4U, &cls));

    /* Invalid layer chaining / hidden softmax rejected */
    {
        obcml_dense_layer_t bad_layers[2] = {
            { 2U, 3U, OBCML_ACT_SOFTMAX, l0_w, l0_b },
            { 3U, 2U, OBCML_ACT_LINEAR,  l1_w, l1_b }
        };
        obcml_nn_model_t bad_m;
        ASSERT_EQ(OBCML_ERR_INVALID_MODEL, obcml_nn_init_static(&bad_m, 2U, 2U, 2U, bad_layers));
        bad_layers[0].activation = OBCML_ACT_RELU;
        bad_layers[1].in_dim = 4U; /* mismatch */
        ASSERT_EQ(OBCML_ERR_INVALID_MODEL, obcml_nn_init_static(&bad_m, 2U, 2U, 2U, bad_layers));
    }

    printf("Neural Network C Tests: %d assertions run, %d failed.\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

