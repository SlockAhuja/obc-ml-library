/**
 * @file test_decision_tree.c
 * @brief Unit, model-loading, boundary, and error-handling tests for obc-ml-library.
 */

#include <stdio.h>
#include <string.h>

#include "obcml/decision_tree.h"

static int g_tests_run = 0;
static int g_tests_failed = 0;

#define ASSERT_TRUE(cond)                                                       \
    do {                                                                        \
        ++g_tests_run;                                                          \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_tests_failed;                                                   \
        }                                                                       \
    } while (0)

#define ASSERT_EQ_INT(expected, actual)                                         \
    do {                                                                        \
        int32_t _exp = (int32_t)(expected);                                     \
        int32_t _act = (int32_t)(actual);                                       \
        ++g_tests_run;                                                          \
        if (_exp != _act) {                                                     \
            fprintf(stderr, "FAIL [%s:%d]: expected %d, got %d\n",              \
                    __FILE__, __LINE__, (int)_exp, (int)_act);                  \
            ++g_tests_failed;                                                   \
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

static void write_i16_le(uint8_t *dst, int16_t v)
{
    uint16_t raw = 0U;
    (void)obcml_memcpy_safe(&raw, sizeof(raw), &v, sizeof(v));
    write_u16_le(dst, raw);
}

static void write_i32_le(uint8_t *dst, int32_t v)
{
    uint32_t raw = 0U;
    (void)obcml_memcpy_safe(&raw, sizeof(raw), &v, sizeof(v));
    write_u32_le(dst, raw);
}

static void write_f32_le(uint8_t *dst, obcml_real_t v)
{
    uint32_t raw = 0U;
    (void)obcml_memcpy_safe(&raw, sizeof(raw), &v, sizeof(v));
    write_u32_le(dst, raw);
}

/* Helper to build a valid .obcml buffer in memory from a node array. */
static size_t build_dt_blob(
    uint8_t *buf,
    uint32_t num_features,
    uint32_t num_classes,
    uint32_t num_nodes,
    uint32_t max_depth,
    uint32_t root_index,
    const obcml_dt_node_t *nodes)
{
    uint32_t payload_size = 16U + (num_nodes * 16U);
    uint8_t *payload = &buf[OBCML_HEADER_SIZE];
    uint32_t i;
    uint32_t crc;

    write_u32_le(&payload[0], num_nodes);
    write_u32_le(&payload[4], max_depth);
    write_u32_le(&payload[8], root_index);
    write_u32_le(&payload[12], 0U);

    for (i = 0U; i < num_nodes; ++i) {
        uint8_t *rec = &payload[16U + (i * 16U)];
        write_f32_le(&rec[0], nodes[i].threshold);
        write_i32_le(&rec[4], nodes[i].left_child);
        write_i32_le(&rec[8], nodes[i].right_child);
        write_i16_le(&rec[12], nodes[i].feature_index);
        write_i16_le(&rec[14], nodes[i].class_label);
    }

    crc = obcml_crc32(payload, (size_t)payload_size);

    buf[0] = OBCML_MAGIC_0;
    buf[1] = OBCML_MAGIC_1;
    buf[2] = OBCML_MAGIC_2;
    buf[3] = OBCML_MAGIC_3;
    write_u16_le(&buf[4], OBCML_FORMAT_VERSION);
    write_u16_le(&buf[6], (uint16_t)OBCML_ALGO_DECISION_TREE);
    write_u32_le(&buf[8], num_features);
    write_u32_le(&buf[12], num_classes);
    write_u32_le(&buf[16], payload_size);
    write_u32_le(&buf[20], crc);
    write_u32_le(&buf[24], OBCML_FLAG_FLOAT32);
    write_u32_le(&buf[28], 0U);

    return OBCML_HEADER_SIZE + (size_t)payload_size;
}

static void test_core_utilities(void)
{
    const uint8_t crc_vec[] = "123456789";
    uint8_t buf[8];
    obcml_real_t nan_val = bits_to_f32(0x7FC00000U);
    obcml_real_t pos_inf = bits_to_f32(0x7F800000U);
    obcml_real_t neg_inf = bits_to_f32(0xFF800000U);
    obcml_real_t neg_zero = bits_to_f32(0x80000000U);

    /* Standard IEEE 802.3 CRC-32 check value. */
    ASSERT_TRUE(obcml_crc32(crc_vec, 9U) == 0xCBF43926U);
    ASSERT_TRUE(obcml_crc32(crc_vec, 0U) == 0x00000000U);

    ASSERT_EQ_INT(1, obcml_is_finite(0.0f));
    ASSERT_EQ_INT(1, obcml_is_finite(neg_zero));
    ASSERT_EQ_INT(1, obcml_is_finite(123.456f));
    ASSERT_EQ_INT(0, obcml_is_finite(nan_val));
    ASSERT_EQ_INT(0, obcml_is_finite(pos_inf));
    ASSERT_EQ_INT(0, obcml_is_finite(neg_inf));

    ASSERT_EQ_INT(OBCML_OK, obcml_memset_safe(buf, sizeof(buf), 0x5AU, 4U));
    ASSERT_EQ_INT(0x5A, buf[0]);
    ASSERT_EQ_INT(0x5A, buf[3]);
    ASSERT_EQ_INT(OBCML_ERR_BUFFER_TOO_SMALL, obcml_memset_safe(buf, sizeof(buf), 0U, 9U));
    ASSERT_EQ_INT(OBCML_ERR_NULL_POINTER, obcml_memset_safe(NULL, 4U, 0U, 4U));
    ASSERT_EQ_INT(OBCML_ERR_NULL_POINTER, obcml_memcpy_safe(NULL, 4U, buf, 4U));
    ASSERT_EQ_INT(OBCML_ERR_BUFFER_TOO_SMALL, obcml_memcpy_safe(buf, 2U, crc_vec, 4U));
}

static void test_single_node_tree(void)
{
    static const obcml_dt_node_t single_node[1] = {
        { 0.0f, -1, -1, -1, 2 }
    };
    obcml_dt_model_t model;
    obcml_real_t x[2] = { 10.0f, -5.0f };
    int32_t pred = -1;

    ASSERT_EQ_INT(OBCML_OK, obcml_dt_init_static(&model, 2U, 3U, 1U, 0U, 0U, single_node));
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x, 2U, &pred));
    ASSERT_EQ_INT(2, pred);
    ASSERT_TRUE(obcml_dt_memory_footprint(&model) == sizeof(obcml_dt_model_t) + sizeof(obcml_dt_node_t));
}

static void test_boundary_conditions_and_invalid_inputs(void)
{
    /*
     * Tree:
     *   0: x[0] <= 0.0f ? node 1 : node 2
     *   1: leaf class 0
     *   2: x[1] <= 5.5f ? node 3 : node 4
     *   3: leaf class 1
     *   4: leaf class 2
     */
    static const obcml_dt_node_t nodes[5] = {
        { 0.0f,  1,  2,  0, -1 },
        { 0.0f, -1, -1, -1,  0 },
        { 5.5f,  3,  4,  1, -1 },
        { 0.0f, -1, -1, -1,  1 },
        { 0.0f, -1, -1, -1,  2 }
    };
    obcml_dt_model_t model;
    int32_t pred = -1;

    obcml_real_t x_exact_zero[2] = { 0.0f, 100.0f };
    obcml_real_t x_neg_zero[2]   = { bits_to_f32(0x80000000U), 100.0f };
    obcml_real_t x_exact_tau[2]  = { 0.0001f, 5.5f };
    obcml_real_t x_above_tau[2]  = { 0.0001f, 5.5001f };
    obcml_real_t x_nan[2]        = { bits_to_f32(0x7FC00000U), 1.0f };
    obcml_real_t x_inf[2]        = { 1.0f, bits_to_f32(0x7F800000U) };

    ASSERT_EQ_INT(OBCML_OK, obcml_dt_init_static(&model, 2U, 3U, 5U, 2U, 0U, nodes));

    /* x == threshold must take left branch (<=). */
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x_exact_zero, 2U, &pred));
    ASSERT_EQ_INT(0, pred);

    /* -0.0f <= +0.0f must take left branch. */
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x_neg_zero, 2U, &pred));
    ASSERT_EQ_INT(0, pred);

    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x_exact_tau, 2U, &pred));
    ASSERT_EQ_INT(1, pred);

    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x_above_tau, 2U, &pred));
    ASSERT_EQ_INT(2, pred);

    /* Invalid inputs and boundary error checks. */
    ASSERT_EQ_INT(OBCML_ERR_INVALID_INPUT, obcml_dt_predict(&model, x_nan, 2U, &pred));
    ASSERT_EQ_INT(OBCML_ERR_INVALID_INPUT, obcml_dt_predict(&model, x_inf, 2U, &pred));
    ASSERT_EQ_INT(OBCML_ERR_FEATURE_MISMATCH, obcml_dt_predict(&model, x_exact_zero, 1U, &pred));
    ASSERT_EQ_INT(OBCML_ERR_FEATURE_MISMATCH, obcml_dt_predict(&model, x_exact_zero, 3U, &pred));
    ASSERT_EQ_INT(OBCML_ERR_NULL_POINTER, obcml_dt_predict(NULL, x_exact_zero, 2U, &pred));
    ASSERT_EQ_INT(OBCML_ERR_NULL_POINTER, obcml_dt_predict(&model, NULL, 2U, &pred));
    ASSERT_EQ_INT(OBCML_ERR_NULL_POINTER, obcml_dt_predict(&model, x_exact_zero, 2U, NULL));
}

static void test_loader_and_corruption_cases(void)
{
    static const obcml_dt_node_t valid_nodes[3] = {
        { 1.5f,  1,  2,  0, -1 },
        { 0.0f, -1, -1, -1,  0 },
        { 0.0f, -1, -1, -1,  1 }
    };
    uint8_t blob[256];
    obcml_dt_node_t storage[8];
    obcml_dt_model_t model;
    size_t blob_len;
    int32_t pred = -1;
    obcml_real_t x_left[2] = { 1.5f, 0.0f };
    obcml_real_t x_right[2] = { 2.0f, 0.0f };

    blob_len = build_dt_blob(blob, 2U, 2U, 3U, 1U, 0U, valid_nodes);

    /* Valid load + predict. */
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_load_from_buffer(&model, blob, blob_len, storage, 8U));
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x_left, 2U, &pred));
    ASSERT_EQ_INT(0, pred);
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x_right, 2U, &pred));
    ASSERT_EQ_INT(1, pred);

    /* Storage too small. */
    ASSERT_EQ_INT(OBCML_ERR_BUFFER_TOO_SMALL, obcml_dt_load_from_buffer(&model, blob, blob_len, storage, 2U));

    /* Truncated buffer. */
    ASSERT_EQ_INT(OBCML_ERR_INVALID_FORMAT, obcml_dt_load_from_buffer(&model, blob, 10U, storage, 8U));
    ASSERT_EQ_INT(OBCML_ERR_INVALID_FORMAT, obcml_dt_load_from_buffer(&model, blob, blob_len - 1U, storage, 8U));

    /* CRC bit flip in payload. */
    blob[OBCML_HEADER_SIZE + 20U] ^= 0x01U;
    ASSERT_EQ_INT(OBCML_ERR_CRC_MISMATCH, obcml_dt_load_from_buffer(&model, blob, blob_len, storage, 8U));
    blob[OBCML_HEADER_SIZE + 20U] ^= 0x01U;

    /* Bad magic. */
    blob[0] = (uint8_t)'X';
    ASSERT_EQ_INT(OBCML_ERR_INVALID_FORMAT, obcml_dt_load_from_buffer(&model, blob, blob_len, storage, 8U));
    blob[0] = OBCML_MAGIC_0;

    /* Unsupported version. */
    write_u16_le(&blob[4], 99U);
    ASSERT_EQ_INT(OBCML_ERR_UNSUPPORTED_VER, obcml_dt_load_from_buffer(&model, blob, blob_len, storage, 8U));
    write_u16_le(&blob[4], OBCML_FORMAT_VERSION);

    /* Unsupported algorithm ID. */
    write_u16_le(&blob[6], (uint16_t)OBCML_ALGO_NEURAL_NETWORK);
    ASSERT_EQ_INT(OBCML_ERR_UNSUPPORTED_ALGO, obcml_dt_load_from_buffer(&model, blob, blob_len, storage, 8U));

    /* Cycle detection in malformed unvalidated static struct. */
    {
        obcml_dt_node_t cyclic_nodes[2] = {
            { 0.0f, 1, 1, 0, -1 },
            { 0.0f, 0, 0, 0, -1 }
        };
        obcml_dt_model_t bad_model;
        bad_model.num_features = 2U;
        bad_model.num_classes  = 2U;
        bad_model.num_nodes    = 2U;
        bad_model.max_depth    = 2U;
        bad_model.root_index   = 0U;
        bad_model.nodes        = cyclic_nodes;

        /* Validator rejects invalid node topology. */
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_validate(&bad_model));
        /* Even if predict is called directly on unvalidated cyclic nodes, loop terminates safely. */
        ASSERT_EQ_INT(OBCML_ERR_CYCLE_DETECTED, obcml_dt_predict(&bad_model, x_left, 2U, &pred));
    }

    /* NaN threshold rejected by validator. */
    {
        obcml_dt_node_t nan_nodes[3] = {
            { bits_to_f32(0x7FC00000U), 1, 2, 0, -1 },
            { 0.0f, -1, -1, -1, 0 },
            { 0.0f, -1, -1, -1, 1 }
        };
        blob_len = build_dt_blob(blob, 2U, 2U, 3U, 1U, 0U, nan_nodes);
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_load_from_buffer(&model, blob, blob_len, storage, 8U));
    }

    /* Missing FLOAT32 flag rejected. */
    blob_len = build_dt_blob(blob, 2U, 2U, 3U, 1U, 0U, valid_nodes);
    write_u32_le(&blob[24], 0U);
    ASSERT_EQ_INT(OBCML_ERR_INVALID_FORMAT, obcml_dt_load_from_buffer(&model, blob, blob_len, storage, 8U));
    write_u32_le(&blob[24], OBCML_FLAG_FLOAT32);

    /* Zero num_nodes in payload rejected. */
    {
        uint8_t zero_node_blob[64];
        uint8_t *payload = &zero_node_blob[OBCML_HEADER_SIZE];
        uint32_t crc;
        write_u32_le(&payload[0], 0U);
        write_u32_le(&payload[4], 0U);
        write_u32_le(&payload[8], 0U);
        write_u32_le(&payload[12], 0U);
        crc = obcml_crc32(payload, 16U);
        zero_node_blob[0] = OBCML_MAGIC_0;
        zero_node_blob[1] = OBCML_MAGIC_1;
        zero_node_blob[2] = OBCML_MAGIC_2;
        zero_node_blob[3] = OBCML_MAGIC_3;
        write_u16_le(&zero_node_blob[4], OBCML_FORMAT_VERSION);
        write_u16_le(&zero_node_blob[6], (uint16_t)OBCML_ALGO_DECISION_TREE);
        write_u32_le(&zero_node_blob[8], 2U);
        write_u32_le(&zero_node_blob[12], 2U);
        write_u32_le(&zero_node_blob[16], 16U);
        write_u32_le(&zero_node_blob[20], crc);
        write_u32_le(&zero_node_blob[24], OBCML_FLAG_FLOAT32);
        write_u32_le(&zero_node_blob[28], 0U);
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_load_from_buffer(&model, zero_node_blob, 48U, storage, 8U));
    }

    /* Misaligned payload size (not 16 + 16 * num_nodes) rejected. */
    {
        uint8_t bad_len_blob[64];
        uint8_t *payload = &bad_len_blob[OBCML_HEADER_SIZE];
        uint32_t crc;
        write_u32_le(&payload[0], 1U);
        write_u32_le(&payload[4], 0U);
        write_u32_le(&payload[8], 0U);
        write_u32_le(&payload[12], 0U);
        (void)obcml_memset_safe(&payload[16], 17U, 0U, 17U);
        crc = obcml_crc32(payload, 33U);
        bad_len_blob[0] = OBCML_MAGIC_0;
        bad_len_blob[1] = OBCML_MAGIC_1;
        bad_len_blob[2] = OBCML_MAGIC_2;
        bad_len_blob[3] = OBCML_MAGIC_3;
        write_u16_le(&bad_len_blob[4], OBCML_FORMAT_VERSION);
        write_u16_le(&bad_len_blob[6], (uint16_t)OBCML_ALGO_DECISION_TREE);
        write_u32_le(&bad_len_blob[8], 2U);
        write_u32_le(&bad_len_blob[12], 2U);
        write_u32_le(&bad_len_blob[16], 33U);
        write_u32_le(&bad_len_blob[20], crc);
        write_u32_le(&bad_len_blob[24], OBCML_FLAG_FLOAT32);
        write_u32_le(&bad_len_blob[28], 0U);
        ASSERT_EQ_INT(OBCML_ERR_INVALID_FORMAT, obcml_dt_load_from_buffer(&model, bad_len_blob, 65U, storage, 8U));
    }

    /* NULL guard on LE read helpers. */
    ASSERT_EQ_INT(0, obcml_read_u16_le(NULL));
    ASSERT_EQ_INT(0, obcml_read_u32_le(NULL));
    ASSERT_EQ_INT(0, obcml_read_i16_le(NULL));
    ASSERT_EQ_INT(0, obcml_read_i32_le(NULL));
}

static void test_audit_edge_cases(void)
{
    /* 1. Adjacent float32 bit boundaries around 5.5f (0x40B00000) and extreme values. */
    static const obcml_dt_node_t adj_nodes[3] = {
        { 5.5f,  1,  2,  0, -1 },
        { 0.0f, -1, -1, -1,  0 },
        { 0.0f, -1, -1, -1,  1 }
    };
    obcml_dt_model_t model;
    int32_t pred = -1;
    obcml_real_t flt_max = bits_to_f32(0x7F7FFFFFU);
    obcml_real_t neg_flt_max = bits_to_f32(0xFF7FFFFFU);
    obcml_real_t flt_min = bits_to_f32(0x00800000U);
    obcml_real_t subnormal = bits_to_f32(0x00000001U);
    obcml_real_t tau_minus_1ulp = bits_to_f32(0x40AFFFFFU);
    obcml_real_t tau_exact      = bits_to_f32(0x40B00000U);
    obcml_real_t tau_plus_1ulp  = bits_to_f32(0x40B00001U);
    obcml_real_t neg_nan        = bits_to_f32(0xFFA00001U);
    obcml_real_t neg_inf        = bits_to_f32(0xFF800000U);

    ASSERT_EQ_INT(OBCML_OK, obcml_dt_init_static(&model, 1U, 2U, 3U, 1U, 0U, adj_nodes));
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, &tau_minus_1ulp, 1U, &pred));
    ASSERT_EQ_INT(0, pred);
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, &tau_exact, 1U, &pred));
    ASSERT_EQ_INT(0, pred);
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, &tau_plus_1ulp, 1U, &pred));
    ASSERT_EQ_INT(1, pred);

    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, &neg_flt_max, 1U, &pred));
    ASSERT_EQ_INT(0, pred);
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, &subnormal, 1U, &pred));
    ASSERT_EQ_INT(0, pred);
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, &flt_min, 1U, &pred));
    ASSERT_EQ_INT(0, pred);
    ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, &flt_max, 1U, &pred));
    ASSERT_EQ_INT(1, pred);
    ASSERT_EQ_INT(OBCML_ERR_INVALID_INPUT, obcml_dt_predict(&model, &neg_nan, 1U, &pred));
    ASSERT_EQ_INT(OBCML_ERR_INVALID_INPUT, obcml_dt_predict(&model, &neg_inf, 1U, &pred));

    /* 2. Invalid model invariants (classes, features, root_index, max_depth, multi-node cycle). */
    {
        obcml_dt_node_t bad_leaf_cls[1] = { { 0.0f, -1, -1, -1, 2 } };
        obcml_dt_node_t bad_leaf_neg[1] = { { 0.0f, -1, -1, -1, -1 } };
        obcml_dt_node_t bad_int_cls[3]  = { { 0.0f, 1, 2, 0, 0 }, { 0.0f, -1, -1, -1, 0 }, { 0.0f, -1, -1, -1, 1 } };
        obcml_dt_node_t bad_int_feat[3] = { { 0.0f, 1, 2, 2, -1 }, { 0.0f, -1, -1, -1, 0 }, { 0.0f, -1, -1, -1, 1 } };
        obcml_dt_node_t bad_leaf_feat[1] = { { 0.0f, -1, -1, 0, 0 } };
        obcml_dt_node_t multi_cycle[3] = {
            { 0.0f,  1,  2,  0, -1 },
            { 0.0f,  0,  2,  0, -1 }, /* 0 -> 1 -> 0 cycle when x[0] <= 0 */
            { 0.0f, -1, -1, -1,  0 }
        };
        obcml_real_t x0[2] = { 0.0f, 0.0f };

        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 0U, 2U, 1U, 0U, 0U, bad_leaf_neg));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 0U, 1U, 0U, 0U, bad_leaf_neg));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 2U, 0U, 0U, 0U, bad_leaf_neg));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 2U, 1U, 0U, 1U, bad_leaf_cls));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 2U, 1U, 1U, 0U, bad_leaf_cls));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 2U, 1U, 0U, 0U, bad_leaf_cls));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 2U, 1U, 0U, 0U, bad_leaf_neg));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 2U, 3U, 1U, 0U, bad_int_cls));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 2U, 3U, 1U, 0U, bad_int_feat));
        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL, obcml_dt_init_static(&model, 2U, 2U, 1U, 0U, 0U, bad_leaf_feat));

        /* Unvalidated multi-node cycle terminates safely in predict(). */
        model.num_features = 2U;
        model.num_classes  = 2U;
        model.num_nodes    = 3U;
        model.max_depth    = 2U;
        model.root_index   = 0U;
        model.nodes        = multi_cycle;
        ASSERT_EQ_INT(OBCML_ERR_CYCLE_DETECTED, obcml_dt_predict(&model, x0, 2U, &pred));
    }

    /* 3. Maximum supported feature count boundary (32767 valid vs 32768 rejected). */
    {
        static obcml_real_t max_feat_vec[32767];
        static const obcml_dt_node_t max_feat_nodes[3] = {
            { 2.5f,  1,  2, 32766, -1 },
            { 0.0f, -1, -1,    -1,  0 },
            { 0.0f, -1, -1,    -1,  1 }
        };
        uint32_t k;
        for (k = 0U; k < 32767U; ++k) {
            max_feat_vec[k] = 0.0f;
        }
        max_feat_vec[32766] = 3.0f;

        ASSERT_EQ_INT(OBCML_OK, obcml_dt_init_static(&model, 32767U, 2U, 3U, 1U, 0U, max_feat_nodes));
        ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, max_feat_vec, 32767U, &pred));
        ASSERT_EQ_INT(1, pred);

        ASSERT_EQ_INT(OBCML_ERR_INVALID_MODEL,
                      obcml_dt_init_static(&model, 32768U, 2U, 3U, 1U, 0U, max_feat_nodes));
    }

    /* 4. Deep skewed tree test (depth = 64, 129 nodes). */
    {
        static obcml_dt_node_t deep_nodes[129];
        uint32_t d;
        obcml_real_t x_deep[1] = { 63.5f };
        for (d = 0U; d < 64U; ++d) {
            uint32_t cur = 2U * d;
            uint32_t leaf_left = cur + 1U;
            uint32_t next_right = cur + 2U;
            deep_nodes[cur].threshold = (obcml_real_t)d;
            deep_nodes[cur].left_child = (int32_t)leaf_left;
            deep_nodes[cur].right_child = (int32_t)next_right;
            deep_nodes[cur].feature_index = 0;
            deep_nodes[cur].class_label = -1;

            deep_nodes[leaf_left].threshold = 0.0f;
            deep_nodes[leaf_left].left_child = -1;
            deep_nodes[leaf_left].right_child = -1;
            deep_nodes[leaf_left].feature_index = -1;
            deep_nodes[leaf_left].class_label = 0;
        }
        deep_nodes[128].threshold = 0.0f;
        deep_nodes[128].left_child = -1;
        deep_nodes[128].right_child = -1;
        deep_nodes[128].feature_index = -1;
        deep_nodes[128].class_label = 1;

        ASSERT_EQ_INT(OBCML_OK, obcml_dt_init_static(&model, 1U, 2U, 129U, 64U, 0U, deep_nodes));
        ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x_deep, 1U, &pred));
        ASSERT_EQ_INT(1, pred);

        x_deep[0] = 63.0f;
        ASSERT_EQ_INT(OBCML_OK, obcml_dt_predict(&model, x_deep, 1U, &pred));
        ASSERT_EQ_INT(0, pred);
    }
}

int main(void)
{
    test_core_utilities();
    test_single_node_tree();
    test_boundary_conditions_and_invalid_inputs();
    test_loader_and_corruption_cases();
    test_audit_edge_cases();

    printf("C Unit Tests: %d assertions run, %d failed.\n", g_tests_run, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}

