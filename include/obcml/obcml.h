/**
 * @file obcml.h
 * @brief Core types, status codes, numeric/memory utilities, and model header parsing
 *        for the ISRO RESPOND 2026 OBC-ML Library (RES-VSSC-2026-019).
 *
 * Design notes:
 * - Freestanding-friendly: depends only on <stdint.h> and <stddef.h>.
 * - Zero dynamic memory allocation.
 * - Explicit IEEE-754 single-precision float (`obcml_real_t`).
 */

#ifndef OBCML_H
#define OBCML_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Library semantic version components. */
#define OBCML_VERSION_MAJOR 0U
#define OBCML_VERSION_MINOR 1U
#define OBCML_VERSION_PATCH 0U

/** @brief Binary format constants (OBCML v1). */
#define OBCML_MAGIC_0 ((uint8_t)'O')
#define OBCML_MAGIC_1 ((uint8_t)'B')
#define OBCML_MAGIC_2 ((uint8_t)'C')
#define OBCML_MAGIC_3 ((uint8_t)'M')
#define OBCML_FORMAT_VERSION    ((uint16_t)1U)
#define OBCML_FORMAT_VERSION_V1 ((uint16_t)1U)
#define OBCML_FORMAT_VERSION_V2 ((uint16_t)2U)
#define OBCML_HEADER_SIZE ((size_t)32U)
#define OBCML_FLAG_FLOAT32 ((uint32_t)0x00000001U)

/** @brief Explicit onboard scalar type (IEEE-754 binary32). */
typedef float obcml_real_t;

/** @brief Algorithm identifiers stored in the binary header. */
typedef enum {
    OBCML_ALGO_INVALID             = 0,
    OBCML_ALGO_DECISION_TREE       = 1,
    OBCML_ALGO_LINEAR_REGRESSION   = 2,
    OBCML_ALGO_LOGISTIC_REGRESSION = 3,
    OBCML_ALGO_NAIVE_BAYES         = 4,
    OBCML_ALGO_LINEAR_SVM          = 5,
    OBCML_ALGO_NEURAL_NETWORK      = 6
} obcml_algo_id_t;

/** @brief Explicit deterministic status codes returned by all runtime functions. */
typedef enum {
    OBCML_OK                    =  0,
    OBCML_ERR_NULL_POINTER      = -1,
    OBCML_ERR_INVALID_FORMAT    = -2,
    OBCML_ERR_UNSUPPORTED_VER   = -3,
    OBCML_ERR_UNSUPPORTED_ALGO  = -4,
    OBCML_ERR_CRC_MISMATCH      = -5,
    OBCML_ERR_BUFFER_TOO_SMALL  = -6,
    OBCML_ERR_INVALID_MODEL     = -7,
    OBCML_ERR_INVALID_INPUT     = -8,
    OBCML_ERR_FEATURE_MISMATCH  = -9,
    OBCML_ERR_CYCLE_DETECTED    = -10,
    OBCML_ERR_NOT_IMPLEMENTED   = -11
} obcml_status_t;

/** @brief Parsed 32-byte binary model file header (OBCML v1 and v2). */
typedef struct {
    uint16_t format_version;
    uint16_t algorithm_id;
    uint32_t num_features;
    uint32_t num_classes;
    uint32_t payload_size;
    uint32_t payload_crc32;
    uint32_t flags;
    uint32_t reserved;     /**< v1 reserved word; mirrors header_crc32 in v2. */
    uint32_t header_crc32; /**< v2 CRC-32 over header bytes [0..27]; 0 in v1. */
} obcml_model_header_t;

/* ---- Core Model Loader Utilities (src/core/model_loader.c) ---- */

/**
 * @brief Parse and validate a 32-byte OBCML binary header and verify payload length & CRC-32.
 *
 * @param buf        Pointer to raw .obcml byte buffer.
 * @param buf_len    Total length of @p buf in bytes.
 * @param out_header Output parsed header structure.
 * @return OBCML_OK if valid; error status otherwise.
 */
obcml_status_t obcml_parse_and_verify_header(
    const uint8_t *buf,
    size_t buf_len,
    obcml_model_header_t *out_header
);

/**
 * @brief Compute IEEE 802.3 CRC-32 (polynomial 0xEDB88320) over a byte buffer.
 */
uint32_t obcml_crc32(const uint8_t *data, size_t len);

/**
 * @brief Read a little-endian uint16_t from a byte buffer without unaligned access.
 */
uint16_t obcml_read_u16_le(const uint8_t *src);

/**
 * @brief Read a little-endian uint32_t from a byte buffer without unaligned access.
 */
uint32_t obcml_read_u32_le(const uint8_t *src);

/**
 * @brief Read a little-endian int16_t from a byte buffer without unaligned access.
 */
int16_t obcml_read_i16_le(const uint8_t *src);

/**
 * @brief Read a little-endian int32_t from a byte buffer without unaligned access.
 */
int32_t obcml_read_i32_le(const uint8_t *src);

/**
 * @brief Read an IEEE-754 little-endian float32 from a byte buffer.
 */
obcml_real_t obcml_read_f32_le(const uint8_t *src);

/* ---- Core Numeric Utilities (src/core/numeric_utils.c) ---- */

/**
 * @brief Return 1 if @p x is a finite IEEE-754 single-precision float (not NaN or Inf), else 0.
 */
int32_t obcml_is_finite(obcml_real_t x);

/**
 * @brief Validate that every element in @p features[0..num_features-1] is finite.
 */
obcml_status_t obcml_validate_features(const obcml_real_t *features, uint32_t num_features);

/**
 * @brief Freestanding IEEE-754 single-precision exponential exp(x) without libm.
 */
obcml_real_t obcml_expf(obcml_real_t x);

/**
 * @brief Numerically stable logistic sigmoid 1 / (1 + exp(-x)) without libm.
 */
obcml_real_t obcml_sigmoidf(obcml_real_t x);

/**
 * @brief Numerically stable hyperbolic tangent tanh(x) without libm.
 */
obcml_real_t obcml_tanhf(obcml_real_t x);

/**
 * @brief Numerically stable max-shifted softmax over @p logits[0..len-1].
 */
obcml_status_t obcml_softmax(
    const obcml_real_t *logits,
    uint32_t len,
    obcml_real_t *out_probs
);

/* ---- Core Memory Utilities (src/core/memory_utils.c) ---- */

/**
 * @brief Freestanding deterministic byte copy (non-overlapping buffers).
 */
obcml_status_t obcml_memcpy_safe(void *dst, size_t dst_cap, const void *src, size_t count);

/**
 * @brief Freestanding deterministic byte fill.
 */
obcml_status_t obcml_memset_safe(void *dst, size_t dst_cap, uint8_t value, size_t count);

/**
 * @brief Return a human-readable static string for a status code.
 */
const char *obcml_status_str(obcml_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_H */

