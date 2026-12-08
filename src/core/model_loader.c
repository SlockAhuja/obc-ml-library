/**
 * @file model_loader.c
 * @brief Endian-safe OBCML v1 header parsing and IEEE 802.3 CRC-32 verification.
 */

#include "obcml/obcml.h"

uint32_t obcml_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFU;
    size_t i;
    uint32_t bit;

    if ((data == NULL) && (len > 0U)) {
        return 0U;
    }

    for (i = 0U; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (bit = 0U; bit < 8U; ++bit) {
            if ((crc & 1U) != 0U) {
                crc = (crc >> 1U) ^ 0xEDB88320U;
            } else {
                crc >>= 1U;
            }
        }
    }

    return crc ^ 0xFFFFFFFFU;
}

uint16_t obcml_read_u16_le(const uint8_t *src)
{
    if (src == NULL) {
        return 0U;
    }
    return (uint16_t)(((uint16_t)src[0]) |
                      ((uint16_t)src[1] << 8U));
}

uint32_t obcml_read_u32_le(const uint8_t *src)
{
    if (src == NULL) {
        return 0U;
    }
    return ((uint32_t)src[0]) |
           ((uint32_t)src[1] << 8U) |
           ((uint32_t)src[2] << 16U) |
           ((uint32_t)src[3] << 24U);
}

int16_t obcml_read_i16_le(const uint8_t *src)
{
    uint16_t raw;
    int16_t out = 0;
    if (src == NULL) {
        return 0;
    }
    raw = obcml_read_u16_le(src);
    (void)obcml_memcpy_safe(&out, sizeof(out), &raw, sizeof(raw));
    return out;
}

int32_t obcml_read_i32_le(const uint8_t *src)
{
    uint32_t raw;
    int32_t out = 0;
    if (src == NULL) {
        return 0;
    }
    raw = obcml_read_u32_le(src);
    (void)obcml_memcpy_safe(&out, sizeof(out), &raw, sizeof(raw));
    return out;
}

obcml_real_t obcml_read_f32_le(const uint8_t *src)
{
    uint32_t raw;
    obcml_real_t out = 0.0f;
    if (src == NULL) {
        return 0.0f;
    }
    raw = obcml_read_u32_le(src);
    (void)obcml_memcpy_safe(&out, sizeof(out), &raw, sizeof(raw));
    return out;
}

obcml_status_t obcml_parse_and_verify_header(
    const uint8_t *buf,
    size_t buf_len,
    obcml_model_header_t *out_header)
{
    uint16_t version;
    uint32_t tail_word;
    uint32_t computed_crc;

    if ((buf == NULL) || (out_header == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (buf_len < OBCML_HEADER_SIZE) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    if ((buf[0] != OBCML_MAGIC_0) ||
        (buf[1] != OBCML_MAGIC_1) ||
        (buf[2] != OBCML_MAGIC_2) ||
        (buf[3] != OBCML_MAGIC_3)) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    version = obcml_read_u16_le(&buf[4]);
    if ((version != OBCML_FORMAT_VERSION_V1) && (version != OBCML_FORMAT_VERSION_V2)) {
        return OBCML_ERR_UNSUPPORTED_VER;
    }

    tail_word = obcml_read_u32_le(&buf[28]);
    if (version == OBCML_FORMAT_VERSION_V2) {
        uint32_t expected_hdr_crc = obcml_crc32(buf, 28U);
        if (expected_hdr_crc != tail_word) {
            return OBCML_ERR_CRC_MISMATCH;
        }
    }

    out_header->format_version = version;
    out_header->algorithm_id   = obcml_read_u16_le(&buf[6]);
    out_header->num_features   = obcml_read_u32_le(&buf[8]);
    out_header->num_classes    = obcml_read_u32_le(&buf[12]);
    out_header->payload_size   = obcml_read_u32_le(&buf[16]);
    out_header->payload_crc32  = obcml_read_u32_le(&buf[20]);
    out_header->flags          = obcml_read_u32_le(&buf[24]);
    out_header->reserved       = tail_word;
    out_header->header_crc32   = (version == OBCML_FORMAT_VERSION_V2) ? tail_word : 0U;

    if ((out_header->algorithm_id == (uint16_t)OBCML_ALGO_INVALID) ||
        (out_header->algorithm_id > (uint16_t)OBCML_ALGO_NEURAL_NETWORK)) {
        return OBCML_ERR_UNSUPPORTED_ALGO;
    }
    if ((version == OBCML_FORMAT_VERSION_V2) &&
        ((out_header->flags & (~OBCML_FLAG_FLOAT32)) != 0U)) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((out_header->num_features == 0U) || (out_header->num_classes == 0U)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if ((out_header->payload_size == 0U) ||
        ((size_t)out_header->payload_size != (buf_len - OBCML_HEADER_SIZE))) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    computed_crc = obcml_crc32(&buf[OBCML_HEADER_SIZE], (size_t)out_header->payload_size);
    if (computed_crc != out_header->payload_crc32) {
        return OBCML_ERR_CRC_MISMATCH;
    }

    return OBCML_OK;
}

