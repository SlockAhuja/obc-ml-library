/**
 * @file memory_utils.c
 * @brief Freestanding-compatible safe memory helpers and status strings.
 */

#include "obcml/obcml.h"

obcml_status_t obcml_memcpy_safe(void *dst, size_t dst_cap, const void *src, size_t count)
{
    uint8_t *d;
    const uint8_t *s;
    size_t i;

    if ((dst == NULL) || (src == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (count > dst_cap) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    d = (uint8_t *)dst;
    s = (const uint8_t *)src;
    for (i = 0U; i < count; ++i) {
        d[i] = s[i];
    }

    return OBCML_OK;
}

obcml_status_t obcml_memset_safe(void *dst, size_t dst_cap, uint8_t value, size_t count)
{
    uint8_t *d;
    size_t i;

    if (dst == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (count > dst_cap) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    d = (uint8_t *)dst;
    for (i = 0U; i < count; ++i) {
        d[i] = value;
    }

    return OBCML_OK;
}

const char *obcml_status_str(obcml_status_t status)
{
    switch (status) {
        case OBCML_OK:                   return "OBCML_OK";
        case OBCML_ERR_NULL_POINTER:     return "OBCML_ERR_NULL_POINTER";
        case OBCML_ERR_INVALID_FORMAT:   return "OBCML_ERR_INVALID_FORMAT";
        case OBCML_ERR_UNSUPPORTED_VER:  return "OBCML_ERR_UNSUPPORTED_VER";
        case OBCML_ERR_UNSUPPORTED_ALGO: return "OBCML_ERR_UNSUPPORTED_ALGO";
        case OBCML_ERR_CRC_MISMATCH:     return "OBCML_ERR_CRC_MISMATCH";
        case OBCML_ERR_BUFFER_TOO_SMALL: return "OBCML_ERR_BUFFER_TOO_SMALL";
        case OBCML_ERR_INVALID_MODEL:    return "OBCML_ERR_INVALID_MODEL";
        case OBCML_ERR_INVALID_INPUT:    return "OBCML_ERR_INVALID_INPUT";
        case OBCML_ERR_FEATURE_MISMATCH: return "OBCML_ERR_FEATURE_MISMATCH";
        case OBCML_ERR_CYCLE_DETECTED:   return "OBCML_ERR_CYCLE_DETECTED";
        case OBCML_ERR_NOT_IMPLEMENTED:  return "OBCML_ERR_NOT_IMPLEMENTED";
        default:                         return "OBCML_ERR_UNKNOWN";
    }
}

