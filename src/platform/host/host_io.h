/**
 * @file host_io.h
 * @brief Host-only file I/O helpers (excluded from embedded OBC core).
 */

#ifndef OBCML_HOST_IO_H
#define OBCML_HOST_IO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Read a binary file into caller-provided buffer @p out_buf.
 *
 * @return 0 on success, -1 on error (null pointer, file open error, or buffer too small).
 */
int obcml_host_read_file(
    const char *path,
    uint8_t *out_buf,
    size_t buf_cap,
    size_t *out_len
);

/**
 * @brief Load numeric feature rows from a CSV file (optional header row skipped if non-numeric).
 *
 * Expects @p num_features comma-separated floats per row (ignores trailing label column if present).
 * @return Number of rows loaded (>= 0), or -1 on error.
 */
int obcml_host_read_csv_features(
    const char *path,
    float *out_features,
    int32_t *out_labels,
    uint32_t max_rows,
    uint32_t num_features,
    int has_label_col
);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_HOST_IO_H */

