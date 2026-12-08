/**
 * @file host_io.c
 * @brief Host-only file and CSV loading utilities.
 */

#include "host_io.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int obcml_host_read_file(
    const char *path,
    uint8_t *out_buf,
    size_t buf_cap,
    size_t *out_len)
{
    FILE *fp;
    long file_size;
    size_t nread;

    if ((path == NULL) || (out_buf == NULL) || (out_len == NULL)) {
        return -1;
    }

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return -1;
    }

    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    file_size = ftell(fp);
    if ((file_size < 0L) || ((size_t)file_size > buf_cap)) {
        fclose(fp);
        return -1;
    }
    if (fseek(fp, 0L, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }

    nread = fread(out_buf, 1U, (size_t)file_size, fp);
    fclose(fp);

    if (nread != (size_t)file_size) {
        return -1;
    }

    *out_len = nread;
    return 0;
}

static int parse_csv_line(
    const char *line,
    float *row_features,
    int32_t *row_label,
    uint32_t num_features,
    int has_label_col,
    int allow_header)
{
    const char *p = line;
    char *endptr = NULL;
    uint32_t col = 0U;

    while ((*p != '\0') && (isspace((unsigned char)*p) != 0)) {
        ++p;
    }
    if ((*p == '\0') || (*p == '#')) {
        return 0; /* empty or comment line */
    }

    /* Skip CSV header row only on first non-empty line if alphabetic. */
    if ((allow_header != 0) && (isalpha((unsigned char)*p) != 0)) {
        return 0;
    }

    for (col = 0U; col < num_features; ++col) {
        double val = strtod(p, &endptr);
        if (endptr == p) {
            return -1;
        }
        row_features[col] = (float)val;
        p = endptr;
        while ((*p != '\0') && ((*p == ' ') || (*p == '\t'))) {
            ++p;
        }
        if (col + 1U < num_features) {
            if (*p != ',') {
                return -1;
            }
            ++p;
        }
    }

    if (has_label_col != 0) {
        long lbl;
        while ((*p != '\0') && ((*p == ' ') || (*p == '\t'))) {
            ++p;
        }
        if (*p != ',') {
            return -1;
        }
        ++p;
        errno = 0;
        lbl = strtol(p, &endptr, 10);
        if ((endptr == p) || (errno == ERANGE) || (lbl < INT32_MIN) || (lbl > INT32_MAX)) {
            return -1;
        }
        if (row_label != NULL) {
            *row_label = (int32_t)lbl;
        }
    }

    return 1;
}

int obcml_host_read_csv_features(
    const char *path,
    float *out_features,
    int32_t *out_labels,
    uint32_t max_rows,
    uint32_t num_features,
    int has_label_col)
{
    FILE *fp;
    char line[4096];
    uint32_t row_count = 0U;
    int seen_first_nonempty = 0;

    if ((path == NULL) || (out_features == NULL) || (num_features == 0U)) {
        return -1;
    }

    fp = fopen(path, "r");
    if (fp == NULL) {
        return -1;
    }

    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        int32_t lbl = 0;
        int rc;
        if (row_count >= max_rows) {
            break;
        }
        rc = parse_csv_line(
            line,
            &out_features[(size_t)row_count * (size_t)num_features],
            &lbl,
            num_features,
            has_label_col,
            (seen_first_nonempty == 0) ? 1 : 0
        );
        if (rc < 0) {
            fclose(fp);
            return -1;
        }
        if (rc == 0) {
            /* Mark header consumed once an alphabetic header line is skipped. */
            const char *q = line;
            while ((*q != '\0') && (isspace((unsigned char)*q) != 0)) {
                ++q;
            }
            if ((*q != '\0') && (*q != '#')) {
                seen_first_nonempty = 1;
            }
        }
        if (rc == 1) {
            seen_first_nonempty = 1;
            if ((has_label_col != 0) && (out_labels != NULL)) {
                out_labels[row_count] = lbl;
            }
            ++row_count;
        }
    }

    fclose(fp);
    return (int)row_count;
}

