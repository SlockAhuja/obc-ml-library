/**
 * @file decision_tree.c
 * @brief Portable, iterative, zero-allocation Decision Tree inference engine.
 */

#include "obcml/decision_tree.h"

obcml_status_t obcml_dt_validate(const obcml_dt_model_t *model)
{
    uint32_t i;

    if (model == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (model->nodes == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_features == 0U) || (model->num_features > 32767U) ||
        (model->num_classes == 0U)  || (model->num_classes > 32767U) ||
        (model->num_nodes == 0U)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if ((model->root_index >= model->num_nodes) ||
        (model->max_depth >= model->num_nodes)) {
        return OBCML_ERR_INVALID_MODEL;
    }

    for (i = 0U; i < model->num_nodes; ++i) {
        const obcml_dt_node_t *node = &model->nodes[i];
        int32_t is_leaf = ((node->left_child == -1) && (node->right_child == -1)) ? 1 : 0;

        if (obcml_is_finite(node->threshold) == 0) {
            return OBCML_ERR_INVALID_MODEL;
        }

        if (is_leaf != 0) {
            if (node->feature_index != -1) {
                return OBCML_ERR_INVALID_MODEL;
            }
            if ((node->class_label < 0) ||
                ((uint32_t)node->class_label >= model->num_classes)) {
                return OBCML_ERR_INVALID_MODEL;
            }
        } else {
            if ((node->left_child < 0) ||
                ((uint32_t)node->left_child >= model->num_nodes) ||
                (node->right_child < 0) ||
                ((uint32_t)node->right_child >= model->num_nodes)) {
                return OBCML_ERR_INVALID_MODEL;
            }
            if ((node->left_child == (int32_t)i) ||
                (node->right_child == (int32_t)i) ||
                (node->left_child == node->right_child)) {
                return OBCML_ERR_INVALID_MODEL;
            }
            if ((node->feature_index < 0) ||
                ((uint32_t)node->feature_index >= model->num_features)) {
                return OBCML_ERR_INVALID_MODEL;
            }
            if (node->class_label != -1) {
                return OBCML_ERR_INVALID_MODEL;
            }
        }
    }

    return OBCML_OK;
}

obcml_status_t obcml_dt_init_static(
    obcml_dt_model_t *model,
    uint32_t num_features,
    uint32_t num_classes,
    uint32_t num_nodes,
    uint32_t max_depth,
    uint32_t root_index,
    const obcml_dt_node_t *nodes)
{
    if ((model == NULL) || (nodes == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    model->num_features = num_features;
    model->num_classes  = num_classes;
    model->num_nodes    = num_nodes;
    model->max_depth    = max_depth;
    model->root_index   = root_index;
    model->nodes        = nodes;

    return obcml_dt_validate(model);
}

obcml_status_t obcml_dt_load_from_buffer(
    obcml_dt_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_dt_node_t *node_storage,
    uint32_t max_nodes)
{
    obcml_model_header_t header;
    obcml_status_t status;
    const uint8_t *payload;
    uint32_t num_nodes;
    uint32_t max_depth;
    uint32_t root_index;
    size_t expected_payload_size;
    uint32_t i;

    if ((model == NULL) || (buf == NULL) || (node_storage == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }

    status = obcml_parse_and_verify_header(buf, buf_len, &header);
    if (status != OBCML_OK) {
        return status;
    }

    if (header.algorithm_id != (uint16_t)OBCML_ALGO_DECISION_TREE) {
        return OBCML_ERR_UNSUPPORTED_ALGO;
    }
    if ((header.flags & OBCML_FLAG_FLOAT32) == 0U) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    if ((size_t)header.payload_size < OBCML_DT_SUBHEADER_SIZE) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    payload = &buf[OBCML_HEADER_SIZE];
    num_nodes  = obcml_read_u32_le(&payload[0]);
    max_depth  = obcml_read_u32_le(&payload[4]);
    root_index = obcml_read_u32_le(&payload[8]);

    if (num_nodes == 0U) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_nodes > max_nodes) {
        return OBCML_ERR_BUFFER_TOO_SMALL;
    }

    /* Check payload size without integer overflow. */
    if (((size_t)header.payload_size - OBCML_DT_SUBHEADER_SIZE) / OBCML_DT_NODE_WIRE_SIZE != (size_t)num_nodes) {
        return OBCML_ERR_INVALID_FORMAT;
    }
    expected_payload_size = OBCML_DT_SUBHEADER_SIZE + ((size_t)num_nodes * OBCML_DT_NODE_WIRE_SIZE);
    if ((size_t)header.payload_size != expected_payload_size) {
        return OBCML_ERR_INVALID_FORMAT;
    }

    for (i = 0U; i < num_nodes; ++i) {
        const uint8_t *rec = &payload[OBCML_DT_SUBHEADER_SIZE + ((size_t)i * OBCML_DT_NODE_WIRE_SIZE)];
        node_storage[i].threshold     = obcml_read_f32_le(&rec[0]);
        node_storage[i].left_child    = obcml_read_i32_le(&rec[4]);
        node_storage[i].right_child   = obcml_read_i32_le(&rec[8]);
        node_storage[i].feature_index = obcml_read_i16_le(&rec[12]);
        node_storage[i].class_label   = obcml_read_i16_le(&rec[14]);
    }

    return obcml_dt_init_static(
        model,
        header.num_features,
        header.num_classes,
        num_nodes,
        max_depth,
        root_index,
        node_storage
    );
}

obcml_status_t obcml_dt_predict(
    const obcml_dt_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    int32_t *out_class)
{
    obcml_status_t status;
    uint32_t cur_idx;
    uint32_t step;

    if ((model == NULL) || (features == NULL) || (out_class == NULL)) {
        return OBCML_ERR_NULL_POINTER;
    }
    if (model->nodes == NULL) {
        return OBCML_ERR_NULL_POINTER;
    }
    if ((model->num_nodes == 0U) || (model->root_index >= model->num_nodes)) {
        return OBCML_ERR_INVALID_MODEL;
    }
    if (num_features != model->num_features) {
        return OBCML_ERR_FEATURE_MISMATCH;
    }

    status = obcml_validate_features(features, num_features);
    if (status != OBCML_OK) {
        return status;
    }

    cur_idx = model->root_index;
    for (step = 0U; step < model->num_nodes; ++step) {
        const obcml_dt_node_t *node = &model->nodes[cur_idx];
        int32_t next_idx;

        if ((node->left_child == -1) && (node->right_child == -1)) {
            if ((node->class_label < 0) ||
                ((uint32_t)node->class_label >= model->num_classes)) {
                return OBCML_ERR_INVALID_MODEL;
            }
            *out_class = (int32_t)node->class_label;
            return OBCML_OK;
        }

        if ((node->feature_index < 0) ||
            ((uint32_t)node->feature_index >= model->num_features)) {
            return OBCML_ERR_INVALID_MODEL;
        }

        if (features[(uint32_t)node->feature_index] <= node->threshold) {
            next_idx = node->left_child;
        } else {
            next_idx = node->right_child;
        }

        if ((next_idx < 0) || ((uint32_t)next_idx >= model->num_nodes)) {
            return OBCML_ERR_INVALID_MODEL;
        }
        cur_idx = (uint32_t)next_idx;
    }

    return OBCML_ERR_CYCLE_DETECTED;
}

size_t obcml_dt_memory_footprint(const obcml_dt_model_t *model)
{
    if (model == NULL) {
        return 0U;
    }
    return sizeof(obcml_dt_model_t) + ((size_t)model->num_nodes * sizeof(obcml_dt_node_t));
}

