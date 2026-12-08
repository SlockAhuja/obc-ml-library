/**
 * @file decision_tree.h
 * @brief Lightweight, iterative, zero-allocation Decision Tree Classifier API.
 */

#ifndef OBCML_DECISION_TREE_H
#define OBCML_DECISION_TREE_H

#include "obcml/obcml.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Decision tree payload sub-header size in bytes. */
#define OBCML_DT_SUBHEADER_SIZE ((size_t)16U)
/** @brief Serialized size of one decision tree node in bytes. */
#define OBCML_DT_NODE_WIRE_SIZE ((size_t)16U)

/**
 * @brief Flat index-based Decision Tree node record (16 bytes).
 *
 * Leaf convention:
 *   left_child == -1, right_child == -1, feature_index == -1, class_label >= 0.
 * Internal node convention:
 *   feature_index >= 0, left_child >= 0, right_child >= 0, class_label == -1.
 */
typedef struct {
    obcml_real_t threshold;
    int32_t      left_child;
    int32_t      right_child;
    int16_t      feature_index;
    int16_t      class_label;
} obcml_dt_node_t;

/**
 * @brief Runtime handle for a Decision Tree model (no dynamic memory ownership).
 */
typedef struct {
    uint32_t               num_features;
    uint32_t               num_classes;
    uint32_t               num_nodes;
    uint32_t               max_depth;
    uint32_t               root_index;
    const obcml_dt_node_t *nodes;
} obcml_dt_model_t;

/**
 * @brief Bind and validate a compile-time static Decision Tree node array (e.g., from *_model.h).
 */
obcml_status_t obcml_dt_init_static(
    obcml_dt_model_t *model,
    uint32_t num_features,
    uint32_t num_classes,
    uint32_t num_nodes,
    uint32_t max_depth,
    uint32_t root_index,
    const obcml_dt_node_t *nodes
);

/**
 * @brief Deserialize and validate a Decision Tree from a raw .obcml binary buffer
 *        into caller-provided static node storage.
 *
 * @param model        Output model handle.
 * @param buf          Raw .obcml byte buffer.
 * @param buf_len      Length of @p buf in bytes.
 * @param node_storage Caller-allocated array to receive deserialized nodes.
 * @param max_nodes    Capacity of @p node_storage (in number of nodes).
 */
obcml_status_t obcml_dt_load_from_buffer(
    obcml_dt_model_t *model,
    const uint8_t *buf,
    size_t buf_len,
    obcml_dt_node_t *node_storage,
    uint32_t max_nodes
);

/**
 * @brief Validate structural invariants of a Decision Tree model.
 */
obcml_status_t obcml_dt_validate(const obcml_dt_model_t *model);

/**
 * @brief Execute deterministic iterative Decision Tree classification.
 *
 * @param model        Validated Decision Tree model handle.
 * @param features     Input feature vector of length @p num_features.
 * @param num_features Length of @p features (must match model->num_features).
 * @param out_class    Output predicted class label [0, model->num_classes - 1].
 */
obcml_status_t obcml_dt_predict(
    const obcml_dt_model_t *model,
    const obcml_real_t *features,
    uint32_t num_features,
    int32_t *out_class
);

/**
 * @brief Return total runtime memory footprint in bytes (model struct + node table).
 */
size_t obcml_dt_memory_footprint(const obcml_dt_model_t *model);

#ifdef __cplusplus
}
#endif

#endif /* OBCML_DECISION_TREE_H */

