"""Trainable SHDG-HGF encoder, intention heads and distance gate."""

import numpy as np
import tensorflow as tf

from action_predict import EDGE_DIM, HYPEREDGE_DIM, NODE_DIM, VEHICLE, build_sample_graph


class DirectedAttention(tf.keras.layers.Layer):
    def __init__(self, hidden_dim, regularizer):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.regularizer = regularizer
        self.node_fc = tf.keras.layers.Dense(
            hidden_dim, use_bias=False, kernel_regularizer=regularizer,
        )

    def build(self, input_shape):
        self.edge_kernel = self.add_weight(
            name="edge_kernel", shape=(EDGE_DIM, self.hidden_dim),
            initializer="glorot_uniform", regularizer=self.regularizer,
        )
        self.score_kernel = self.add_weight(
            name="score_kernel", shape=(3 * self.hidden_dim, 1),
            initializer="glorot_uniform", regularizer=self.regularizer,
        )
        super().build(input_shape)

    def call(self, x, src, dst, edge_attr):
        z = self.node_fc(x)
        node_count = tf.shape(z)[0]
        recipient, neighbor, edge_score = tf.split(self.score_kernel, 3, axis=0)
        # Contract W_e and the edge block of W_a before scoring each edge.
        score = tf.gather(tf.matmul(z, recipient), dst) + tf.gather(tf.matmul(z, neighbor), src)
        score += tf.matmul(edge_attr, tf.matmul(self.edge_kernel, edge_score))
        score = tf.squeeze(tf.nn.leaky_relu(score), axis=-1)
        max_score = tf.math.unsorted_segment_max(score, dst, node_count)
        exp_score = tf.exp(score - tf.gather(max_score, dst))
        normalizer = tf.math.unsorted_segment_sum(exp_score, dst, node_count)
        alpha = tf.math.divide_no_nan(exp_score, tf.gather(normalizer, dst))
        adjacency = tf.SparseTensor(
            tf.cast(tf.stack([dst, src], axis=1), tf.int64),
            alpha, tf.cast(tf.stack([node_count, node_count]), tf.int64),
        )
        return z + tf.sparse.sparse_dense_matmul(adjacency, z)


class GraphHypergraphEncoder(tf.keras.layers.Layer):
    def __init__(self, options, regularizer):
        super().__init__()
        hidden_dim, num_heads = options["hidden_dim"], options["attention_heads"]
        self.track_gru = tf.keras.layers.GRU(
            NODE_DIM - 4, return_sequences=True, kernel_regularizer=regularizer,
            recurrent_regularizer=regularizer,
        )
        self.heads = [DirectedAttention(hidden_dim, regularizer) for _ in range(num_heads)]
        self.graph_norm = tf.keras.layers.LayerNormalization()
        self.hyperedge_fc = tf.keras.layers.Dense(
            hidden_dim * num_heads, activation="relu", kernel_regularizer=regularizer,
        )
        self.hyper_norm = tf.keras.layers.LayerNormalization()
        self.gate_fc = self._linear(hidden_dim * num_heads, regularizer, "sigmoid")
        self.fusion_fc = self._linear(hidden_dim, regularizer)

    @staticmethod
    def _linear(units, regularizer, activation=None):
        return tf.keras.layers.Dense(
            units, use_bias=False, activation=activation, kernel_regularizer=regularizer,
        )

    def call(self, graph, training=False):
        tracks = graph["tracks"]
        # Section 2.1. Encode each track causally and retain the category one-hot.
        numeric = self.track_gru(tracks[..., 4:], mask=graph["track_mask"], training=training)
        encoded = tf.concat([tracks[..., :4], numeric], axis=-1)
        x = tf.gather_nd(encoded, graph["node_locations"])
        src, dst = tf.unstack(graph["edge_index"], axis=1)
        node_count = tf.shape(x)[0]

        # Eqs. (23)-(27). Softmax is normalized per recipient, per head.
        heads = [head(x, src, dst, graph["edge_attr"]) for head in self.heads]
        z_graph = self.graph_norm(tf.concat(heads, axis=-1))

        # Eqs. (28)-(29). Sparse incidence operations implement H^T Z and H U.
        node, hyperedge = tf.unstack(graph["incidence_index"], axis=1)
        weight = graph["incidence_weight"][:, None]
        hyperedge_count = tf.shape(graph["hyperedge_attr"])[0]
        gathered = tf.math.unsorted_segment_sum(
            tf.gather(z_graph, node) * weight, hyperedge, hyperedge_count,
        )
        u = self.hyperedge_fc(tf.concat([gathered, graph["hyperedge_attr"]], axis=-1))
        scattered = tf.math.unsorted_segment_sum(
            tf.gather(u, hyperedge) * weight, node, node_count,
        )
        degree = tf.math.unsorted_segment_sum(weight, node, node_count)
        z_hyper = self.hyper_norm(tf.math.divide_no_nan(scattered, degree))

        # Eqs. (30)-(32).
        gate = self.gate_fc(tf.concat([z_graph, z_hyper], axis=-1))
        return self.fusion_fc(gate * z_graph + (1.0 - gate) * z_hyper)


class Car_intention(tf.keras.Model):
    def __init__(self, options, l2, use_2d=False):
        super().__init__()
        regularizer = tf.keras.regularizers.L2(l2)
        self.encoder = GraphHypergraphEncoder(options, regularizer)
        self.vehicle_head = tf.keras.layers.Dense(6, activation="softmax", kernel_regularizer=regularizer)
        self.crossing_head = tf.keras.layers.Dense(1, activation="sigmoid", kernel_regularizer=regularizer)
        self.distance_gate = (
            tf.keras.layers.Dense(1, activation="sigmoid", kernel_initializer="zeros",
                                  kernel_regularizer=regularizer)
            if use_2d else None
        )

    def call(self, graph, training=False):
        # Eq. (33). Read z_i at the last observed target node.
        target = tf.gather(self.encoder(graph, training=training), graph["target_index"])
        p_3d = tf.concat([self.vehicle_head(target), self.crossing_head(target)], axis=-1)
        if self.distance_gate is None:
            return p_3d

        # Eqs. (35)-(36). Each row uses its own target-to-ego distance.
        weight_3d = self.distance_gate(graph["distance"][:, None])
        return weight_3d * p_3d + (1.0 - weight_3d) * graph["p_2d"]


def intention_loss(y_true, probability):
    category, label = tf.unstack(tf.cast(y_true, tf.int32), axis=1)
    is_vehicle = category == VEHICLE
    vehicle = tf.keras.losses.sparse_categorical_crossentropy(label, probability[:, :6])
    crossing = tf.keras.losses.binary_crossentropy(
        tf.cast(tf.where(is_vehicle, 0, label)[:, None], tf.float32), probability[:, 6:],
    )
    return tf.where(is_vehicle, vehicle, crossing)


def batch_graphs(graphs):
    """Batch variable-size graphs as disjoint unions with shifted indices."""
    fields = {key: [] for key in INPUTS}
    tracks = nodes = hyperedges = 0
    for graph in graphs:
        for key in ("tracks", "track_mask", "edge_attr", "hyperedge_attr", "incidence_weight"):
            fields[key].append(graph[key])
        fields["node_locations"].append(graph["node_locations"] + np.array([tracks, 0], np.int32))
        fields["edge_index"].append(graph["edge_index"] + nodes)
        offset = np.array([nodes, hyperedges], dtype=np.int32)
        fields["incidence_index"].append(graph["incidence_index"] + offset)
        fields["target_index"].append(np.asarray([graph["target_index"] + nodes], dtype=np.int32))
        fields["distance"].append(np.asarray([graph["distance"]], dtype=np.float32))
        fields["p_2d"].append(graph["p_2d"][None, :])
        tracks += len(graph["tracks"])
        nodes += len(graph["node_locations"])
        hyperedges += len(graph["hyperedge_attr"])
    return {key: np.concatenate(value, axis=0) for key, value in fields.items()}


INPUTS = {
    "tracks": tf.TensorSpec((None, None, NODE_DIM), tf.float32),
    "track_mask": tf.TensorSpec((None, None), tf.bool),
    "node_locations": tf.TensorSpec((None, 2), tf.int32),
    "edge_index": tf.TensorSpec((None, 2), tf.int32),
    "edge_attr": tf.TensorSpec((None, EDGE_DIM), tf.float32),
    "incidence_index": tf.TensorSpec((None, 2), tf.int32),
    "incidence_weight": tf.TensorSpec((None,), tf.float32),
    "hyperedge_attr": tf.TensorSpec((None, HYPEREDGE_DIM), tf.float32),
    "target_index": tf.TensorSpec((None,), tf.int32),
    "distance": tf.TensorSpec((None,), tf.float32),
    "p_2d": tf.TensorSpec((None, 7), tf.float32),
}


def make_dataset(samples, graph_options, batch_size, predictions, shuffle_seed=None):
    indices = np.arange(len(samples))
    generator = np.random.default_rng(shuffle_seed)

    def batches():
        order = generator.permutation(indices) if shuffle_seed is not None else indices
        for start in range(0, len(order), batch_size):
            graphs, labels = [], []
            for idx in order[start:start + batch_size]:
                sample = samples[idx]
                graph = build_sample_graph(sample, graph_options)
                graph["p_2d"] = predictions.get(sample.key, np.zeros(7, dtype=np.float32))
                graphs.append(graph)
                labels.append((sample.category, sample.label))
            yield batch_graphs(graphs), np.asarray(labels, dtype=np.int32)

    signature = (INPUTS, tf.TensorSpec((None, 2), tf.int32))
    dataset = tf.data.Dataset.from_generator(batches, output_signature=signature)
    steps = (len(samples) + batch_size - 1) // batch_size
    return dataset.apply(tf.data.experimental.assert_cardinality(steps)).prefetch(1)
