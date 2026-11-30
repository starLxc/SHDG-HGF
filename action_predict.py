"""Spatiotemporal directed graph and semantic hypergraph construction."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


CATEGORIES = ("pedestrian", "cyclist", "vehicle", "ego")
PEDESTRIAN, CYCLIST, VEHICLE, EGO = range(len(CATEGORIES))
POSITION = slice(4, 7)
SIZE = slice(7, 10)
HEADING = slice(10, 12)
NODE_DIM = 15
EDGE_DIM = 23
HYPEREDGE_DIM = 7

# Table 2. The row is the recipient i and the column is its neighbor j.
SPATIAL_TYPES = {
    (PEDESTRIAN, PEDESTRIAN): 1, (CYCLIST, CYCLIST): 2,
    (VEHICLE, VEHICLE): 3, (CYCLIST, PEDESTRIAN): 4,
    (VEHICLE, PEDESTRIAN): 5, (VEHICLE, CYCLIST): 6,
    (PEDESTRIAN, EGO): 7, (CYCLIST, EGO): 8, (VEHICLE, EGO): 9,
}
SPATIAL_MASK = np.zeros((4, 4), dtype=np.int32)
for (recipient, neighbor), edge_type in SPATIAL_TYPES.items():
    SPATIAL_MASK[recipient, neighbor] = edge_type


@dataclass(frozen=True)
class Node:
    category: int
    position: tuple
    size: tuple
    yaw: float
    behavior: tuple
    road_region: str = ""


def _node_vector(node):
    # Eqs. (1)-(2). The ego geometry occupies zero-filled slots.
    heading = (0, 0) if node.category == EGO else (np.cos(node.yaw), np.sin(node.yaw))
    return np.asarray([
        *np.eye(4, dtype=np.float32)[node.category], *node.position,
        *node.size, *heading, *node.behavior,
    ], dtype=np.float32)


def build_spatiotemporal_graph(frames, target_id, screening_threshold, screening_range_m):
    """Construct the graph for one observation window; spatial edges store j -> i."""
    track_ids = dict.fromkeys(track for frame in frames for track in frame)
    track_index = {track: i for i, track in enumerate(track_ids)}
    tracks = np.zeros((len(track_ids), len(frames), NODE_DIM), dtype=np.float32)
    mask = np.zeros(tracks.shape[:2], dtype=bool)
    node_map, locations, nodes, features = {}, [], [], []
    for t, frame in enumerate(frames):
        for track, node in frame.items():
            feature = _node_vector(node)
            idx = track_index[track]
            tracks[idx, t] = feature
            mask[idx, t] = True
            node_map[track, t] = len(nodes)
            locations.append((idx, t))
            nodes.append(node)
            features.append(feature)

    edges, attributes, spatial_pairs = [], [], []
    features = np.asarray(features, dtype=np.float32)
    screening_scale = -screening_range_m / np.log(0.1)
    for t, frame in enumerate(frames):
        row_indices = np.asarray([node_map[track, t] for track in frame], dtype=np.int32)
        categories = np.asarray([node.category for node in frame.values()], dtype=np.int32)
        positions = features[row_indices, POSITION]
        deltas = positions[None, :, :] - positions[:, None, :]
        distances = np.linalg.norm(deltas, axis=-1)
        edge_types = SPATIAL_MASK[categories[:, None], categories[None, :]]
        eligible = (edge_types > 0) & (np.exp(-distances / screening_scale) > screening_threshold)
        np.fill_diagonal(eligible, False)
        recipients, neighbors = np.nonzero(eligible)
        recipients_global, neighbors_global = row_indices[recipients], row_indices[neighbors]
        distance = distances[recipients, neighbors]

        # Eqs. (3)-(9). Headings are already unit vectors when available.
        size_i, size_j = features[recipients_global, SIZE], features[neighbors_global, SIZE]
        distance_norm = distance - 0.5 * (
            np.linalg.norm(size_i[:, :2], axis=1) + np.linalg.norm(size_j[:, :2], axis=1)
        )
        volume_i, volume_j = np.prod(size_i, axis=1), np.prod(size_j, axis=1)
        volume_ratio = volume_j / (volume_i + volume_j + 1e-6)
        similarity = np.sum(
            features[recipients_global, HEADING] * features[neighbors_global, HEADING], axis=1,
        )
        spatial = np.zeros((len(distance), EDGE_DIM), dtype=np.float32)
        spatial[:, :14] = np.column_stack([
            deltas[recipients, neighbors], distance, distance_norm, volume_ratio,
            similarity, np.exp(-distance), size_i, size_j,
        ])
        spatial[np.arange(len(distance)), 13 + edge_types[recipients, neighbors]] = 1
        edges.extend(zip(neighbors_global, recipients_global))
        attributes.extend(spatial)
        spatial_pairs.extend(zip(recipients_global, neighbors_global, distance))

        # Eqs. (10)-(14). The temporal feature occupies matching slots,
        # with zero padding for the spatial-only terms and masks.
        for recipient in frame:
            i = node_map[recipient, t]
            next_idx = node_map.get((recipient, t + 1))
            if next_idx is not None:
                delta = features[next_idx][POSITION] - features[i][POSITION]
                edge = np.zeros(EDGE_DIM, dtype=np.float32)
                edge[:4] = [*delta, np.linalg.norm(delta)]
                edge[6] = np.dot(features[i][HEADING], features[next_idx][HEADING])
                edge[8:14] = [*features[i][SIZE], *features[next_idx][SIZE]]
                edges.append((i, next_idx))
                attributes.append(edge)

    edge_index = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    order = np.lexsort((edge_index[:, 0], edge_index[:, 1]))
    return {
        "tracks": tracks,
        "track_mask": mask,
        "node_locations": np.asarray(locations, dtype=np.int32).reshape(-1, 2),
        "edge_index": edge_index[order],
        "edge_attr": np.asarray(attributes, dtype=np.float32).reshape(-1, EDGE_DIM)[order],
        "target_index": node_map[target_id, len(frames) - 1],
    }, nodes, spatial_pairs


def build_hypergraph(graph, nodes, spatial_pairs, lane_width_m, tau_p, grid_size, tau_c):
    """Build frame-local hyperedges and a sparse representation of H."""
    by_frame = defaultdict(list)
    for i, (_, t) in enumerate(graph["node_locations"]):
        by_frame[int(t)].append(i)
    position = np.asarray([node.position for node in nodes], dtype=np.float32)
    hyperedges = {}

    def add(kind, members):
        if len(members) >= 2:
            hyperedges[kind, tuple(sorted(members))] = None

    for indices in by_frame.values():
        lanes, grids = defaultdict(list), defaultdict(list)
        for i in indices:
            if nodes[i].category == VEHICLE:
                lane = int(np.floor(position[i, 1] / lane_width_m))
                lanes[nodes[i].road_region, lane].append(i)
            elif nodes[i].category in (PEDESTRIAN, CYCLIST):
                grids[tuple(np.floor(position[i, :2] / grid_size).astype(int))].append(i)

        # Eqs. (15)-(16). Build lane-centered candidate sets in each region.
        for region, lane in lanes:
            candidates = [
                i for adjacent in (lane - 1, lane, lane + 1)
                for i in lanes.get((region, adjacent), ())
            ]
            candidates.sort(key=lambda i: (position[i, 0], i))
            group = []
            for i in candidates:
                if group and np.linalg.norm(position[i] - position[group[-1]]) >= tau_p:
                    add(0, group)
                    group = []
                group.append(i)
            add(0, group)

        # Eqs. (17)-(18).
        for members in grids.values():
            add(1, members)

    # Eq. (19). Only spatial SHDG edges are eligible.
    for i, j, distance in spatial_pairs:
        if nodes[i].category != nodes[j].category and distance < tau_c:
            add(2, (i, j))

    # Eqs. (20)-(22). Each incidence entry holds 1 / hyperedge cardinality.
    incidence, weights, features = [], [], []
    for edge, (kind, members) in enumerate(hyperedges):
        center = position[list(members)].mean(axis=0)
        features.append([*center, len(members), *np.eye(3)[kind]])
        incidence.extend((i, edge) for i in members)
        weights.extend([1.0 / len(members)] * len(members))
    return {
        "incidence_index": np.asarray(incidence, dtype=np.int32).reshape(-1, 2),
        "incidence_weight": np.asarray(weights, dtype=np.float32),
        "hyperedge_attr": np.asarray(features, dtype=np.float32).reshape(-1, HYPEREDGE_DIM),
    }


def build_sample_graph(sample, settings):
    graph, nodes, pairs = build_spatiotemporal_graph(
        sample.frames, sample.target_id, settings["screening_threshold"],
        settings["screening_range_m"],
    )
    graph.update(build_hypergraph(
        graph, nodes, pairs, settings["lane_width_m"], settings["platoon_threshold_m"],
        settings["vru_grid_size_m"], settings["conflict_threshold_m"],
    ))
    # Eq. (34). Read the target's distance in the last observed frame.
    graph["distance"] = np.linalg.norm(sample.frames[-1][sample.target_id].position)
    return graph
