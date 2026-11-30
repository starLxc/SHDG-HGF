"""Read converted sequence XML and extract label-free observation windows."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from action_predict import CATEGORIES, CYCLIST, EGO, Node, PEDESTRIAN, VEHICLE


SPLITS = ("train", "val", "test")
ACTION = {"walking": 1, "moving": 1, "motion": 1, "motionless": 0, "standing": 0, "unmoving": 0}
GESTURE = {"hand_yield": 1, "hand_right_of_way": 2, "hand_rightofway": 2}
DEFLECTION = {"no_deflection": 0, "left_deflection": 1, "right_deflection": 2}
LEGACY_DEFLECTION = {"hand_yield": 1, "hand_right_of_way": 2, "hand_rightofway": 2}
SPEED = {
    "stopping": 0, "stationary": 0, "normal_driving": 1, "constant_speed": 1,
    "braking": 2, "decelerating": 2, "accelerate": 3, "accelerating": 3,
}
LOCATION = {
    "in_same_rode_lane": 0, "in_same_road_lane": 0, "same_lane": 0,
    "in_incoming_lane": 1, "opposite_lane": 1,
    "left_adjacent_lane": 2, "right_adjacent_lane": 3,
    "in_outgoing_lane": 4, "at_left_parking": 5, "at_right_parking": 6,
}
UNDEFINED = {"", "none", "undefine", "__undefined__", "unknown"}
BOX_ATTRS = ("x", "y", "z", "l", "w", "h")


@dataclass(frozen=True)
class Sample:
    set_id: str
    sequence: str
    target_id: tuple
    key_frame: int
    label: int
    frames: tuple
    scene: str = ""

    @property
    def group(self):
        return self.scene or f"{self.set_id}/{self.sequence}"

    @property
    def category(self):
        return self.target_id[0]

    @property
    def key(self):
        return (self.set_id, self.sequence, CATEGORIES[self.category],
                self.target_id[1], str(self.key_frame))


def _token(value):
    return (value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _encode(value, codes, name):
    token = _token(value)
    if token in UNDEFINED:
        return 0
    try:
        return codes[token]
    except KeyError as exc:
        raise ValueError(f"Unrecognized {name}: {value!r}") from exc


def _node(box, category, attrs):
    try:
        geometry = tuple(float(box.attrib[k]) for k in BOX_ATTRS)
        yaw = float(box.attrib["rotation"])
    except (KeyError, ValueError):
        return None
    if not np.isfinite((*geometry, yaw)).all() or min(geometry[3:]) <= 0:
        return None

    road_region = ""
    if category == VEHICLE:
        location = _encode(attrs.get("car_location"), LOCATION, "car_location")
        first = _encode(attrs.get("speed"), SPEED, "speed")
        second = location
        region = {1: "opposite", 5: "left_parking", 6: "right_parking"}.get(location, "same_flow")
        road_region = attrs.get("road_region") or box.get("road_region") or region
    else:
        first = _encode(attrs.get("action") or attrs.get("action_cyc"), ACTION, "action")
        if category == PEDESTRIAN:
            # Rare legacy gesture values are outside the three retained classes.
            second = GESTURE.get(_token(attrs.get("gesture")), 0)
        else:
            head = attrs.get("head_deflection")
            second = (_encode(head, DEFLECTION, "head_deflection") if head is not None
                      else LEGACY_DEFLECTION.get(_token(attrs.get("gesture")), 0))
    return Node(category, geometry[:3], geometry[3:], yaw, (first, second, 0), road_region)


def _read_tracks(annotation):
    frames, track_frames = defaultdict(dict), defaultdict(set)
    for track in ET.parse(annotation).getroot().findall("track"):
        label = _token(track.get("label"))
        if label in {"other", "ignored", "dontcare"}:
            continue
        category = {"pedestrian": PEDESTRIAN, "cyclist": CYCLIST}.get(label, VEHICLE)
        boxes = track.findall("box")
        track_id = next((text.strip() for box in boxes
                         if (text := box.findtext("./attribute[@name='id']"))), None)
        if track_id is None:
            continue
        identity = (category, track_id)
        for box in boxes:
            if float(box.get("outside", "0")) == 1:
                continue
            attrs = {attr.get("name"): attr.text for attr in box.findall("attribute")}
            node = _node(box, category, attrs)
            if node is not None:
                frame = int(box.get("frame"))
                frames[frame][identity] = node
                track_frames[identity].add(frame)
    return frames, track_frames


def _ego_speeds(ego_file, frame_numbers):
    observed = {
        int(frame.attrib["id"]): float(frame.attrib["OBD_speed"])
        for frame in ET.parse(ego_file).getroot().findall("frame")
        if "OBD_speed" in frame.attrib and np.isfinite(float(frame.attrib["OBD_speed"]))
    }
    speeds, speed = {}, 0.0
    readings = iter(sorted(observed.items()))
    pending = next(readings, None)
    for frame in sorted(frame_numbers):
        while pending is not None and pending[0] <= frame:
            _, speed = pending
            pending = next(readings, None)
        speeds[frame] = speed
    return speeds


def _read_scene_mapping(path):
    mapping = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            clip, scene = row["output_scene"], row["source_scene"]
            if not clip or not scene or (clip in mapping and mapping[clip] != scene):
                raise ValueError(f"Invalid or conflicting scene mapping for {clip!r}.")
            mapping[clip] = scene
    return mapping


def load_samples(root, fps, observation_seconds, horizon_seconds, scene_map=None):
    """Use the annotated key frame and a fixed horizon in source-frame time."""
    observation = round(fps * observation_seconds)
    horizon = round(fps * horizon_seconds)
    if min(observation, horizon) < 1 or not (
        np.isclose(observation, fps * observation_seconds)
        and np.isclose(horizon, fps * horizon_seconds)
    ):
        raise ValueError("The observation and horizon must each be a positive whole number of frames.")
    root = Path(root)
    mapped_scenes = _read_scene_mapping(scene_map) if scene_map is not None else None
    annotations = sorted((root / "annotations").glob("*/*_annt.xml"))
    if not annotations:
        raise FileNotFoundError(f"No converted annotations under {root / 'annotations'}")
    groups = defaultdict(list)
    for annotation in annotations:
        set_id = annotation.parent.name
        sequence = annotation.name.removesuffix("_annt.xml")
        scene = ""
        if mapped_scenes is not None:
            scene = mapped_scenes.get(f"{set_id}/{sequence}") or mapped_scenes.get(sequence)
            if scene is None:
                raise ValueError(f"The scene mapping does not cover {set_id}/{sequence}.")
        attributes = root / "annotations_attributes" / set_id / f"{sequence}_attributes.xml"
        ego_file = root / "annotations_vehicle" / set_id / f"{sequence}_obd.xml"
        frames, track_frames = _read_tracks(annotation)
        speeds = _ego_speeds(ego_file, frames)
        for frame, nodes in frames.items():
            nodes[EGO, "ego"] = Node(EGO, (0, 0, 0), (0, 0, 0), 0, (0, 0, speeds[frame]))

        for target in ET.parse(attributes).getroot():
            category = {"pedestrian": PEDESTRIAN, "cyclist": CYCLIST}.get(target.tag, VEHICLE)
            identity = (category, target.get("id"))
            key_attr, label_attr, classes = (
                ("point", "intention", 6) if category == VEHICLE
                else ("crossing_point", "crossing", 2)
            )
            if identity not in track_frames or label_attr not in target.attrib:
                continue
            label = int(target.get(label_attr))
            if label == -1:
                continue
            if not 0 <= label < classes:
                raise ValueError(f"{attributes}: invalid intention label {label}.")
            target_frames = track_frames[identity]
            if label == 0 or (category == VEHICLE and label == 1):
                # Section 3.2. Stationary, lane-keeping, and non-crossing tracks.
                if len(target_frames) < 3:
                    continue
                key_frame = sorted(target_frames)[-3]
            else:
                # Use the manually verified onset for crossing, turning and lane changes.
                if key_attr not in target.attrib:
                    continue
                key_frame = int(target.get(key_attr))
                if key_frame not in target_frames:
                    continue
            last_observed = key_frame - horizon
            observed = range(last_observed - observation + 1, last_observed + 1)
            if not all(f in target_frames for f in observed):
                continue
            sample = Sample(set_id, sequence, identity, key_frame, label,
                            tuple(frames[f] for f in observed), scene)
            groups[sample.group].append(sample)
    if not groups:
        raise ValueError("No labeled tracks have a complete observation window at the configured horizon.")
    return dict(groups)


def split_groups(groups, ratios, seed, manifest=None):
    """Assign whole sequences/scenes, aiming for the same class mix in each split."""
    result = {split: [] for split in SPLITS}
    if manifest is not None:
        with open(manifest, newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                group = row["group"]
                if row["split"] not in result or not group:
                    raise ValueError(f"Invalid split row: {row}")
                result[row["split"]].append(group)
        assigned = [group for entries in result.values() for group in entries]
        if len(set(assigned)) != len(assigned) or set(groups) - set(assigned):
            raise ValueError("The split manifest must assign each eligible group exactly once.")
        for split in SPLITS:
            result[split] = [group for group in result[split] if group in groups]
    else:
        names = sorted(groups)
        if len(names) < len(SPLITS):
            raise ValueError("At least three eligible sequences/scenes are needed for disjoint splits.")
        counts = np.zeros((len(names), 10), dtype=int)
        for i, group in enumerate(names):
            for sample in groups[group]:
                counts[i, (0, 2, 4)[sample.category] + sample.label] += 1
        class_totals = counts.sum(axis=0)
        desired = np.asarray(ratios)[:, None]
        targets = np.cumsum(ratios)[:2] * class_totals.sum()
        generator = np.random.default_rng(seed)
        best = None
        for _ in range(1024):
            order = generator.permutation(len(names))
            cumulative = counts[order].sum(axis=1).cumsum()
            first = 1 + np.argmin(abs(cumulative[:-2] - targets[0]))
            second = first + 1 + np.argmin(abs(cumulative[first:-1] - targets[1]))
            parts = np.split(order, (first, second))
            totals = np.asarray([counts[part].sum(axis=0) for part in parts])
            observed_classes = class_totals > 0
            mix = totals[:, observed_classes] / class_totals[observed_classes]
            size = totals.sum(axis=1, keepdims=True) / class_totals.sum()
            score = np.square(size - desired).sum() + np.square(mix - desired).mean()
            if best is None or score < best[0]:
                best = score, parts
        for split, part in zip(SPLITS, best[1]):
            result[split] = sorted(names[i] for i in part)

    if any(not result[split] for split in SPLITS):
        raise ValueError("Each split must contain at least one group with eligible samples.")
    return result
