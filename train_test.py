"""Prepare sequence splits, train SHDG-HGF and evaluate a saved run."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import yaml

from action_predict import CATEGORIES, VEHICLE
from car_data import SPLITS, load_samples, split_groups


ROOT = Path(__file__).resolve().parent
KEY_FIELDS = ("set_id", "sequence", "category", "target_id", "key_frame")


def load_config(dataset):
    options = {}
    for name in ("paper", dataset):
        path = ROOT / "configs" / f"{name}.yaml"
        with path.open(encoding="utf-8") as handle:
            options.update(yaml.safe_load(handle))
    graph = options["graph"]
    if any(graph[name] <= 0 for name in (
        "hidden_dim", "attention_heads", "lane_width_m", "screening_range_m",
        "platoon_threshold_m", "vru_grid_size_m", "conflict_threshold_m",
    )) or not 0 <= graph["screening_threshold"] < 1:
        raise ValueError("Graph sizes and distances must be positive, and the screening threshold in [0, 1).")
    ratios = options["split"]["ratios"]
    if len(ratios) != len(SPLITS) or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("Supply three positive split ratios that sum to one.")
    return options


def load_2d_predictions(path, samples):
    expected = {sample.key for sample in samples}
    predictions = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = set((*KEY_FIELDS, "p_cross", *(f"p{i}" for i in range(6))))
        if required - set(reader.fieldnames or ()):
            raise ValueError(f"The 2D CSV requires columns {', '.join(sorted(required))}.")
        for row in reader:
            key = tuple(row[field] for field in KEY_FIELDS)
            if key not in expected:
                continue
            if key in predictions:
                raise ValueError(f"Duplicate 2D prediction for {key}")
            probability = np.zeros(7, dtype=np.float32)
            if key[2] == "vehicle":
                probability[:6] = [float(row[f"p{i}"]) for i in range(6)]
            else:
                probability[6] = float(row["p_cross"])
            if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
                raise ValueError(f"Invalid 2D probabilities for {key}")
            if key[2] == "vehicle":
                total = probability[:6].sum()
                if not np.isclose(total, 1, rtol=0, atol=1e-5):
                    raise ValueError(f"Vehicle 2D probabilities must sum to one for {key}")
                probability[:6] /= total
            predictions[key] = probability
    missing = expected - predictions.keys()
    if missing:
        raise ValueError(f"Missing 2D predictions for {len(missing)} samples; first is {min(missing)}.")
    return predictions


def write_yaml(path, data):
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def read_yaml(path):
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_splits(out, splits, samples):
    with (out / "splits.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("group", "split"))
        writer.writerows((group, split) for split in SPLITS for group in splits[split])
    with (out / "sample_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow((*KEY_FIELDS, "split"))
        writer.writerows((*sample.key, split) for split in SPLITS for sample in samples[split])


def split_samples(options, data_root, manifest, scene_map):
    dataset = options["dataset"]
    if scene_map is None and dataset["name"] == "nuscenes":
        default_map = data_root / "scene_mapping.csv"
        if default_map.is_file():
            scene_map = default_map
    groups = load_samples(
        data_root, dataset["frames_per_second"], dataset["observation_seconds"],
        dataset["prediction_horizon_seconds"], scene_map,
    )
    splits = split_groups(groups, options["split"]["ratios"], options["split"]["seed"], manifest)
    samples = {
        split: [sample for group in splits[split] for sample in groups[group]]
        for split in SPLITS
    }
    keys = [sample.key for split in SPLITS for sample in samples[split]]
    if len(keys) != len(set(keys)):
        raise ValueError("Each observation must have a unique sequence/category/target/key-frame key.")
    for split in SPLITS:
        print(f"{split}: {len(splits[split])} groups, {len(samples[split])} targets")
    return splits, samples


def sample_index_hash(samples):
    digest = hashlib.sha256()
    for split in SPLITS:
        for sample in sorted(samples[split], key=lambda sample: sample.key):
            digest.update(repr((split, sample.key, sample.label)).encode("utf-8") + b"\n")
    return digest.hexdigest()


def evaluate(model, test_data, threshold):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    all_targets, all_probabilities = [], []
    for graph, y_true in test_data:
        all_targets.append(y_true.numpy())
        all_probabilities.append(model(graph, training=False).numpy())
    targets = np.concatenate(all_targets)
    probabilities = np.concatenate(all_probabilities)
    results = {}
    for code, category in enumerate(CATEGORIES[:3]):
        mask = targets[:, 0] == code
        y_true = targets[mask, 1]
        if not len(y_true):
            results[category] = {"n": 0}
            continue
        if code == VEHICLE:
            prediction = probabilities[mask, :6].argmax(axis=1)
            average, labels = "macro", list(range(6))
        else:
            prediction = (probabilities[mask, 6] >= threshold).astype(int)
            average, labels = "binary", None
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, prediction, average=average, labels=labels, zero_division=0,
        )
        results[category] = {
            "n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, prediction)),
            "f1": float(f1), "precision": float(precision), "recall": float(recall),
        }
    return results


def run(args):
    if args.command == "config":
        print(yaml.safe_dump(load_config(args.dataset), sort_keys=False), end="")
        return

    if args.command == "evaluate":
        options = read_yaml(args.run_dir / "run.yaml")
        manifest = args.run_dir / "splits.csv"
    else:
        options = load_config(args.dataset)
        manifest = args.split_manifest
    splits, samples = split_samples(options, args.data_root, manifest, args.scene_map)
    if args.command == "prepare":
        args.out.mkdir(parents=True, exist_ok=False)
        write_splits(args.out, splits, samples)
        return

    if args.command == "train":
        options["run"] = {
            "use_2d": args.predictions_2d is not None,
            "sample_index_hash": sample_index_hash(samples),
        }
        for name in ("batch_size", "epochs"):
            value = getattr(args, name)
            if value is not None:
                options["training"][name] = value
    else:
        if options["run"]["use_2d"] != (args.predictions_2d is not None):
            raise ValueError("Match the saved run's 3D-only or 2D-fusion mode.")
        if options["run"]["sample_index_hash"] != sample_index_hash(samples):
            raise ValueError("The eligible targets, labels or split assignments differ from the saved run.")

    use_2d = options["run"]["use_2d"]
    selected = SPLITS if args.command == "train" else ("test",)
    predictions = (
        load_2d_predictions(args.predictions_2d, [sample for split in selected for sample in samples[split]])
        if use_2d else {}
    )

    import tensorflow as tf
    from model import Car_intention, intention_loss, make_dataset

    if args.cpu:
        tf.config.set_visible_devices([], "GPU")
    tf.keras.utils.set_random_seed(options["training"]["seed"])
    graph_options = options["graph"]
    training = options["training"]
    model = Car_intention(graph_options, training["l2"], use_2d=use_2d)
    test_data = make_dataset(samples["test"], graph_options, training["batch_size"], predictions)
    if args.command == "train":
        args.out.mkdir(parents=True, exist_ok=False)
        write_splits(args.out, splits, samples)
        write_yaml(args.out / "run.yaml", options)
        weights = args.out / "model.weights.h5"
        training_seed = training["seed"]
        train_data = make_dataset(samples["train"], graph_options, training["batch_size"],
                                  predictions, shuffle_seed=training_seed)
        val_data = make_dataset(samples["val"], graph_options, training["batch_size"], predictions)
        optimizer = tf.keras.optimizers.Adam(learning_rate=training["learning_rate"])
        model.compile(optimizer=optimizer, loss=intention_loss)
        checkpoint = tf.keras.callbacks.ModelCheckpoint(
            str(weights), monitor="val_loss", save_best_only=True, save_weights_only=True,
        )
        model.fit(train_data, validation_data=val_data, epochs=training["epochs"],
                  callbacks=[checkpoint], shuffle=False)
    else:
        weights = args.run_dir / "model.weights.h5"
        graph, _ = next(iter(test_data))
        model(graph, training=False)
    model.load_weights(str(weights))
    results = evaluate(model, test_data, options["evaluation"]["crossing_threshold"])
    if args.command == "train":
        write_yaml(args.out / "results.yaml", results)
    print(yaml.safe_dump(results, sort_keys=False), end="")


def _positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("config", "prepare", "train", "evaluate"):
        command = commands.add_parser(name)
        if name in {"config", "prepare", "train"}:
            command.add_argument("--dataset", choices=("self_collected", "nuscenes"), required=True)
        if name != "config":
            command.add_argument("--data-root", type=Path, required=True)
            command.add_argument("--scene-map", type=Path)
        if name in {"prepare", "train"}:
            command.add_argument("--split-manifest", type=Path)
            command.add_argument("--out", type=Path, required=True, help="New output directory")
        if name in {"train", "evaluate"}:
            command.add_argument("--predictions-2d", type=Path)
            command.add_argument("--cpu", action="store_true")
        if name == "train":
            command.add_argument("--batch-size", type=_positive_int)
            command.add_argument("--epochs", type=_positive_int)
        if name == "evaluate":
            command.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
