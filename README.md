# SHDG-HGF

Source code accompanying *Conflict-Aware Graph-Hypergraph Fusion for Multi-Category Road-User Intention Recognition* by Xingchen Liu et al. The release contains the SHDG-HGF graph and hypergraph construction, TensorFlow model, dataset reader, experiment settings, and training and evaluation entry points.

## Installation

Use Python 3.10–3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python train_test.py config --dataset self_collected
python train_test.py config --dataset nuscenes
```

## Inputs

Pass an external dataset root with the converted XML layout below. Each converted self-collected sequence or nuScenes scene must retain its original group identity. The annotated nuScenes subsets described in the paper are mini, trainval01, trainval02, and trainval03. Raw nuScenes downloads first need conversion to the XML format and the category-specific intention and key-frame annotations.

```text
DATA_ROOT/
  annotations/<set>/<sequence>_annt.xml
  annotations_attributes/<set>/<sequence>_attributes.xml
  annotations_vehicle/<set>/<sequence>_obd.xml
```

- Track XML uses `<track label="...">` and `<box>` elements with `frame`, `x`, `y`, `z`, `l`, `w`, `h`, and `rotation` attributes. Positions and dimensions are in meters in the ego-centric coordinate system, and yaw is in radians. Track identifiers and per-frame behavior values use `<attribute name="...">` elements inside each box.
- Target attribute XML uses `id`, `intention`, and `point` for vehicles, and `id`, `crossing`, and `crossing_point` for pedestrian and cyclist elements. Vehicle label order is stationary, lane keeping, left lane change, right lane change, left turn, and right turn. Pedestrians and cyclists use 0 for not crossing and 1 for crossing. The reader uses the third-to-last valid track frame for stationary, lane-keeping, and not-crossing cases, and the annotated onset for crossing, turns, and lane changes. It extracts a complete one-second observation window ending one second before that frame.
- Ego-state XML uses `<frame id="..." OBD_speed="...">`. Missing readings carry forward the latest available observation, with zero initialization. Per-frame model inputs use action and gesture for pedestrians, action and head deflection for cyclists, and speed and car location for vehicles. The old cyclist XML encoding that stores head deflection under `gesture` is also supported.
- For nuScenes, `DATA_ROOT/scene_mapping.csv` is used when present. Its `output_scene,source_scene` columns map each converted sequence to its original scene. An alternative mapping can be passed with `--scene-map`. If several exported clips share one scene, supply the mapping to keep them together. Without a mapping, each `<set>/<sequence>` is treated as one group.

The distribution includes source, configuration, and documentation. Datasets, annotations, generated split lists, weights, and visualization scripts are external to the distribution.

## Train and evaluate

```sh
python train_test.py prepare --dataset self_collected --data-root DATA_ROOT --out prepared/self_collected
python train_test.py train --dataset self_collected --data-root DATA_ROOT --split-manifest prepared/self_collected/splits.csv --out runs/self_collected_3d
python train_test.py evaluate --data-root DATA_ROOT --run-dir runs/self_collected_3d
```

Use `--dataset nuscenes` for the annotated nuScenes data. A fresh training run saves its effective settings, split manifest, sample index, best-validation-loss checkpoint, and test metrics under `--out`. Evaluation reads that run's settings and verifies the sample assignment before loading its checkpoint. Use `--cpu` to run on CPU. The prepare and train commands require a new output directory.

Group-wise splitting approximates the 8:1:1 target-instance ratio while balancing the intention class distribution. To reproduce an existing experiment's split, supply its `group,split` CSV via `--split-manifest`. The test output reports accuracy, precision, recall, and F1 by road-user category. Vehicle precision, recall, and F1 are macro averages across the six classes. For pedestrians and cyclists, these metrics describe the positive crossing class.

## Distance-adaptive 2D–3D fusion

The commands above run the 3D model. To run the method with 2D–3D fusion, supply CENH crossing probabilities for pedestrian and cyclist samples and CNN-BiLSTM class probabilities for vehicle samples through `--predictions-2d` during both training and evaluation. The 2D model implementations are external dependencies for this experiment. Generate their probabilities from the same observation window and split assignments. For training samples, use out-of-fold predictions so the gate learns from held-out 2D predictions. Generate validation and test probabilities using 2D models trained on training groups only.

The CSV header is:

```text
set_id,sequence,category,target_id,key_frame,p_cross,p0,p1,p2,p3,p4,p5
```

Match the first five columns to the sample index from `prepare`. Fill `p_cross` for pedestrian and cyclist samples. Fill `p0` through `p5` for vehicles in class order, with probabilities that sum to one. Leave the unused fields empty. Training expects predictions for all three splits, and standalone evaluation expects them for the test split. The gate is trained jointly in fusion mode.

## Mapping to the manuscript

| Manuscript | Source |
| --- | --- |
| Table 1 and Eqs. (1)–(2), category geometry, behavior, ego speed and GRU | `car_data.py`, `action_predict.py`, `model.py` |
| Table 2 and Eqs. (3)–(14), directed spatial and temporal edges | `action_predict.py` |
| Eqs. (15)–(22), vehicle, VRU and conflict hyperedges, weighted incidence and hyperedge features | `action_predict.py` |
| Eqs. (23)–(33), graph attention, node–hyperedge–node propagation, gated fusion and intention heads | `model.py` |
| Eqs. (34)–(36), last-frame distance, learnable sigmoid gate and probability fusion | `action_predict.py`, `model.py` |
| Section 3.3, Adam, 100 epochs, maximum learning rate 5e-6, L2 1e-5, batch size 256, hyperedge thresholds 15/10/10 m | `configs/paper.yaml`, `configs/self_collected.yaml`, `configs/nuscenes.yaml` |

The paper specifies a screening score above 0.1 and gives the distance-decay edge feature a separate mathematical definition. The release computes the screening score as `exp(log(0.1) * distance / screening_range_m)`, using the original implementation's 50 m search range as the 0.1 boundary. The edge feature remains `exp(-distance)` as in the manuscript. Lane width (3.5 m), hidden size (128), and four attention heads retain source defaults. Use a per-frame `road_region` annotation when available. The XML reader otherwise derives compatible regions from `car_location`, with separate opposite-flow and parking regions.

The dataset presets use 10 FPS for the self-collected converted frames and 2 FPS for nuScenes keyframes. Confirm the frame indexing and cadence of any independently converted annotations before changing the presets. The training script selects the best validation-loss checkpoint. The paper's numerical results depend on the original annotations, split assignments, and 2D predictions.
