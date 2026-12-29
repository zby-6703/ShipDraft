# DraftFormer

An end-to-end implementation for ship draft-depth estimation. The project combines ship-region localization, multi-task visual parsing, and structure-constrained depth estimation into a reproducible inference pipeline.

[中文说明](README.md)

## Pipeline

1. **Region localization** (`shipdetr/`): ShipDETR or Faster R-CNN detects the `waterlineArea` region.
2. **Multi-task parsing** (`draft_perception/`) uses RF-DETR-Seg Nano with two shared decoder layers and 60 interchangeable queries to segment character and water instances. Training and inference use 512×256 inputs (height × width).
3. **Depth estimation and evaluation** (`utils/`): geometric/structural priors convert predictions into draft depth and evaluation metrics.

## Repository layout

```text
DraftFormer/
├── draft_perception/  # Standalone RF-DETR-Seg Nano perception and inference
├── draft_bench/       # Training, validation and cross-dataset evaluation
├── DraftFormer/       # Original model for reproducing earlier work
├── shipdetr/          # Region localization models
├── utils/             # Depth algorithms and evaluation metrics
├── configs/           # YAML configurations
├── scripts/           # Training, inference, and evaluation scripts
├── demo/              # Three-stage demo and visualizations
├── checkpoints/       # Local model weights
└── data/              # Local data directory (not public)
```

## Installation

The [default perception model](draft_perception/README.md) uses PyTorch. Crop inference adds NumPy and OpenCV. No RF-DETR checkout or package is required. The region locator in the full demo still needs Detectron2. Run commands from the repository root.

```bash
conda run -n draftformer python -m pip install -r draft_perception/requirements.txt
```

For training and localization, match PyTorch, torchvision, CUDA and Detectron2 versions. See `requirements.txt` for the rest of the project.

## Data and checkpoints

Keep datasets and weights local. Crop inference and the demo both default to `checkpoints/draft_perception_seg.pt`. Store a trained `rf_seg/best.pt` there or specify a different checkpoint with `--weights` for crops and `--stage2-weights` for the demo. See [checkpoint instructions](checkpoints/README.md) and the [dataset layout](data/README.md).

## Quick start

### Training and crop inference

```bash
bash scripts/run_train.sh

conda run -n draftformer python -m draft_perception.predict \
  --weights ./output/draft_perception/rf_seg/best.pt \
  --input ./data/public_reading_multitask_original/images/test \
  --output-dir ./output/perception_predictions
```

### Faster R-CNN region localization

```bash
conda run -n draftformer python -m scripts.predict_shipdetr \
  --config-file ./configs/faster_rcnn_ship_component.yaml \
  --weights ./checkpoints/faster-rcnn.pth \
  --input ./demo \
  --output-dir ./output/stage1 \
  --save-vis --save-json
```

For ShipDETR, provide a checkpoint compatible with `configs/shipdetr_ship_component.yaml`.

### Three-stage demo

The default predictor uses Nano weights. To reproduce the original DraftFormer pipeline, supply its weights and matching `--stage2-config`.

```bash
conda run -n draftformer python demo/demo.py \
  --stage1-weights ./checkpoints/faster-rcnn.pth \
  --input ./demo \
  --stage1-output ./output/demo_result1 \
  --stage2-output ./output/demo_result2 \
  --stage3-output ./output/demo_result3 \
  --demo-vis-dir ./output/demo_visualizations \
  --score-thresh 0.3 \
  --device cuda
```

### Estimate depth from predictions

```bash
conda run -n draftformer python -m scripts.estimate_draft_depth_from_predictions \
  --input ./output/demo_result2 \
  --output ./output/demo_result3/predictions_depth.csv
```

See `scripts/README.md` and `configs/README.md` for training and evaluation commands. Before training, make sure the local dataset follows the `images/`, `detect_labels/`, and `segment_labels/` layout expected by the dataset registration code.

The [lightweight multi-task comparison](draft_bench/README.md) fine-tunes RT-DETRv4-S and RF-DETR Nano on public data and evaluates character detection, water segmentation and structure-constrained readings on separate public and field test sets.

The [hybrid_reading comparison guide](archive/comparison/README.md) covers training MTL-VDR, VDDNet, SDRNet, shipdraft and DraftFormer on the same split and comparing the native and structure-constrained readers on shared shipdraft predictions.

## Release checklist

1. Ensure `data/` contains no images, annotations, or personal paths; keep only `data/README.md`.
2. Publish checkpoints as GitHub Release assets and verify the download instructions and filenames.
3. Re-run imports, inference, and the demo in a clean environment.
4. Add the paper citation, software license, and dataset license information before publication where applicable.
