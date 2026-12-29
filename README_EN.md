# DraftFormer

An end-to-end implementation for ship draft-depth estimation. The project combines ship-region localization, multi-task visual parsing, and structure-constrained depth estimation into a reproducible inference pipeline.

[中文说明](README.md)

## Pipeline

1. **Region localization** (`shipdetr/`): ShipDETR or Faster R-CNN detects the `waterlineArea` region.
2. **Multi-task parsing** (`DraftFormer/`): DraftFormer performs scale-character detection and water semantic segmentation jointly.
3. **Depth estimation and evaluation** (`utils/`): geometric/structural priors convert predictions into draft depth and evaluation metrics.

## Repository layout

```text
DraftFormer/
├── DraftFormer/       # Multi-task model, training, and inference
├── shipdetr/          # Region localization models
├── utils/             # Depth algorithms and evaluation metrics
├── configs/           # YAML configurations
├── scripts/           # Training, inference, and evaluation scripts
├── demo/              # Three-stage demo and visualizations
├── checkpoints/       # Released model weights (Git LFS)
└── data/              # Local data directory (not public)
```

## Installation

Run commands from the repository root. Install a CUDA-compatible PyTorch/torchvision pair first, then Detectron2, and finally the remaining dependencies:

```bash
pip install -r requirements.txt
export PYTHONPATH=.
```

PyTorch, CUDA, and Detectron2 versions must be compatible. A dedicated conda or virtual environment is recommended.

## Data and checkpoints

- `data/` contains documentation only. The dataset is **not currently released**. Put an authorized local copy under `data/` and pass its path through the command line or YAML configuration.
- Checkpoint binaries are not committed with the source code. Download `draftformer.pth` and `faster-rcnn.pth` from [GitHub Releases](https://github.com/zby-6703/ShipDraft/releases), then place them in the local `checkpoints/` directory. See `checkpoints/README.md` for details.

- Examples use repository-relative paths and assume the current working directory is the repository root. Do not commit personal absolute paths.

## Quick start

### DraftFormer inference

```bash
python scripts/predict_draftformer.py \
  --config ./configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml \
  --weights ./checkpoints/draftformer.pth \
  --input ./data/hybrid_reading/images/test \
  --output-dir ./output/draftformer_predictions \
  --save-vis --save-json
```

### Faster R-CNN region localization

```bash
python scripts/predict_shipdetr.py \
  --config-file ./configs/faster_rcnn_ship_component.yaml \
  --weights ./checkpoints/faster-rcnn.pth \
  --input ./demo \
  --output-dir ./output/stage1 \
  --save-vis --save-json
```

For ShipDETR, provide a checkpoint compatible with `configs/shipdetr_ship_component.yaml`.

### Three-stage demo

```bash
python demo/demo.py \
  --stage1-weights ./checkpoints/faster-rcnn.pth \
  --stage2-weights ./checkpoints/draftformer.pth \
  --input ./demo \
  --stage1-output ./output/demo_result1 \
  --stage2-output ./output/demo_result2 \
  --stage3-output ./output/demo_result3 \
  --demo-vis-dir ./demo/visualizations \
  --score-thresh 0.3 \
  --device cuda
```

### Estimate depth from predictions

```bash
python scripts/estimate_draft_depth_from_predictions.py \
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
