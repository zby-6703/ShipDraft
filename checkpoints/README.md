# Local checkpoints

Model weights stay local. Run commands from the repository root.

| Path | Use |
| --- | --- |
| `pretrained/rf-detr-seg-nano.pt` | [RF-DETR-Seg Nano COCO initialization](https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth) for `python -m shipdraft.train` |
| `draft_perception_seg.pt` | Selected ShipDraft checkpoint for `python -m shipdraft.predict` and `python -m shipdraft.evaluate` |
| `faster-rcnn.pth` | Region locator for the separate first stage |
| `pretrained/` | Additional initializers for the [archived comparison models](../archive/comparison/README.md) |
| `archive/` | Historical checkpoints kept for reference |

The model uses two decoder layers with their corresponding mask blocks, 60 queries, nine classes and a 512 × 256 input (height × width). The training initializer uses the first two layers and first 60 query embeddings of the COCO model. Inference loads the trained checkpoint directly.

Training saves `best.pt` and `last.pt` under the run directory. To evaluate a new model without changing the default, pass `--weights runs/<run>/best.pt` to either inference or evaluation. Promote a selected `best.pt` to `draft_perception_seg.pt` explicitly when changing the default.
