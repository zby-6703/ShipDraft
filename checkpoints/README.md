# Local model checkpoints

Weights are excluded from Git. From the project root, pass paths to the CLI or store files here.

- `draft_perception_seg.pt` is the shared default for crop inference and the demo. Use the two-layer RF-DETR-Seg Nano checkpoint with 60 queries and a 512×256 input (height × width). Copy the selected `rf_seg/best.pt` here under this name. Training leaves this file unchanged. To reproduce earlier configurations, specify their checkpoints with `--weights` for crops or `--stage2-weights` for the demo.
- `pretrained/rf-detr-seg-nano.pt` is the [RF-DETR-Seg Nano COCO initializer](https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth) for `rf_seg`. The default model retains the backbone, the first two decoder layers and matching mask blocks, and the first 60 query embeddings. Use `--seg-depth 4` to train all four layers. Inference detects the depth from the checkpoint.
- `draft_perception_shared.pt` is the earlier shared-decoder RF-DETR Nano checkpoint with a dedicated water query. To reproduce it, train with `--models rf_shared`.
- `draft_perception.pt` and the previous Nano benchmark's `rf/best.pt` retain the original P4 water head. Inference detects the decoder variant from the checkpoint. Train with `--models rf` to reproduce that baseline.
- `pretrained/rf-detr-nano.pth` is the [Nano COCO initializer](https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth) for fine-tuning. It does not contain the two trained draft-scale heads.
- `faster-rcnn.pth` is the stage-one region locator. The legacy `draftformer.pth` checkpoint requires its matching DraftFormer configuration. See [GitHub Releases](https://github.com/zby-6703/ShipDraft/releases) for the earlier assets.
