# Local model checkpoints

Weights are excluded from Git. From the project root, pass paths to the CLI or store files here.

- `draft_perception_shared.pt` is the shared-decoder RF-DETR Nano checkpoint. Use a trained file such as `output/draft_perception/rf_shared/best.pt` directly or copy it here under this name.
- `draft_perception.pt` and the previous Nano benchmark's `rf/best.pt` retain the original P4 water head. Inference detects the decoder variant from the checkpoint. Train with `--models rf` to reproduce that baseline.
- `pretrained/rf-detr-nano.pth` is the [Nano COCO initializer](https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth) for fine-tuning. It does not contain the two trained draft-scale heads.
- `faster-rcnn.pth` is the stage-one region locator. The legacy `draftformer.pth` checkpoint requires its matching DraftFormer configuration. See [GitHub Releases](https://github.com/zby-6703/ShipDraft/releases) for the earlier assets.
