# Local model checkpoints

Weights are excluded from Git. From the project root, pass paths to the CLI or store files here.

- `draft_perception.pt` is the current RF-DETR Nano dual-task checkpoint. Use a local trained file such as `output/draft_perception/rf/best.pt` directly or copy it here under this name. The previous Nano benchmark's `rf/best.pt` also loads directly.
- `pretrained/rf-detr-nano.pth` is the [Nano COCO initializer](https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth) for fine-tuning. It does not contain the two trained draft-scale heads.
- `faster-rcnn.pth` is the stage-one region locator. The legacy `draftformer.pth` checkpoint requires its matching DraftFormer configuration. See [GitHub Releases](https://github.com/zby-6703/ShipDraft/releases) for the earlier assets.
