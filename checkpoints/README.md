# Model checkpoints

Checkpoint binaries are intentionally excluded from the source repository. Download the published assets from the [GitHub Releases page](https://github.com/zby-6703/ShipDraft/releases), then place them in this directory with the following names:

- `draftformer.pth`: DraftFormer multi-task checkpoint.
- `faster-rcnn.pth`: Faster R-CNN region-localization checkpoint.

Optional MambaVision backbone weights should also be placed in this directory. Always verify that a checkpoint matches the configuration used for inference.
