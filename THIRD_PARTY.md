# Third-party components in the perception models

## RT-DETRv4

The HGNetv2 backbone, hybrid encoder, attention and decoder components in
`archive/shipdraft/{backbone,encoder,visual}.py` and the detection path in
`draft_bench/rt.py` adapt [RT-DETRv4](https://github.com/AIMIA-PKU/RT-DETRv4),
which builds on D-FINE and DEIM. The comparison uses rectangular feature maps,
character classifiers and a water head. It omits teacher distillation and
denoising during fine-tuning. See the [Apache 2.0 license](licenses/RT-DETRv4.txt).

- Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
- Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
- Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.

## RF-DETR

`draft_perception/backbone.py` and `draft_perception/decoder.py` adapt the
Nano backbone, projector, LW-DETR detector, transformer and deformable
attention in [RF-DETR](https://github.com/roboflow/rf-detr) 1.14.2.
The local PyTorch implementation uses one feature scale and one query group.
`draft_perception/segmentation.py` adapts the spatial and query projections
in RF-DETR's `models/heads/segmentation.py`. The default Seg Nano model
uses a rectangular input, 60 queries and nine classes for draft-scale
characters and water. The earlier detection variants with a dedicated
water query or a dense P4 water head remain available for comparison.
`draft_perception/weights.py` imports the Nano weights
from a local checkpoint. No RF-DETR installation is required.
See the [Apache 2.0 license](licenses/RF-DETR.txt).

- RF-DETR copyright (c) 2025 Roboflow. All Rights Reserved.
- DINOv2 adaptations copyright 2024 Meta Inc. and the HuggingFace Inc. team.
- LW-DETR copyright (c) 2024 Baidu. All Rights Reserved.
- ViTDet and DETR copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
- Conditional DETR copyright (c) 2021 Microsoft. All Rights Reserved.
- Deformable DETR copyright (c) 2020 SenseTime. All Rights Reserved.
