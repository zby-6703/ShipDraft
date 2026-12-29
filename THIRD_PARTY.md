# Third-party components used by the lightweight comparison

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

`draft_bench/rf.py` uses the [RF-DETR](https://github.com/roboflow/rf-detr)
Python package and its Nano object detector. The package and pretrained
checkpoints are installed separately.
