"""Generic COCO/ImageNet initialization for the five comparison networks."""
from pathlib import Path

import torch

from archive.shipdraft.runtime import sha256
from .models import LITERATURE, build

FILES = {
    "mtlvdr": ("yolox_s.pth",),
    "vddnet": ("resnet50-11ad3fa6.pth",),
    "sdrnet": ("hrnet_w18_small_imagenet.pt", "resnet18-f37072fd.pth"),
    "shipdraft": ("rtv4_hgnetv2_s_coco.pth",),
    "draftformer": ("resnet50-11ad3fa6.pth",),
}


def fingerprints(folder: Path, names):
    """Check every requested source before starting a potentially long sequence."""
    files = sorted({file for name in names for file in FILES[name]})
    missing = [file for file in files if not (folder / file).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing pretrained weights under {folder}: {missing}")
    return {file: sha256(folder / file) for file in files}


def load_visual(visual, source):
    """Transfer the RT-DETRv4-S shared layers, excluding task heads and query geometry."""
    prefixes = {"backbone": "backbone", "encoder": "encoder",
                "decoder_layers": "decoder.decoder.layers", "enc_output": "decoder.enc_output"}
    for name, prefix in prefixes.items():
        module = getattr(visual, name)
        # The source also has a training-only feature projector, absent from PointDraft.
        state = {key: source[f"{prefix}.{key}"] for key in module.state_dict()}
        module.load_state_dict(state, strict=True)
    return tuple("visual." + name + "." for name in prefixes)


def load_resnet50(backbone, state):
    """Map torchvision ResNet-50 into Detectron2's stem and residual blocks only."""
    from detectron2.modeling.backbone.resnet import BottleneckBlock

    targets = {"conv1": "stem.conv1", "bn1": "stem.conv1.norm"}
    parts = ["stem."]
    for i, expected in enumerate((3, 4, 6, 3), 1):
        stage = f"res{i+1}"
        blocks = [j for j, block in enumerate(getattr(backbone, stage)) if isinstance(block, BottleneckBlock)]
        if len(blocks) != expected:
            raise ValueError(f"{stage} does not match ResNet-50")
        for j, block in enumerate(blocks):
            src, dst = f"layer{i}.{j}", f"{stage}.{block}"
            parts.append(dst + ".")
            for k in (1, 2, 3):
                targets[f"{src}.conv{k}"] = f"{dst}.conv{k}"
                targets[f"{src}.bn{k}"] = f"{dst}.conv{k}.norm"
            if j == 0:
                targets[f"{src}.downsample.0"] = dst + ".shortcut"
                targets[f"{src}.downsample.1"] = dst + ".shortcut.norm"
    converted = {}
    for key, value in state.items():
        if key.startswith("fc."):
            continue
        module, field = key.rsplit(".", 1)
        converted[f"{targets[module]}.{field}"] = value
    expected_keys = {k for k in backbone.state_dict() if k.startswith(tuple(parts))}
    if set(converted) != expected_keys:
        raise ValueError(f"Incomplete ResNet-50 transfer: {sorted(set(converted) ^ expected_keys)}")
    backbone.load_state_dict(converted, strict=False)
    return tuple("backbone." + part for part in parts)


def initialized_model(name, folder, hashes):
    """Construct an independently initialized model and record the parameter coverage."""
    paths = [folder / file for file in FILES[name]]
    for path in paths:
        if sha256(path) != hashes[path.name]:
            raise ValueError(f"Initialization changed during the run: {path}")
    if name == "sdrnet":
        from archive.Comparison_Experiment_03.model import SDRNet
        net = SDRNet(vision_init=paths[0], ocr_init=paths[1])
        parts = ("stem.", "transition1.", "stage2.", "transition2.", "stage3.",
                 "transition3.", "stage4.", "text_encoder.")
    else:
        net = build(name)
        if name in LITERATURE:
            from archive._literature.model import initialize
            initialize(net, paths[0])
            parts = ("backbone.",)
            if name == "mtlvdr":
                parts += ("neck.",) + tuple(f"head.{n}." for n, _ in net.head.named_children() if n != "cls_preds")
        else:
            state = torch.load(paths[0], map_location="cpu", weights_only=True)
            if name == "shipdraft":
                parts = load_visual(net.visual, state["ema"]["module"])
            else:
                parts = load_resnet50(net.backbone, state)
    transferred = {k: p.numel() for k, p in net.named_parameters() if k.startswith(parts)}
    if not transferred:
        raise ValueError(f"No parameters were loaded for {name}")
    report = dict(model=name, files={p.name: hashes[p.name] for p in paths}, modules=list(parts),
                  transferred_params=sum(transferred.values()), total_params=sum(p.numel() for p in net.parameters()))
    return net, report
