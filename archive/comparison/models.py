"""Model-specific objectives and readers. Inference receives only RGB and resize metadata."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torchvision.ops import box_convert

import archive
from archive.shipdraft.geometry import CHAR_CLASSES, INPUT_HW, inverse_points
from archive.shipdraft.losses import TrainingLoss
from archive.shipdraft.model import PointDraft
from archive.reading_v7.algorithm import StructureConstrainedVesselDraftDepthEstimation

ROOT = Path(__file__).resolve().parents[2]
LITERATURE = ("mtlvdr", "vddnet")
MODELS = (*LITERATURE, "sdrnet", "shipdraft")


def reference_modules(source):
    """Use only the missing common modules from a local checkout, local models take precedence."""
    path = source.resolve()
    for module in ("archive/common.py", "archive/_literature/model.py", "archive/_literature/readout.py",
                   "shipdraft-e2e/__init__.py"):
        if not (path / module).is_file():
            raise FileNotFoundError(f"Missing reference dependency: {path / module}")
    sys.path.append(str(path))
    archive.__path__.append(str(path / "archive"))
    from archive._literature import model, geometry
    from archive.common import core
    if tuple(geometry.CHAR_CLASSES) != CHAR_CLASSES or core.IMAGE_HW != INPUT_HW:
        raise ValueError("Reference label order or canvas mismatch")
    # The archived detection objective and decoder both read this module constant.
    model.INPUT_HW = INPUT_HW


def build(name):
    if name in LITERATURE:
        from archive.Comparison_Experiment_01.model import MTLVDR
        from archive.Comparison_Experiment_02.model import VDDNet
        net = MTLVDR() if name == "mtlvdr" else VDDNet()
        return net.to(memory_format=torch.channels_last)
    if name == "sdrnet":
        from archive.Comparison_Experiment_03.model import SDRNet
        return SDRNet()
    if name == "shipdraft":
        net = PointDraft()
        # The default training entry normally restores an initialized detector.
        for head in (net.visual.enc_char_score, net.visual.point_head.classifier):
            torch.nn.init.constant_(head.bias, -4.59512)
        return net
    raise ValueError(name)


def class_weights(name, dataset, device):
    counts = torch.bincount(torch.cat([t[1] for t in dataset.targets]), minlength=len(CHAR_CLASSES)).float()
    if name == "vddnet":
        inverse = counts.clamp_min(1).reciprocal()
        return (inverse * counts.sum() / (inverse * counts).sum()).to(device)
    return torch.ones_like(counts, device=device)


def train_loss(name, net, phase, images, targets, samples, weights):
    if name in LITERATURE:
        from archive._literature.model import objective
        masks = torch.stack([t["mask"] for t in targets]).to(images.device)
        boxes = pad_sequence([t["char_boxes"] for t in targets], batch_first=True).to(images.device)
        labels = pad_sequence([t["char_labels"] for t in targets], batch_first=True, padding_value=-1).to(images.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = net(images)
        return objective(net, raw, masks, boxes, labels, weights)[0]
    if name == "sdrnet":
        from archive.Comparison_Experiment_03.model import geometry_batch, keypoint_loss
        from archive.Comparison_Experiment_03.study import visual_step
        if phase == "keypoints":
            return keypoint_loss(net.heatmaps(net.shared(images)), targets)
        if phase == "mask_and_ocr":
            return visual_step(net, images, targets)
        distances, readings = geometry_batch(targets)
        if not readings:
            return None
        residual = net.residual(images.new_tensor(distances)).flatten()
        return F.smooth_l1_loss(residual, images.new_tensor(readings), beta=.1)
    if name == "shipdraft":
        output, details = net(images, [t["geometry"] for t in targets], return_training=True)
        return TrainingLoss("v5")(net, output, details, targets, samples)[0]
    raise ValueError(name)


def structure_reader():
    reader = StructureConstrainedVesselDraftDepthEstimation(class_names=CHAR_CLASSES, water_class_id=1,
                                                            min_confidence=.1)
    # Match the numeric detector vocabulary without changing the meter grid.
    for row in reader.matcher.template.sequence:
        if row["dec_char"] == "M":
            row["dec_char"] = "0"
    return reader


def structured(reader, geo, boxes, labels, scores, mask):
    h, w = geo["image_hw"]
    left, top = geo["offset_xy"]
    rh, rw = geo["resized_hw"]
    oh, ow = geo["original_hw"]
    original = inverse_points(boxes.reshape(-1, 2) / [w, h], geo).reshape(-1, 4)
    original = np.clip(original, 0, [ow, oh, ow, oh])
    keep = (original[:, 2:] > original[:, :2]).all(1) & (scores > .1)
    water = cv2.resize(mask[top:top+rh, left:left+rw].astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST)
    result = reader.estimate_with_details(original[keep], labels[keep], scores[keep], water)
    if result.debug_info.get("waterline_y_raw", result.waterline_y) < 0:
        return None, "no_water_at_scale"
    return result.depth, "ok" if result.depth is not None else result.debug_info.get("msg", "no_depth")


@torch.inference_mode()
def predict(name, net, images, geometries, reader):
    if name in LITERATURE:
        from archive._literature import cli
        select = cli.qu_correct if name == "mtlvdr" else cli.wang_graph
        levels, masks = net(images)
        readings = []
        for (boxes, labels, scores), mask, geo in zip(cli.boxes_for(net.arm, levels), masks.cpu().numpy(),
                                                     geometries, strict=True):
            chain = cli.mask_boundary(mask, geo)
            reading, _, _ = cli.read(net.arm, cli.original_boxes(boxes, geo), labels.numpy(), scores.numpy(),
                                     chain, select, gap=0.)
            readings.append((reading[0], reading[2]))
        return {name: readings}
    if name == "sdrnet":
        rows = net.read(images, [g["valid_region_xyxy"] for g in geometries])[0]
        return {name: [(r["draft_m"], r["status"]) for r in rows]}
    if name == "shipdraft":
        output, details = net(images, geometries, return_training=True)
        raw = details["raw"]
        scores, labels = raw["char_logits"].sigmoid().max(-1)
        h, w = INPUT_HW
        boxes = box_convert(raw["char_boxes"], "cxcywh", "xyxy").cpu().numpy() * [w, h, w, h]
        masks = (raw["mask_logits"] > 0).cpu().numpy()
        batch = zip(geometries, boxes, labels.cpu().numpy(), scores.cpu().numpy(), masks, strict=True)
        return {name: [(v, "ok") for v in output["draft_m"].tolist()],
                "shipdraft_structure": [structured(reader, *entry) for entry in batch]}
    raise ValueError(name)
