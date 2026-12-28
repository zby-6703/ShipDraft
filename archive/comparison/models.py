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
from utils.algorithms.structure_constrained_vessel_draft_depth_estimation import (
    StructureConstrainedVesselDraftDepthEstimation,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml"
LITERATURE = ("mtlvdr", "vddnet")
MODELS = (*LITERATURE, "sdrnet", "shipdraft", "draftformer")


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
    if name != "draftformer":
        raise ValueError(name)
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.projects.deeplab import add_deeplab_config
    from DraftFormer import add_draftformer_config
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_draftformer_config(cfg)
    cfg.merge_from_file(str(CONFIG))
    cfg.MODEL.WEIGHTS = ""
    cfg.MODEL.RESNETS.NORM = "BN"  # Frozen ImageNet statistics are unavailable from scratch.
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = len(CHAR_CLASSES)
    cfg.INPUT.FORMAT = "RGB"
    return build_model(cfg)


def draft_inputs(images, targets=None):
    from detectron2.structures import Boxes, Instances
    h, w = INPUT_HW
    batch = [dict(image=x * 255, height=h, width=w) for x in images]
    if targets is not None:
        for data, t in zip(batch, targets, strict=True):
            inst = Instances((h, w))
            labels = t["char_labels"]
            inst.gt_classes = torch.cat((labels, labels.new_tensor([len(CHAR_CLASSES)]))).to(images.device)
            boxes = box_convert(t["char_boxes"], "cxcywh", "xyxy") * torch.tensor([w, h, w, h])
            # The detector uses only boxes, and the water matcher uses only masks.
            water = t["mask"] > 0
            y, x = torch.where(water)
            bounds = torch.tensor([[x.min(), y.min(), x.max()+1, y.max()+1]])
            inst.gt_boxes = Boxes(torch.cat((boxes, bounds)).to(images.device))
            masks = torch.zeros((len(labels)+1, h, w), dtype=torch.bool, device=images.device)
            masks[-1].copy_(water)
            inst.gt_masks = masks
            data["instances"] = inst
    return batch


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
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(draft_inputs(images, targets))["total_loss"]


def structure_reader():
    reader = StructureConstrainedVesselDraftDepthEstimation(class_names=CHAR_CLASSES, water_class_id=1,
                                                            min_confidence=.1)
    # Match both numeric detectors' vocabulary without changing the meter grid.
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
    readings = []
    for out, geo in zip(net(draft_inputs(images)), geometries, strict=True):
        det = out["instances"].to("cpu")
        wet = out["sem_seg"][0].cpu().numpy()
        threshold = max(.1, wet.max() * .3) if wet.max() > 1 else .5
        readings.append(structured(reader, geo, det.pred_boxes.tensor.numpy(), det.pred_classes.numpy(),
                                   det.scores.numpy(), wet > threshold))
    return {"draftformer_structure": readings}
