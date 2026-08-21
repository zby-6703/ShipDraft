#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Faster R-CNN 特征图可视化脚本 —— 论文插图版

生成论文级可视化，展示 Faster R-CNN 模型推理过程中各阶段的特征图：
  Figure 1: Backbone (ResNet-50 + FPN) 多尺度特征图
            (原图 + res2/res3/res4/res5 + FPN p2/p3/p4/p5)
  Figure 2: RPN Proposals 可视化
            (原图 + Top-K proposals 叠加)
  Figure 3: Pipeline 全览
            (Backbone Features → RPN Proposals → 叠加图, 一图纵览)

使用示例：
    python shipdetr/utils/visualize_feature_maps.py \
        --config configs/faster_rcnn_ship_component.yaml \
        --weights output/faster_rcnn_ship_component/model_0039999.pth \
        --input mydata/sample/pl_460.jpg \
        --output-dir output/faster_rcnn_feature_visualization
"""

import argparse
import os
import sys
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─── 论文级 matplotlib 全局配置 ───────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 9,
    'figure.titlesize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.6,
    'lines.linewidth': 1.2,
    'lines.markersize': 4,
    'image.interpolation': 'bilinear',
})



from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data.detection_utils import read_image
from detectron2.structures import ImageList

# 注册数据集
from shipdetr.data.register_datasets import register_ship_component_dataset


# ═════════════════════════════════════════════════════════════════════════
#   工具函数
# ═════════════════════════════════════════════════════════════════════════

def setup_cfg(config_file: str, weights_path: str, device: str = "cuda"):
    """加载 Faster R-CNN 配置"""
    cfg = get_cfg()
    cfg.merge_from_file(config_file)
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.DEVICE = device
    cfg.freeze()
    return cfg


def preprocess_image(cfg, image_path: str):
    """
    预处理图像（与 detectron2 DefaultPredictor 保持一致）。

    Returns:
        image_tensor: 归一化后的图像张量 [1, 3, H, W]（经 size_divisibility pad）
        orig_img_bgr: 原始 BGR 图像
        resized_img_bgr: resize 后（pad前）的 BGR 图像
    """
    # Faster RCNN 配置用 RGB
    fmt = cfg.INPUT.FORMAT  # "RGB"
    img = read_image(image_path, format="BGR")
    orig_img_bgr = img.copy()

    h, w = img.shape[:2]
    min_size = cfg.INPUT.MIN_SIZE_TEST
    max_size = cfg.INPUT.MAX_SIZE_TEST

    # detectron2 的 ResizeShortestEdge 逻辑
    scale = min_size / min(h, w)
    if h * scale > max_size or w * scale > max_size:
        scale = max_size / max(h, w)
    new_h, new_w = int(h * scale + 0.5), int(w * scale + 0.5)
    resized = cv2.resize(img, (new_w, new_h))
    resized_img_bgr = resized.copy()

    # BGR → RGB（如 config 要求 RGB）
    if fmt == "RGB":
        resized = resized[:, :, ::-1]

    image_tensor = torch.as_tensor(resized.astype("float32").transpose(2, 0, 1))

    pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1)
    pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1)
    image_tensor = (image_tensor - pixel_mean) / pixel_std

    return image_tensor.unsqueeze(0), orig_img_bgr, resized_img_bgr


def _to_heatmap_rgb(feat_2d: np.ndarray, size_wh=None):
    """将 2D 特征图转为 RGB 热力图"""
    f = feat_2d.astype(np.float32).copy()
    f -= f.min()
    mx = f.max()
    if mx > 0:
        f /= mx
    u8 = (f * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    if size_wh is not None:
        bgr = cv2.resize(bgr, size_wh, interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _overlay(orig_bgr: np.ndarray, feat_2d: np.ndarray, alpha=0.45):
    """将特征热力图叠加到原图上，返回 RGB"""
    h, w = orig_bgr.shape[:2]
    f = feat_2d.astype(np.float32).copy()
    f -= f.min()
    mx = f.max()
    if mx > 0:
        f /= mx
    u8 = cv2.resize((f * 255).astype(np.uint8), (w, h))
    hm = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(orig_bgr, 1 - alpha, hm, alpha, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)




def _draw_proposals_on_image(img_bgr, proposals, topk=50, linewidth=1):
    """
    在图像上绘制 RPN proposals（按 objectness 分数着色）。

    Args:
        img_bgr: BGR 原图
        proposals: detectron2 Instances（含 proposal_boxes, objectness_logits）
        topk: 绘制的最大 proposal 数
        linewidth: 边框线宽

    Returns:
        canvas_rgb: 绘制后的 RGB 图像
    """
    canvas = img_bgr.copy()
    boxes = proposals.proposal_boxes.tensor.cpu().numpy()
    scores = proposals.objectness_logits.cpu().numpy()

    # 取 Top-K（已按分数排序）
    k = min(topk, len(scores))
    boxes = boxes[:k]
    scores = scores[:k]

    # 将 logits 转为 0-1 范围用于着色
    if len(scores) > 0:
        s_min, s_max = scores.min(), scores.max()
        if s_max > s_min:
            scores_norm = (scores - s_min) / (s_max - s_min)
        else:
            scores_norm = np.ones_like(scores)
    else:
        scores_norm = np.array([])

    cmap = plt.get_cmap('hot')
    for i in range(k):
        x1, y1, x2, y2 = boxes[i].astype(int)
        c = cmap(scores_norm[i])
        color_bgr = (int(c[2] * 255), int(c[1] * 255), int(c[0] * 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, linewidth)

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


# ═════════════════════════════════════════════════════════════════════════
#   Figure 1: Backbone Feature Maps (ResNet + FPN)
# ═════════════════════════════════════════════════════════════════════════

def fig_backbone(backbone_feats, fpn_feats, orig_img_bgr, save_dir):
    """
    2 行布局：
      Row 1: 原图 | res2 | res3 | res4 | res5     (ResNet 特征)
      Row 2: (空) | p2   | p3   | p4   | p5       (FPN 特征)
    """
    os.makedirs(save_dir, exist_ok=True)

    res_names = ["res2", "res3", "res4", "res5"]
    fpn_names = ["p2", "p3", "p4", "p5"]

    fig = plt.figure(figsize=(18, 7.5))
    gs = gridspec.GridSpec(2, 5, figure=fig, hspace=0.12, wspace=0.08)

    # ── Row 1: Original + ResNet stages ──
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB))
    ax0.set_title("Input Image", fontsize=10, fontweight='bold')
    ax0.axis('off')

    for col, name in enumerate(res_names, start=1):
        feat = backbone_feats[name][0].cpu().numpy()  # (C, H, W)
        mean_feat = feat.mean(axis=0)
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(_overlay(orig_img_bgr, mean_feat))
        ax.set_title(f"{name}  ({feat.shape[0]}×{feat.shape[1]}×{feat.shape[2]})",
                     fontsize=9)
        ax.axis('off')

    # ── Row 2: FPN levels ──
    # 左侧留一个空格对齐
    ax_empty = fig.add_subplot(gs[1, 0])
    ax_empty.axis('off')

    for col, name in enumerate(fpn_names, start=1):
        feat = fpn_feats[name][0].cpu().numpy()
        mean_feat = feat.mean(axis=0)
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(_overlay(orig_img_bgr, mean_feat))
        ax.set_title(f"{name}  ({feat.shape[0]}×{feat.shape[1]}×{feat.shape[2]})",
                     fontsize=9)
        ax.axis('off')

    fig.suptitle("Figure 1  Backbone Feature Maps: ResNet-50 (top) + FPN (bottom)",
                 fontsize=13, fontweight='bold', y=0.98)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(save_dir, f"fig1_backbone_features.{ext}"))
    plt.close(fig)
    print("  [Fig 1] Backbone (ResNet + FPN) -> fig1_backbone_features.png/pdf")


# ═════════════════════════════════════════════════════════════════════════
#   Figure 2: RPN Proposals
# ═════════════════════════════════════════════════════════════════════════

def fig_rpn_proposals(proposals, orig_img_bgr, save_dir):
    """
    1 行 3 列：
      (a) 原图  (b) Top-50 Proposals  (c) Top-200 Proposals
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (a) 原图
    axes[0].imshow(cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input Image", fontsize=10, fontweight='bold')
    axes[0].axis('off')

    # (b) Top-50
    vis_50 = _draw_proposals_on_image(orig_img_bgr, proposals, topk=50, linewidth=2)
    axes[1].imshow(vis_50)
    axes[1].set_title("Top-50 RPN Proposals", fontsize=10, fontweight='bold')
    axes[1].axis('off')

    # (c) Top-200
    vis_200 = _draw_proposals_on_image(orig_img_bgr, proposals, topk=200, linewidth=1)
    axes[2].imshow(vis_200)
    axes[2].set_title("Top-200 RPN Proposals", fontsize=10, fontweight='bold')
    axes[2].axis('off')

    fig.suptitle("Figure 2  Region Proposal Network (RPN) Proposals",
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(save_dir, f"fig2_rpn_proposals.{ext}"))
    plt.close(fig)
    print("  [Fig 2] RPN Proposals -> fig2_rpn_proposals.png/pdf")


# ═════════════════════════════════════════════════════════════════════════
#   Figure 3: Pipeline Overview (Backbone + RPN + Overlay 一图纵览)
# ═════════════════════════════════════════════════════════════════════════

def fig_pipeline(backbone_feats, fpn_feats, proposals, orig_img_bgr, save_dir):
    """
    3 行布局：
      Row 1: 原图 | res3 特征叠加 | res5 特征叠加
      Row 2: p2 特征叠加 | p4 特征叠加 | p5 特征叠加
      Row 3: Top-50 Proposals | Top-50 Proposals叠加p3特征 | Top-50 Proposals叠加p5特征
    """
    os.makedirs(save_dir, exist_ok=True)

    fig = plt.figure(figsize=(16, 14))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.15, wspace=0.08)

    orig_rgb = cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB)
    oh, ow = orig_img_bgr.shape[:2]

    def _mean(feat_dict, key):
        return feat_dict[key][0].cpu().numpy().mean(axis=0)

    # ── Row 1: 原图 + ResNet 代表性特征 ──
    panels_r1 = [
        ("Input Image", orig_rgb),
        ("res3 Feature", _overlay(orig_img_bgr, _mean(backbone_feats, "res3"))),
        ("res5 Feature", _overlay(orig_img_bgr, _mean(backbone_feats, "res5"))),
    ]
    for col, (title, img_data) in enumerate(panels_r1):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(img_data)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.axis('off')

    # ── Row 2: FPN 代表性特征 ──
    panels_r2 = [
        ("FPN p2 Feature", _overlay(orig_img_bgr, _mean(fpn_feats, "p2"))),
        ("FPN p4 Feature", _overlay(orig_img_bgr, _mean(fpn_feats, "p4"))),
        ("FPN p5 Feature", _overlay(orig_img_bgr, _mean(fpn_feats, "p5"))),
    ]
    for col, (title, img_data) in enumerate(panels_r2):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(img_data)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.axis('off')

    # ── Row 3: RPN Proposals 及与 FPN 特征叠加 ──
    # (g) 纯 proposals
    vis_prop = _draw_proposals_on_image(orig_img_bgr, proposals, topk=50, linewidth=2)
    ax_g = fig.add_subplot(gs[2, 0])
    ax_g.imshow(vis_prop)
    ax_g.set_title("Top-50 RPN Proposals", fontsize=10, fontweight='bold')
    ax_g.axis('off')

    # (h) proposals 叠加 p3 特征
    p3_feat = _mean(fpn_feats, "p3")
    ovl_p3 = _overlay(orig_img_bgr, p3_feat, alpha=0.35)
    # 在叠加特征图上再画 proposals
    ovl_p3_bgr = cv2.cvtColor((ovl_p3).astype(np.uint8), cv2.COLOR_RGB2BGR)
    vis_p3_prop = _draw_proposals_on_image(ovl_p3_bgr, proposals, topk=50, linewidth=2)
    ax_h = fig.add_subplot(gs[2, 1])
    ax_h.imshow(vis_p3_prop)
    ax_h.set_title("Proposals + FPN p3", fontsize=10, fontweight='bold')
    ax_h.axis('off')

    # (i) proposals 叠加 p5 特征
    p5_feat = _mean(fpn_feats, "p5")
    ovl_p5 = _overlay(orig_img_bgr, p5_feat, alpha=0.35)
    ovl_p5_bgr = cv2.cvtColor((ovl_p5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    vis_p5_prop = _draw_proposals_on_image(ovl_p5_bgr, proposals, topk=50, linewidth=2)
    ax_i = fig.add_subplot(gs[2, 2])
    ax_i.imshow(vis_p5_prop)
    ax_i.set_title("Proposals + FPN p5", fontsize=10, fontweight='bold')
    ax_i.axis('off')

    fig.suptitle("Figure 3  Faster R-CNN Pipeline: Backbone → FPN → RPN Proposals",
                 fontsize=13, fontweight='bold', y=0.98)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(save_dir, f"fig3_pipeline_overview.{ext}"))
    plt.close(fig)
    print("  [Fig 3] Pipeline Overview -> fig3_pipeline_overview.png/pdf")


# ═════════════════════════════════════════════════════════════════════════
#   主函数
# ═════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_visualization(config_file, weights_path, image_path, output_dir, data_root, device="cuda"):
    print("=" * 60)
    print("Faster R-CNN 特征图可视化 (论文版)")
    print("=" * 60)

    # 1. 注册数据集 & 加载配置
    print(f"\n[1/5] 注册数据集 & 加载配置: {config_file}")
    register_ship_component_dataset(data_root)
    cfg = setup_cfg(config_file, weights_path, device)

    # 2. 构建模型
    print(f"[2/5] 构建模型并加载权重: {weights_path}")
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()

    # 3. 预处理图像
    print(f"[3/5] 预处理图像: {image_path}")
    image_tensor, orig_img_bgr, resized_img_bgr = preprocess_image(cfg, image_path)
    image_tensor = image_tensor.to(device)

    # 使用 ImageList（处理 size_divisibility padding）
    images = ImageList.from_tensors([image_tensor[0]], model.backbone.size_divisibility)

    # 4. 前向推理提取特征
    print(f"[4/5] 前向推理提取特征...\n")

    # === Backbone + FPN ===
    # detectron2 FPN backbone 输出结构：只有 p2-p6 (FPN 级别)
    # ResNet 中间特征需要从 bottom_up 子网络单独提取
    all_features = model.backbone(images.tensor)
    fpn_feats = {k: v for k, v in all_features.items() if k.startswith("p")}

    # 从 ResNet bottom-up 网络单独提取特征（用于可视化）
    bottom_up = model.backbone.bottom_up
    backbone_feats = bottom_up(images.tensor)

    print("  Backbone (ResNet-50) 特征:")
    for k in sorted(backbone_feats.keys()):
        print(f"    {k}: {backbone_feats[k].shape}")
    print("  FPN 特征:")
    for k in sorted(fpn_feats.keys()):
        print(f"    {k}: {fpn_feats[k].shape}")

    # === RPN Proposals ===
    proposals, _ = model.proposal_generator(images, all_features, None)
    proposals = proposals[0]  # 取 batch 中第一张
    num_proposals = len(proposals)
    print(f"\n  RPN Proposals: {num_proposals} 个")
    print(f"    proposal_boxes shape: {proposals.proposal_boxes.tensor.shape}")
    print(f"    objectness_logits shape: {proposals.objectness_logits.shape}")
    top5_scores = proposals.objectness_logits[:5].cpu().numpy()
    print(f"    Top-5 objectness logits: {top5_scores}")

    # proposals 的坐标是在 resized_img 的尺度上
    # 为了叠加到原图上需要缩放坐标
    rh, rw = resized_img_bgr.shape[:2]
    oh, ow = orig_img_bgr.shape[:2]
    scale_x = ow / rw
    scale_y = oh / rh
    proposals.proposal_boxes.tensor[:, 0::2] *= scale_x
    proposals.proposal_boxes.tensor[:, 1::2] *= scale_y

    # 5. 生成可视化
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'=' * 40}")
    print(f"[5/5] 生成可视化 -> {output_dir}")
    print(f"{'=' * 40}\n")

    cv2.imwrite(os.path.join(output_dir, "original_image.png"), orig_img_bgr)

    # 过滤掉 p6（FPN 额外层，不在主要可视化中）
    fpn_main = {k: v for k, v in fpn_feats.items() if k in ('p2', 'p3', 'p4', 'p5')}
    fig_backbone(backbone_feats, fpn_main, orig_img_bgr, output_dir)
    fig_rpn_proposals(proposals, orig_img_bgr, output_dir)
    fig_pipeline(backbone_feats, fpn_main, proposals, orig_img_bgr, output_dir)

    print(f"\n{'=' * 60}")
    print(f"✅ 可视化完成！结果保存在: {output_dir}")
    print(f"{'=' * 60}")
    print(f"\n输出文件:")
    print(f"  {output_dir}/")
    print(f"    ├── original_image.png")
    print(f"    ├── fig1_backbone_features.png/pdf   (Backbone ResNet+FPN 特征图)")
    print(f"    ├── fig2_rpn_proposals.png/pdf        (RPN Proposals 可视化)")
    print(f"    └── fig3_pipeline_overview.png/pdf    (Pipeline 全览)")


def parse_args():
    parser = argparse.ArgumentParser(description="Faster R-CNN 特征图可视化 (论文版)")
    parser.add_argument("--config", type=str, required=True, help="模型配置文件路径")
    parser.add_argument("--weights", type=str, required=True, help="模型权重路径")
    parser.add_argument("--data-dir", type=str, required=True, help="数据集根目录")
    parser.add_argument("--input", type=str, required=True, help="输入图片路径")
    parser.add_argument("--output-dir", type=str,
                        default="./output/faster_rcnn_feature_visualization",
                        help="可视化结果输出目录")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_visualization(
        config_file=args.config,
        weights_path=args.weights,
        image_path=args.input,
        output_dir=args.output_dir,
        data_root=args.data_dir,
        device=args.device,
    )
