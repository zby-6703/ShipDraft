#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DraftFormer 特征图可视化脚本 —— 论文插图版

生成论文级可视化，展示模型推理过程中各阶段的特征图：
  Figure 1: Backbone 多尺度特征图 (原图 + res2/res3/res4/res5)
  Figure 2: Pixel Decoder 特征图 (Pixel Map + P3/P4/P5 多尺度特征)
  Figure 3: Transformer Decoder 输出 (检测 Query + 分割 Query 统一展示)
  Figure 4: 模型推理流水线全览 (Backbone → Pixel Decoder → Decoder 一图纵览)

使用示例：
    python tools/visualize_feature_maps.py \
        --config configs/ablation/DraftFormer_hybridbackbone_v2_m35+HybridEncoderPixelDecoder.yaml \
        --weights output/ablation/DraftFormer_hybridbackbone_v2/model_0017999.pth \
        --input mydata/sample/waterlineArea/images/test/pl_460_0.jpg \
        --output-dir output/feature_visualization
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
from pathlib import Path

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
from detectron2.projects.deeplab import add_deeplab_config

from DraftFormer import add_draftformer_config
from DraftFormer.data.datasets.register_ship_dataset import register_ship_dataset
from DraftFormer.data.minimal_dataset_mapper import ResizeWithPadding


# ═════════════════════════════════════════════════════════════════════════
#   工具函数
# ═════════════════════════════════════════════════════════════════════════

def setup_cfg(config_file: str, weights_path: str, device: str = "cuda"):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_draftformer_config(cfg)
    cfg.merge_from_file(config_file)
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.DEVICE = device
    cfg.MODEL.DraftFormer.TEST.INSTANCE_ON = True
    cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON = True
    cfg.freeze()
    return cfg


def preprocess_image(cfg, image_path: str):
    img = read_image(image_path, format="BGR")
    orig_img = img.copy()

    min_size_train = cfg.INPUT.MIN_SIZE_TRAIN
    max_size_test = cfg.INPUT.MAX_SIZE_TEST

    if isinstance(min_size_train, (list, tuple)) and len(min_size_train) == 2:
        if min_size_train[0] != min_size_train[1]:
            target_w, target_h = min_size_train
        else:
            target_w = target_h = min_size_train[0]
    else:
        target_w = target_h = max_size_test

    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)

    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    pad_right = target_w - new_w - pad_left
    pad_bottom = target_h - new_h - pad_top

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

    image_tensor = torch.as_tensor(padded.astype("float32").transpose(2, 0, 1))
    pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1)
    pixel_std  = torch.Tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1)
    image_tensor = (image_tensor - pixel_mean) / pixel_std
    return image_tensor.unsqueeze(0), orig_img


def _safe_sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定的 sigmoid"""
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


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


def _save_overlay_bgr(orig_bgr, feat_2d, path, alpha=0.45):
    """保存叠加图（BGR 直接写文件）"""
    h, w = orig_bgr.shape[:2]
    f = feat_2d.astype(np.float32).copy()
    f -= f.min()
    mx = f.max()
    if mx > 0:
        f /= mx
    u8 = cv2.resize((f * 255).astype(np.uint8), (w, h))
    hm = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(orig_bgr, 1 - alpha, hm, alpha, 0)
    cv2.imwrite(path, blended)




# ═════════════════════════════════════════════════════════════════════════
#   Figure 1 — Backbone Feature Maps
# ═════════════════════════════════════════════════════════════════════════

def visualize_backbone_features(features: dict, orig_img: np.ndarray, output_dir: str):
    save_dir = os.path.join(output_dir, "backbone_features")
    os.makedirs(save_dir, exist_ok=True)
    orig_h, orig_w = orig_img.shape[:2]

    stages = ["res2", "res3", "res4", "res5"]
    stride_map = {"res2": 4, "res3": 8, "res4": 16, "res5": 32}

    # ── 论文主图: 1 行 5 列 ───────────────────────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.0))
    fig.subplots_adjust(wspace=0.05)

    axes[0].imshow(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input Image", fontweight='bold')
    axes[0].axis('off')

    for i, name in enumerate(stages):
        feat = features[name][0].cpu().numpy()  # (C, H, W)
        mean_feat = feat.mean(axis=0)
        C = feat.shape[0]
        s = stride_map[name]

        axes[i+1].imshow(_overlay(orig_img, mean_feat, alpha=0.50))
        axes[i+1].set_title(f"{name} (1/{s}, {C}ch)", fontweight='bold', fontsize=10)
        axes[i+1].axis('off')

        _save_overlay_bgr(orig_img, mean_feat,
                          os.path.join(save_dir, f"{name}_overlay.png"))

    plt.savefig(os.path.join(save_dir, "fig_backbone.png"))
    plt.savefig(os.path.join(save_dir, "fig_backbone.pdf"))
    plt.close()
    print(f"  [Fig 1] Backbone -> fig_backbone.pdf")

    # ── 补充: Top-6 通道 ─────────────────────────────────────────────
    for name in stages:
        feat = features[name][0].cpu().numpy()
        C = feat.shape[0]
        resp = feat.reshape(C, -1).mean(axis=1)
        topk = min(6, C)
        top_idx = np.argsort(resp)[::-1][:topk]

        fig_ch, axes_ch = plt.subplots(1, topk, figsize=(topk * 2.2, 2.2))
        for j, ch in enumerate(top_idx):
            axes_ch[j].imshow(feat[ch], cmap='jet', aspect='auto')
            axes_ch[j].set_title(f"ch {ch}", fontsize=8)
            axes_ch[j].axis('off')
        fig_ch.suptitle(f"{name} Top-{topk} channels", fontsize=10, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{name}_top{topk}_channels.png"))
        plt.close()


# ═════════════════════════════════════════════════════════════════════════
#   Figure 2 — Pixel Decoder Feature Maps
# ═════════════════════════════════════════════════════════════════════════

def visualize_pixel_decoder_features(mask_features: torch.Tensor,
                                      multi_scale_features: list,
                                      orig_img: np.ndarray,
                                      output_dir: str):
    save_dir = os.path.join(output_dir, "pixel_decoder_features")
    os.makedirs(save_dir, exist_ok=True)
    orig_h, orig_w = orig_img.shape[:2]

    mf = mask_features[0].cpu().numpy()    # (C, H, W)
    mean_mf = mf.mean(axis=0)
    norm_mf = np.linalg.norm(mf, axis=0)

    scale_names   = ["P3", "P4", "P5"]
    stride_labels = [8, 16, 32]

    # ── 论文主图: 2 行 3 列 ───────────────────────────────────────────
    fig = plt.figure(figsize=(10, 6.8))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.16, wspace=0.06)

    # 上排
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
    ax0.set_title("Input Image", fontweight='bold')
    ax0.axis('off')

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(_overlay(orig_img, mean_mf, 0.50))
    ax1.set_title("Pixel Map (mean)", fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(_overlay(orig_img, norm_mf, 0.50))
    ax2.set_title("Pixel Map (L2-norm)", fontweight='bold')
    ax2.axis('off')

    # 下排: P3, P4, P5
    for idx in range(3):
        feat = multi_scale_features[idx][0].cpu().numpy()
        mean_feat = feat.mean(axis=0)
        C = feat.shape[0]
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(_overlay(orig_img, mean_feat, 0.50))
        ax.set_title(f"{scale_names[idx]} (1/{stride_labels[idx]}, {C}ch)", fontweight='bold')
        ax.axis('off')

        _save_overlay_bgr(orig_img, mean_feat,
                          os.path.join(save_dir, f"{scale_names[idx]}_overlay.png"))

    plt.savefig(os.path.join(save_dir, "fig_pixel_decoder.png"))
    plt.savefig(os.path.join(save_dir, "fig_pixel_decoder.pdf"))
    plt.close()
    print(f"  [Fig 2] Pixel Decoder -> fig_pixel_decoder.pdf")

    _save_overlay_bgr(orig_img, mean_mf,
                      os.path.join(save_dir, "pixel_map_mean_overlay.png"))
    _save_overlay_bgr(orig_img, norm_mf,
                      os.path.join(save_dir, "pixel_map_norm_overlay.png"))


# ═════════════════════════════════════════════════════════════════════════
#   Figure 3 — Transformer Decoder (Det + Seg 统一展示)
# ═════════════════════════════════════════════════════════════════════════

def visualize_transformer_decoder_features(decoder_outputs: dict,
                                            orig_img: np.ndarray,
                                            num_detection_queries: int,
                                            output_dir: str):
    save_dir = os.path.join(output_dir, "transformer_decoder_features")
    os.makedirs(save_dir, exist_ok=True)
    orig_h, orig_w = orig_img.shape[:2]
    orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)

    hidden      = decoder_outputs["decoder_hidden_states"][0].cpu().numpy()  # (Q, D)
    pred_logits = decoder_outputs["pred_logits"][0].cpu()
    pred_masks  = decoder_outputs["pred_masks"][0].cpu()
    pred_boxes  = decoder_outputs["pred_boxes"][0].cpu()
    aux_outputs = decoder_outputs.get("aux_outputs", [])

    Q = hidden.shape[0]
    k_det = min(num_detection_queries, Q)
    k_seg = Q - k_det

    det_scores = pred_logits[:k_det].sigmoid().max(dim=-1).values.numpy()
    seg_scores = pred_logits[k_det:].sigmoid().max(dim=-1).values.numpy() if k_seg > 0 else np.array([])

    # ── 论文主图: 2×3 ────────────────────────────────────────────────
    # 上排:  (a) 原图   (b) Det BBox   (c) Det 置信度分布
    # 下排:  (d) Seg Top-N mask  (e) Seg 聚合  (f) 隐状态热力图
    fig = plt.figure(figsize=(12, 7.8))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.22, wspace=0.12)

    # ──── (a) Input ────
    ax_in = fig.add_subplot(gs[0, 0])
    ax_in.imshow(orig_rgb)
    ax_in.set_title("Input Image", fontweight='bold')
    ax_in.axis('off')

    # ──── (b) Detection Queries Top BBox ────
    ax_det = fig.add_subplot(gs[0, 1])
    canvas = orig_img.copy()
    topk_det = min(20, k_det)
    top_det_idx = np.argsort(det_scores)[::-1][:topk_det]
    cmap_det = plt.get_cmap("autumn")
    for qi in top_det_idx:
        s = det_scores[qi]
        if s < 0.05:
            continue
        cx, cy, wb, hb = pred_boxes[qi].numpy()
        x1, y1 = max(0, int((cx - wb/2) * orig_w)), max(0, int((cy - hb/2) * orig_h))
        x2, y2 = min(orig_w, int((cx + wb/2) * orig_w)), min(orig_h, int((cy + hb/2) * orig_h))
        rgba = cmap_det(s)
        color = (int(rgba[2]*255), int(rgba[1]*255), int(rgba[0]*255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(1, int(s * 3)))
        cv2.putText(canvas, f"{s:.2f}", (x1, max(12, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, color, 1, cv2.LINE_AA)
    ax_det.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ax_det.set_title(f"Detection Queries ({k_det}Q)", fontweight='bold')
    ax_det.axis('off')
    cv2.imwrite(os.path.join(save_dir, "det_bbox_overlay.png"), canvas)

    # ──── (c) Det 置信度分布 ────
    ax_hist = fig.add_subplot(gs[0, 2])
    ax_hist.hist(det_scores, bins=np.linspace(0, 1, 30),
                 color='#e74c3c', alpha=0.85, edgecolor='white', linewidth=0.4)
    ax_hist.set_xlabel("Max sigmoid score")
    ax_hist.set_ylabel("Count")
    ax_hist.set_title("Det. Score Distribution", fontweight='bold')
    ax_hist.axvline(x=0.3, color='#555', linestyle='--', linewidth=0.7, label='thr=0.3')
    ax_hist.legend(fontsize=7, loc='upper right')

    # ──── (d) Seg Top-N Masks ────
    ax_seg = fig.add_subplot(gs[1, 0])
    if k_seg > 0:
        topk_seg = min(4, k_seg)
        top_seg_idx = np.argsort(seg_scores)[::-1][:topk_seg]
        blend = orig_img.copy().astype(np.float32)
        seg_colors = [(255, 60, 60), (60, 220, 60), (60, 60, 255), (255, 200, 60)]
        for ci, si in enumerate(top_seg_idx):
            mask_hw = pred_masks[k_det + si].numpy()
            mask_sig = _safe_sigmoid(mask_hw)
            mask_r = cv2.resize(mask_sig, (orig_w, orig_h))
            mask_bin = (mask_r > 0.5).astype(np.float32)
            color = np.array(seg_colors[ci % len(seg_colors)], dtype=np.float32)
            blend = blend * (1 - mask_bin[:, :, None] * 0.35) + mask_bin[:, :, None] * 0.35 * color
        blend = np.clip(blend, 0, 255).astype(np.uint8)
        ax_seg.imshow(cv2.cvtColor(blend, cv2.COLOR_BGR2RGB))
        ax_seg.set_title(f"Seg. Queries Top-{topk_seg} Masks", fontweight='bold')
    else:
        ax_seg.imshow(orig_rgb)
        ax_seg.set_title("No Seg. Queries", fontweight='bold')
    ax_seg.axis('off')

    # ──── (e) Seg 聚合激活图 ────
    ax_agg = fig.add_subplot(gs[1, 1])
    if k_seg > 0:
        seg_masks_np = pred_masks[k_det:].numpy()
        seg_sig = _safe_sigmoid(seg_masks_np)
        weights = seg_scores / (seg_scores.sum() + 1e-8)
        agg = (seg_sig * weights[:, None, None]).sum(axis=0)
        agg_overlay = _overlay(orig_img, agg, 0.50)
        ax_agg.imshow(agg_overlay)
        ax_agg.set_title(f"Seg. Aggregated ({k_seg}Q)", fontweight='bold')
        _save_overlay_bgr(orig_img, agg, os.path.join(save_dir, "seg_aggregated_overlay.png"))
    else:
        ax_agg.imshow(orig_rgb)
    ax_agg.axis('off')

    # ──── (f) Query 隐状态热力图 ────
    ax_h = fig.add_subplot(gs[1, 2])
    im_h = ax_h.imshow(hidden, cmap='RdBu_r', aspect='auto', interpolation='nearest')
    if k_det < Q:
        ax_h.axhline(y=k_det - 0.5, color='#f1c40f', linewidth=1.0, linestyle='--')
        ax_h.text(hidden.shape[1] * 0.97, k_det + 1.5, 'seg →', fontsize=7,
                  ha='right', color='#f1c40f', fontweight='bold')
        ax_h.text(hidden.shape[1] * 0.97, k_det - 3, '← det', fontsize=7,
                  ha='right', color='#f1c40f', fontweight='bold')
    ax_h.set_xlabel("Hidden dim")
    ax_h.set_ylabel("Query index")
    ax_h.set_title(f"Hidden States ({Q}×{hidden.shape[1]})", fontweight='bold')
    fig.colorbar(im_h, ax=ax_h, fraction=0.04, pad=0.03)

    plt.savefig(os.path.join(save_dir, "fig_decoder.png"))
    plt.savefig(os.path.join(save_dir, "fig_decoder.pdf"))
    plt.close()
    print(f"  [Fig 3] Decoder (Det+Seg) -> fig_decoder.pdf")

    # ── 补充: 分割 Query 逐个 mask ──────────────────────────────────
    if k_seg > 0:
        topk_show = min(8, k_seg)
        top_seg_show = np.argsort(seg_scores)[::-1][:topk_show]
        cols = min(4, topk_show)
        rows = (topk_show + cols - 1) // cols
        fig_s, ax_s = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
        ax_s_flat = np.array(ax_s).reshape(-1)
        for a in ax_s_flat:
            a.axis('off')
        for j, si in enumerate(top_seg_show):
            mask_hw = pred_masks[k_det + si].numpy()
            mask_sig = _safe_sigmoid(mask_hw)
            ax_s_flat[j].imshow(_overlay(orig_img, mask_sig, 0.50))
            ax_s_flat[j].set_title(f"Q{k_det+si}  ({seg_scores[si]:.3f})", fontsize=8)
        fig_s.suptitle(f"Segmentation Queries — Top-{topk_show} Masks",
                       fontsize=10, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "seg_queries_individual.png"))
        plt.close()

    # ── 补充: 逐层置信度演化 ─────────────────────────────────────────
    if len(aux_outputs) > 0:
        all_logits = []
        for aux in aux_outputs:
            if aux.get("pred_logits") is not None:
                all_logits.append(aux["pred_logits"][0].cpu())
        all_logits.append(pred_logits)

        if len(all_logits) > 1:
            n_layers = len(all_logits)
            layer_labels = [f"L{i}" for i in range(n_layers - 1)] + ["Final"]

            fig_ev, ax_ev = plt.subplots(1, 2, figsize=(10, 3.2))

            if k_seg > 0:
                best_si = int(seg_scores.argmax())
                abs_qi = k_det + best_si
                spl = [float(lg[abs_qi].sigmoid().max().item()) for lg in all_logits]
                ax_ev[0].plot(range(n_layers), spl, 'b-o', markersize=5)
                ax_ev[0].set_xticks(range(n_layers))
                ax_ev[0].set_xticklabels(layer_labels, fontsize=8)
                ax_ev[0].set_ylabel("Score")
                ax_ev[0].set_ylim(0, 1.05)
                ax_ev[0].set_title(f"Best Seg. Query (Q{abs_qi})", fontweight='bold', fontsize=9)
                ax_ev[0].grid(True, alpha=0.3)
                for li, s in enumerate(spl):
                    ax_ev[0].annotate(f"{s:.3f}", (li, s), textcoords="offset points",
                                      xytext=(0, 6), ha='center', fontsize=7)

            if k_det > 0:
                top5 = np.argsort(det_scores)[::-1][:5]
                colors = plt.get_cmap("tab10").colors
                for ci, qi in enumerate(top5):
                    spl = [float(lg[qi].sigmoid().max().item()) for lg in all_logits]
                    ax_ev[1].plot(range(n_layers), spl, color=colors[ci], marker='o',
                                  markersize=4, label=f"Q{qi} ({det_scores[qi]:.2f})")
                ax_ev[1].set_xticks(range(n_layers))
                ax_ev[1].set_xticklabels(layer_labels, fontsize=8)
                ax_ev[1].set_ylabel("Score")
                ax_ev[1].set_ylim(0, 1.05)
                ax_ev[1].set_title("Top-5 Det. Queries", fontweight='bold', fontsize=9)
                ax_ev[1].grid(True, alpha=0.3)
                ax_ev[1].legend(fontsize=7, loc='lower right', ncol=2)

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "layer_score_evolution.png"))
            plt.savefig(os.path.join(save_dir, "layer_score_evolution.pdf"))
            plt.close()
            print(f"  [Decoder] 逐层演化 -> layer_score_evolution.pdf")


# ═════════════════════════════════════════════════════════════════════════
#   Figure 4 — Pipeline Overview (纵览全流程)
# ═════════════════════════════════════════════════════════════════════════

def visualize_pipeline_overview(backbone_features: dict,
                                 mask_features: torch.Tensor,
                                 multi_scale_features: list,
                                 decoder_outputs: dict,
                                 orig_img: np.ndarray,
                                 num_detection_queries: int,
                                 output_dir: str):
    """一张图展示 Input → Backbone → Pixel Decoder → Decoder 全流程"""
    orig_h, orig_w = orig_img.shape[:2]
    orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)

    pred_logits = decoder_outputs["pred_logits"][0].cpu()
    pred_masks  = decoder_outputs["pred_masks"][0].cpu()
    pred_boxes  = decoder_outputs["pred_boxes"][0].cpu()
    Q = pred_logits.shape[0]
    k_det = min(num_detection_queries, Q)
    k_seg = Q - k_det

    panels, titles = [], []

    # (a) Input
    panels.append(orig_rgb)
    titles.append("Input")

    # (b) Backbone res4 (代表性中间层)
    feat_b = backbone_features["res4"][0].cpu().numpy()
    panels.append(_overlay(orig_img, feat_b.mean(axis=0), 0.50))
    titles.append("Backbone")

    # (c) Pixel Map
    mf = mask_features[0].cpu().numpy()
    panels.append(_overlay(orig_img, mf.mean(axis=0), 0.50))
    titles.append("Pixel Map")

    # (d) Detection output
    canvas = orig_img.copy()
    det_scores = pred_logits[:k_det].sigmoid().max(dim=-1).values.numpy()
    for qi in np.argsort(det_scores)[::-1][:15]:
        s = det_scores[qi]
        if s < 0.05:
            continue
        cx, cy, wb, hb = pred_boxes[qi].numpy()
        x1, y1 = max(0, int((cx-wb/2)*orig_w)), max(0, int((cy-hb/2)*orig_h))
        x2, y2 = min(orig_w, int((cx+wb/2)*orig_w)), min(orig_h, int((cy+hb/2)*orig_h))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), max(1, int(s*3)))
    panels.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    titles.append("Detection")

    # (e) Segmentation output
    if k_seg > 0:
        seg_masks_np = pred_masks[k_det:].numpy()
        seg_scores_np = pred_logits[k_det:].sigmoid().max(dim=-1).values.numpy()
        seg_sig = _safe_sigmoid(seg_masks_np)
        w_s = seg_scores_np / (seg_scores_np.sum() + 1e-8)
        agg = (seg_sig * w_s[:, None, None]).sum(axis=0)
        panels.append(_overlay(orig_img, agg, 0.55))
    else:
        panels.append(orig_rgb)
    titles.append("Segmentation")

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(n * 2.8, 3.0))
    fig.subplots_adjust(wspace=0.05)
    for i in range(n):
        axes[i].imshow(panels[i])
        axes[i].set_title(titles[i], fontweight='bold', fontsize=10)
        axes[i].axis('off')

    # 阶段箭头
    for i in range(n - 1):
        mid_x = (axes[i].get_position().x1 + axes[i+1].get_position().x0) / 2
        fig.text(mid_x, 0.48, '→', fontsize=20, ha='center', va='center',
                 color='#2c3e50', fontweight='bold', transform=fig.transFigure)

    plt.savefig(os.path.join(output_dir, "fig_pipeline_overview.png"))
    plt.savefig(os.path.join(output_dir, "fig_pipeline_overview.pdf"))
    plt.close()
    print(f"  [Fig 4] Pipeline Overview -> fig_pipeline_overview.pdf")


# ═════════════════════════════════════════════════════════════════════════
#   主函数
# ═════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_visualization(config_file: str, weights_path: str, image_path: str,
                      output_dir: str, device: str = "cuda"):
    print("=" * 60)
    print("DraftFormer 特征图可视化 (Paper Edition)")
    print("=" * 60)

    print(f"\n[1/5] 加载模型配置...")
    cfg = setup_cfg(config_file, weights_path, device)

    print(f"[2/5] 构建模型并加载权重...")
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()

    print(f"[3/5] 预处理图像: {os.path.basename(image_path)}")
    image_tensor, orig_img = preprocess_image(cfg, image_path)
    image_tensor = image_tensor.to(device)

    print(f"[4/5] 前向推理...\n")

    backbone_features = model.backbone(image_tensor)
    for k, v in backbone_features.items():
        print(f"    Backbone  {k}: {list(v.shape)}")

    pixel_decoder = model.sem_seg_head.pixel_decoder
    mask_features, _, multi_scale_features = pixel_decoder.forward_features(backbone_features)
    print(f"    PixelDec  mask_features: {list(mask_features.shape)}")
    for i, ms in enumerate(multi_scale_features):
        print(f"    PixelDec  ms[{i}]: {list(ms.shape)}")

    decoder_outputs, _ = model.sem_seg_head.predictor(multi_scale_features, mask_features, None)
    print(f"    Decoder   pred_logits: {list(decoder_outputs['pred_logits'].shape)}")
    print(f"    Decoder   pred_masks:  {list(decoder_outputs['pred_masks'].shape)}")
    print(f"    Decoder   pred_boxes:  {list(decoder_outputs['pred_boxes'].shape)}")
    print(f"    Decoder   aux_outputs: {len(decoder_outputs.get('aux_outputs', []))} layers")

    num_det_queries = cfg.MODEL.DraftFormer.NUM_DETECTION_QUERIES

    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[5/5] 生成论文级可视化 -> {output_dir}\n")

    cv2.imwrite(os.path.join(output_dir, "original_image.png"), orig_img)

    visualize_backbone_features(backbone_features, orig_img, output_dir)
    visualize_pixel_decoder_features(mask_features, multi_scale_features, orig_img, output_dir)
    visualize_transformer_decoder_features(decoder_outputs, orig_img, num_det_queries, output_dir)
    visualize_pipeline_overview(backbone_features, mask_features, multi_scale_features,
                                decoder_outputs, orig_img, num_det_queries, output_dir)

    print(f"\n{'=' * 60}")
    print(f"✅ 全部完成！")
    print(f"{'=' * 60}")
    print(f"\n论文主图 (PDF+PNG @300dpi):")
    print(f"  backbone_features/fig_backbone.pdf       — Fig.1 Backbone 多尺度特征")
    print(f"  pixel_decoder_features/fig_pixel_decoder.pdf — Fig.2 Pixel Decoder")
    print(f"  transformer_decoder_features/fig_decoder.pdf — Fig.3 Decoder Det+Seg")
    print(f"  fig_pipeline_overview.pdf                 — Fig.4 推理流水线全览")


def parse_args():
    parser = argparse.ArgumentParser(description="DraftFormer 特征图可视化 (论文版)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output-dir", type=str,
                        default="./output/feature_visualization")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_visualization(
        config_file=args.config,
        weights_path=args.weights,
        image_path=args.input,
        output_dir=args.output_dir,
        device=args.device,
    )
