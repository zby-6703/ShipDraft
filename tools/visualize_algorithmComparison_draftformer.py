#!/usr/bin/env python3
"""
船舶吃水深度算法对比可视化脚本

功能:
    对比展示两种船舶吃水深度估算算法的处理过程：
    - Ours (Global Grid Matching): 全局网格匹配算法
    - Baseline (MTL-VDR): 论文复现基准算法

    为每张测试图像生成两组可视化图:
    1. 预处理后的检测与分割结果 (NMS去重后)
    2. 刻度与水线提取可视化 (含最终吃水深度)

使用方法:
    python tools/visualize_algorithmComparison_draftformer.py \
        --config-file configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml \
        --weights /path/to/model_0017999.pth \
        --data-dir /path/to/hybrid_reading \
        --output-dir ./results/algorithm_comparison \
        --max-images 1
"""

import os
import sys
import csv
import glob
import argparse
from pathlib import Path
from tqdm import tqdm

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

# ============================================================================
# 论文级绘图全局配置
# ============================================================================
plt.rcParams.update({
    # 字体
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
    'font.size': 32,
    'axes.titlesize': 36,
    'axes.labelsize': 36,
    'xtick.labelsize': 30,
    'ytick.labelsize': 30,
    'legend.fontsize': 30,
    # 线条
    'axes.linewidth': 6.0,
    'lines.linewidth': 1.0,
    # 图片
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    # 数学字体
    'mathtext.fontset': 'stix',
})

# ============================================================================
# 颜色方案 (论文配色)
# ============================================================================
# 检测框颜色: 按类别分配
DET_COLORS = {
    '0': '#e6194b', '1': '#3cb44b', '2': '#4363d8', '3': '#f58231',
    '4': '#911eb4', '5': '#42d4f4', '6': '#f032e6', '7': '#bfef45',
    '8': '#fabed4', '9': '#469990', 'M': '#dcbeff',
}
# 分割颜色
WATER_COLOR = (0.2, 0.6, 1.0, 0.35)  # 半透明蓝色
WATER_EDGE_COLOR = "#094891"

# 水线颜色 (两个算法统一)
WATERLINE_COLOR = '#E53935'            # 红色：统一水线颜色
WATERLINE_COLOR_OURS = WATERLINE_COLOR
WATERLINE_COLOR_BASELINE = WATERLINE_COLOR

# 刻度标注颜色
SCALE_REAL_COLOR = '#2E7D32'           # 深绿：真实检测 (Detected)
SCALE_REPAIR_COLOR = '#FF8F00'         # 橙色：修复/校正 (Repair)
SCALE_INFERRED_COLOR = SCALE_REPAIR_COLOR  # 兼容旧名
SCALE_CORRECTED_COLOR = SCALE_REPAIR_COLOR # 兼容旧名

# 检测框统一颜色 (在comparison_summary和step1中统一使用)
DET_BOX_UNIFIED_COLOR = "#8FC7F5"      # 青色(Teal)：统一检测框颜色，与绿色刻度区分

# 深度回归区域
REGRESSION_ZONE_COLOR_OURS = (0.91, 0.29, 0.24, 0.15)      # 红色半透明
REGRESSION_ZONE_COLOR_BASELINE = (0.08, 0.40, 0.75, 0.15)   # 蓝色半透明

# 深度结果颜色
DEPTH_TEXT_COLOR = '#1A237E'           # 深蓝

# 主轴颜色
AXIS_COLOR = '#7E57C2'                 # 紫色：主轴
PROJECTION_LINE_COLOR = '#9E9E9E'      # 灰色：投影线
BOX_CENTER_COLOR = '#757575'           # 深灰：检测框中心点

# ============================================================================
# 可视化样式配置 (可灵活调整，修改此处即可全局生效)
# ============================================================================
VIZ_STYLE = {
    # ── 全局缩放因子 ──
    'font_scale': 1.0,                   # 乘以所有字体/尺寸的全局因子

    # ── 字体大小 ──
    'tick_label_fontsize': 60,           # 刻度数值标签字体
    'info_box_fontsize': 24,             # 右上角信息框字体
    'waterline_label_fontsize': 50,      # 水线标签字体
    'axis_label_fontsize': 26,           # 主轴标签字体
    'title_fontsize': 36,                # 子图标题字体
    'suptitle_fontsize': 22,             # 总标题字体
    'legend_fontsize': 16,               # 图例字体

    # ── 标记与符号大小 ──
    'tick_marker_size': 25,              # 刻度端点标记 (●/◆) 大小
    'tick_line_width': 12.0,              # 刻度tick线宽
    'center_point_size': 25,             # 检测框中心点大小
    'center_point_alpha': 0.7,           # 检测框中心点透明度
    'waterline_cross_marker_size': 25,   # 水线-主轴交点方块大小
    'waterline_cross_edge_width': 12,   # 交点描边宽度
    'waterline_line_width': 12,         # 水线线宽
    'axis_line_width': 12,              # 主轴线宽
    'projection_line_width': 12,        # 投影虚线宽
    'marker_edge_width': 12,            # 刻度端点描边宽度

    # ── 箭头 ──
    'arrow_line_width': 20,             # 回归区域双箭头线宽
    'annotate_arrow_width': 20,         # 标注箭头线宽
    'regression_band_width': 18.0,       # 深度回归半透明带宽度

    # ── 标签背景样式 ──
    'tick_label_bg_alpha': 0.0,          # 刻度标签背景透明度 (0=全透明)
    'tick_label_bg_color': 'none',       # 刻度标签背景色 ('none'=透明)
    'tick_label_edge_width': 0.0,        # 刻度标签边框宽度 (0=无边框)
    'info_box_bg_alpha': 0.93,           # 信息框背景透明度
    'waterline_label_bg_alpha': 0.92,    # 水线标签背景透明度
    'axis_label_bg_alpha': 0.88,         # 主轴标签背景透明度

    # ── 检测框与分割显示 ──
    'det_box_color': DET_BOX_UNIFIED_COLOR,   # 检测框颜色 (统一)
    'det_box_line_width': 2,           # 检测框线宽
    'det_box_line_width_step1': 5.0,     # step1单独图检测框线宽
    'det_label_fontsize': 28,            # 检测框标签字体大小 (0=自适应)
    'det_label_color': DET_BOX_UNIFIED_COLOR, # 检测框标签文字颜色
    'det_label_bg_color': 'none',        # 检测框标签背景色
    'det_label_bg_alpha': 0.0,           # 检测框标签背景透明度
    'det_label_fontweight': 'bold',      # 检测框标签字重
    'water_seg_alpha': 0.55,             # 水体分割覆盖层透明度
    'water_seg_edge_color': WATER_EDGE_COLOR, # 水体分割边界颜色
    'water_seg_edge_width': 2,         # 水体分割边界线宽

    # ── 图片与布局 ──
    'single_fig_width': 14.0,            # 单张图宽度 (英寸)
    'summary_fig_width': 28.0,           # 对比图总宽度 (英寸)
    'save_dpi': 300,                     # 保存DPI
    'save_dpi_high': 600,                # 高分辨率保存DPI
}


# ============================================================================
# 环境设置
# ============================================================================

from detectron2.config import get_cfg
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling import build_model
from detectron2.data import transforms as T
from detectron2.projects.deeplab import add_deeplab_config
from DraftFormer import add_draftformer_config
from DraftFormer.data.datasets.register_ship_dataset import (
    FINAL_DET_CLASSES,
    DETECTION_ID_MAP,
)
from DraftFormer.data.minimal_dataset_mapper import ResizeWithPadding

from utils import (
    StructureConstrainedVesselDraftDepthEstimation,
    BaselineDepthEstimator,
)
from utils.algorithms.structure_constrained_vessel_draft_depth_estimation import DetBox, NMS_IOU_THRESHOLD


# ============================================================================
# 辅助函数
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="船舶吃水深度算法对比可视化")
    parser.add_argument("--config-file", required=True, help="模型配置文件路径")
    parser.add_argument("--weights", required=True, help="模型权重路径")
    parser.add_argument("--data-dir", required=True,
                        help="数据集根目录")
    parser.add_argument("--split", default="test", help="数据集分割")
    parser.add_argument("--output-dir", default="./evaluation_results/algorithm_comparison",
                        help="可视化输出目录")
    parser.add_argument("--device", default="cuda", help="设备")
    parser.add_argument("--depth-min-confidence", type=float, default=0.01,
                        help="深度估计最小检测置信度")
    parser.add_argument("--max-images", type=int, default=None,
                        help="最多处理的图像数量 (调试用)")
    return parser.parse_args()


def load_depth_csv(csv_path: str) -> dict:
    """加载深度标注CSV"""
    depth_map = {}
    if not os.path.isfile(csv_path):
        return depth_map
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = str(row.get("filename", "")).strip()
            if not filename:
                continue
            value_str = row.get("true_depth", "").strip()
            if value_str == "":
                continue
            try:
                value = float(value_str)
            except ValueError:
                continue
            base = os.path.splitext(filename)[0]
            depth_map[base] = value
    return depth_map


def setup_cfg(args):
    """设置Detectron2配置"""
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_draftformer_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.DEVICE = args.device
    cfg.MODEL.DraftFormer.TEST.INSTANCE_ON = True
    cfg.MODEL.DraftFormer.TEST.SEMANTIC_ON = True
    cfg.freeze()
    return cfg


class MultiTaskPredictor:
    """多任务预测器 (与evaluate.py一致)"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = build_model(cfg)
        self.model.eval()
        DetectionCheckpointer(self.model).load(cfg.MODEL.WEIGHTS)
        self.device = torch.device(cfg.MODEL.DEVICE)

        min_size_train = cfg.INPUT.MIN_SIZE_TRAIN
        min_size_test = cfg.INPUT.MIN_SIZE_TEST
        max_size_test = cfg.INPUT.MAX_SIZE_TEST

        self.use_fixed_size = False
        self.target_size_wh = None

        if isinstance(min_size_train, (list, tuple)) and len(min_size_train) == 2:
            if min_size_train[0] != min_size_train[1]:
                self.use_fixed_size = True
                self.target_size_wh = tuple(min_size_train)
                self.aug = ResizeWithPadding(self.target_size_wh, pad_value=0)
            elif min_size_train[0] == max_size_test:
                self.use_fixed_size = True
                self.target_size_wh = (min_size_train[0], min_size_train[0])
                self.aug = ResizeWithPadding(self.target_size_wh, pad_value=0)
        elif isinstance(min_size_train, (list, tuple)) and len(min_size_train) == 1:
            if min_size_train[0] == max_size_test:
                self.use_fixed_size = True
                self.target_size_wh = (min_size_train[0], min_size_train[0])
                self.aug = ResizeWithPadding(self.target_size_wh, pad_value=0)

        if not self.use_fixed_size:
            self.aug = T.ResizeShortestEdge([min_size_test, min_size_test], max_size_test)

    def __call__(self, image: np.ndarray) -> dict:
        with torch.no_grad():
            height, width = image.shape[:2]
            transform = self.aug.get_transform(image)
            image_transformed = transform.apply_image(image)
            image_tensor = torch.as_tensor(
                image_transformed.astype("float32").transpose(2, 0, 1)
            )
            inputs = {"image": image_tensor, "height": height, "width": width}
            if self.use_fixed_size:
                rp = self.aug.compute_resize_params(height, width)
                inputs["resize_padding"] = {
                    "scale": rp["scale"], "pad_left": rp["pad_left"],
                    "pad_top": rp["pad_top"], "pad_right": rp.get("pad_right", 0),
                    "pad_bottom": rp.get("pad_bottom", 0),
                    "target_h": rp["target_h"], "target_w": rp["target_w"],
                }
            return self.model([inputs])[0]


def extract_predictions(outputs, img_height, img_width):
    """提取模型预测结果"""
    result = {
        'boxes': np.array([]).reshape(0, 4),
        'scores': np.array([]),
        'labels': np.array([]),
        'seg_mask': np.zeros((img_height, img_width), dtype=np.uint8),
    }

    if "instances" in outputs:
        instances = outputs["instances"]
        if len(instances) > 0:
            result['boxes'] = instances.pred_boxes.tensor.cpu().numpy()
            result['scores'] = instances.scores.cpu().numpy()
            result['labels'] = instances.pred_classes.cpu().numpy()

    if "sem_seg" in outputs:
        sem_seg = outputs["sem_seg"]
        if isinstance(sem_seg, torch.Tensor):
            sem_seg = sem_seg.cpu().numpy()
        if sem_seg.ndim == 3:
            if sem_seg.shape[0] == 1:
                water_prob = sem_seg[0]
                max_val = water_prob.max()
                threshold = max(0.1, max_val * 0.3) if max_val > 1.0 else 0.5
                seg_mask = (water_prob > threshold).astype(np.uint8)
            else:
                seg_mask = sem_seg.argmax(axis=0).astype(np.uint8)
        else:
            seg_mask = sem_seg.astype(np.uint8)
        if seg_mask.shape != (img_height, img_width):
            seg_mask = cv2.resize(seg_mask.astype(np.float32),
                                  (img_width, img_height),
                                  interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        result['seg_mask'] = seg_mask

    return result


# ============================================================================
# NMS去重 (与算法一致的实现)
# ============================================================================

def iou_xyxy(box_a, box_b):
    """计算 [x1,y1,x2,y2] 格式的IoU"""
    xx1 = max(box_a[0], box_b[0])
    yy1 = max(box_a[1], box_b[1])
    xx2 = min(box_a[2], box_b[2])
    yy2 = min(box_a[3], box_b[3])
    w = max(0, xx2 - xx1)
    h = max(0, yy2 - yy1)
    inter = w * h
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def cross_class_nms(boxes, labels, scores, class_names, iou_thresh=0.3, min_conf=0.01):
    """
    跨类别NMS去重 (两个算法共用的预处理步骤)
    
    Returns:
        kept_boxes, kept_labels, kept_scores, kept_class_names
    """
    if len(boxes) == 0:
        return [], [], [], []

    # 过滤低置信度 + 水体类别
    valid = []
    for i in range(len(boxes)):
        if scores[i] < min_conf:
            continue
        lid = int(labels[i])
        if lid >= len(class_names):
            continue
        cname = class_names[lid]
        if cname == 'water':
            continue
        valid.append(i)

    if not valid:
        return [], [], [], []

    # 按置信度降序排列
    valid = sorted(valid, key=lambda i: scores[i], reverse=True)

    keep = []
    suppressed = set()
    for i in valid:
        if i in suppressed:
            continue
        keep.append(i)
        for j in valid:
            if j == i or j in suppressed:
                continue
            if iou_xyxy(boxes[i], boxes[j]) > iou_thresh:
                suppressed.add(j)

    kept_boxes = [boxes[k] for k in keep]
    kept_labels = [int(labels[k]) for k in keep]
    kept_scores = [float(scores[k]) for k in keep]
    kept_class_names = [class_names[int(labels[k])] for k in keep]

    return kept_boxes, kept_labels, kept_scores, kept_class_names


# ============================================================================
# Baseline 算法内部状态提取
# ============================================================================

def run_baseline_with_internals(estimator, boxes, labels, scores, seg_mask, class_names, min_conf):
    """
    运行 Baseline 算法并提取内部中间结果用于可视化
    
    Returns:
        dict: {
            'nms_boxes': NMS后的框 (list of dict),
            'recognized_scales': 识别的刻度,
            'scored_scales': 评分后的刻度,
            'final_scales': 最终刻度列表,
            'waterline_y': 水线Y坐标,
            'depth': 深度值,
            'method': 计算方法,
            'success': 是否成功,
        }
    """
    result = estimator.estimate_with_details(boxes, labels, scores, seg_mask)

    # 提取内部NMS后的框
    raw_inputs = estimator._preprocess_inputs(boxes, labels, scores)
    nms_boxes = estimator._step1_cross_class_nms(raw_inputs)

    return {
        'nms_boxes': nms_boxes,
        'scales': result.scales,
        'waterline_y': result.waterline_y,
        'depth': result.depth,
        'method': result.method,
        'success': result.success,
        'debug_info': result.debug_info,
    }


def run_ours_with_internals(estimator, boxes, labels, scores, seg_mask):
    """
    运行 Ours 算法并提取内部中间结果用于可视化
    
    Returns:
        dict with internal states for visualization
    """
    result = estimator.estimate_with_details(boxes, labels, scores, seg_mask)

    # 提取NMS后的内部检测框
    raw_det_boxes = estimator._extract_boxes(boxes, labels, scores)
    # NMS由matcher内部完成，提取NMS后的boxes
    nms_det_boxes = estimator.matcher._nms(raw_det_boxes)

    # 使用估计过程中确定的主轴信息，为NMS框计算投影坐标
    axis_info = estimator.matcher.axis_info
    if axis_info is not None:
        origin = axis_info.origin
        d = axis_info.direction
        n = axis_info.normal
        for b in nms_det_boxes:
            rx = b.x_center - origin[0]
            ry = b.y_center - origin[1]
            b._proj_main = float(rx * d[0] + ry * d[1])
            b._proj_normal = float(rx * n[0] + ry * n[1])

    return {
        'nms_det_boxes': nms_det_boxes,  # List[DetBox] with precomputed projection fields
        'scales': result.scales,
        'waterline_y': result.waterline_y,
        'waterline_xy': result.waterline_xy,
        'depth': result.depth,
        'method': result.method,
        'success': result.success,
        'debug_info': result.debug_info,
        'axis_info': axis_info,
    }


# ============================================================================
# 可视化函数
# ============================================================================

def _is_repair_scale(s):
    """
    判断一个ScaleReading是否属于Repair_Scale。

    Detected_Scale 需要同时满足:
      1. raw_char包含逗号 (即有两个检测框字符组成)
      2. 两个检测框字符与最终value完全一致 (未经过校正)

    否则均为 Repair_Scale（包括：推断/补全、仅单框、字符被校正等）。

    模板映射规则:
      value的整数部分 → str(int(value))，如 1.2 → "1"
      value的小数部分 → 0→"M"，其余→str(digit)，如 1.2→"2"，1.0→"M"
    """
    raw = getattr(s, 'raw_char', None)
    if raw is None or ',' not in raw:
        return True  # 无检测框或仅单框 → Repair

    # 拆分检测到的字符
    parts = [p.strip() for p in raw.split(',')]
    if len(parts) != 2:
        return True  # 非标准两字符组合 → Repair

    # 从最终value推导期望的模板字符
    val = s.value
    int_part = int(val)
    dec_digit = int(round((val - int_part) * 10))
    expected_int = str(int_part)
    expected_dec = 'M' if dec_digit == 0 else str(dec_digit)

    # 检测字符与期望字符是否完全匹配
    det_int, det_dec = parts[0], parts[1]
    if det_int == expected_int and det_dec == expected_dec:
        return False  # 完全匹配 → Detected_Scale
    else:
        return True   # 字符被校正 → Repair_Scale


def _adaptive_font_size(H, W, base=18, scale_factor=650):
    """根据图像尺寸自适应字号"""
    ref = max(H, W)
    return max(base, int(base * ref / scale_factor))


def draw_detection_and_segmentation(
    image_rgb, seg_mask, nms_boxes_xyxy, nms_class_names, nms_scores,
    title, gt_depth=None, save_path=None
):
    """
    绘制预处理后（NMS去重）的检测和分割结果
    """
    H, W = image_rgb.shape[:2]
    S = VIZ_STYLE
    fig_w = S.get('single_fig_width', 14.0)
    fig_h = fig_w * H / W
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    fs = _adaptive_font_size(H, W)

    # 显示原图
    ax.imshow(image_rgb)

    # 绘制水体分割覆盖层
    water_mask = (seg_mask == 1)
    if water_mask.any():
        overlay = np.zeros((*water_mask.shape, 4), dtype=np.float32)
        water_c = list(WATER_COLOR[:3]) + [S.get('water_seg_alpha', 0.35)]
        overlay[water_mask] = water_c
        ax.imshow(overlay)

        contours, _ = cv2.findContours(water_mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cnt_squeezed = cnt.squeeze()
            if cnt_squeezed.ndim == 2 and len(cnt_squeezed) > 2:
                polygon = plt.Polygon(cnt_squeezed, fill=False,
                                      edgecolor=S.get('water_seg_edge_color', WATER_EDGE_COLOR),
                                      linewidth=S.get('water_seg_edge_width', 1.5),
                                      linestyle='-')
                ax.add_patch(polygon)

    # 绘制NMS后的检测框 (统一颜色，与comparison_summary一致)
    det_color = S.get('det_box_color', DET_BOX_UNIFIED_COLOR)
    det_lw = S.get('det_box_line_width_step1', 3.0)
    det_label_clr = S.get('det_label_color', det_color)
    det_label_bg = S.get('det_label_bg_color', 'none')
    det_label_bg_a = S.get('det_label_bg_alpha', 0.0)
    det_label_fw = S.get('det_label_fontweight', 'bold')
    det_label_fs_cfg = S.get('det_label_fontsize', 0)
    for i, (box, cname, score) in enumerate(zip(nms_boxes_xyxy, nms_class_names, nms_scores)):
        x1, y1, x2, y2 = box
        bw = x2 - x1
        bh = y2 - y1

        rect = plt.Rectangle((x1, y1), bw, bh, linewidth=det_lw,
                              edgecolor=det_color, facecolor='none')
        ax.add_patch(rect)

        label_text = f'{cname}'
        label_fs = det_label_fs_cfg if det_label_fs_cfg > 0 else max(10, min(fs, int(bw * 0.3)))
        ax.text(x1, y1 - 3, label_text,
                fontsize=label_fs, fontweight=det_label_fw, color='white',
                bbox=dict(boxstyle='round,pad=0.25', facecolor=det_color,
                          edgecolor='none', alpha=0.88),
                verticalalignment='bottom', clip_on=True)

    # 标题
    title_str = title
    if gt_depth is not None:
        title_str += f'  |  Ground Truth: {gt_depth:.2f} m'
    ax.set_title(title_str, fontsize=fs + 2, fontweight='bold', pad=10)
    ax.axis('off')

    # 图例
    legend_elements = [
        mpatches.Patch(facecolor=WATER_COLOR[:3], alpha=WATER_COLOR[3],
                       edgecolor=S.get('water_seg_edge_color', WATER_EDGE_COLOR),
                       label='Water Segmentation'),
        Line2D([0], [0], color=det_color, linewidth=2.0,
               linestyle='-', label=f'Detection ({len(nms_boxes_xyxy)} boxes after NMS)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9,
              edgecolor='gray', fontsize=fs - 1, handlelength=2.0)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def _draw_det_seg_overlay(ax, image_rgb, seg_mask, nms_boxes_xyxy, nms_class_names, nms_scores):
    """
    在ax上叠加绘制检测框(统一绿色)和水体分割覆盖层。
    用于comparison_summary中同时展示检测分割结果。
    """
    H, W = image_rgb.shape[:2]
    S = VIZ_STYLE

    # 水体分割覆盖层
    if seg_mask is not None:
        water_mask = (seg_mask == 1)
        if water_mask.any():
            overlay = np.zeros((*water_mask.shape, 4), dtype=np.float32)
            water_c = list(WATER_COLOR[:3]) + [S.get('water_seg_alpha', 0.35)]
            overlay[water_mask] = water_c
            ax.imshow(overlay)
            contours, _ = cv2.findContours(water_mask.astype(np.uint8),
                                           cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cnt_squeezed = cnt.squeeze()
                if cnt_squeezed.ndim == 2 and len(cnt_squeezed) > 2:
                    polygon = plt.Polygon(cnt_squeezed, fill=False,
                                          edgecolor=S.get('water_seg_edge_color', WATER_EDGE_COLOR),
                                          linewidth=S.get('water_seg_edge_width', 1.5),
                                          linestyle='-')
                    ax.add_patch(polygon)

    # 检测框 (统一颜色, 透明标签背景)
    if nms_boxes_xyxy is not None and nms_class_names is not None:
        det_color = S.get('det_box_color', DET_BOX_UNIFIED_COLOR)
        det_lw = S.get('det_box_line_width', 2.5)
        det_label_fs = S.get('det_label_fontsize', 0)
        det_label_clr = S.get('det_label_color', det_color)
        det_label_bg = S.get('det_label_bg_color', 'none')
        det_label_bg_a = S.get('det_label_bg_alpha', 0.0)
        det_label_fw = S.get('det_label_fontweight', 'bold')
        for i, box in enumerate(nms_boxes_xyxy):
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            rect = plt.Rectangle((x1, y1), bw, bh, linewidth=det_lw,
                                  edgecolor=det_color, facecolor='none', zorder=2)
            ax.add_patch(rect)
            cname = nms_class_names[i] if i < len(nms_class_names) else ''
            label_text = f'{cname}'
            fs = det_label_fs if det_label_fs > 0 else max(8, min(16, int(bw * 0.25)))
            ax.text(x1, y1 - 2, label_text,
                    fontsize=fs, fontweight=det_label_fw, color=det_label_clr,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor=det_label_bg,
                              edgecolor='none', alpha=det_label_bg_a),
                    verticalalignment='bottom', clip_on=True, zorder=2)


def _draw_ours_projection_panel(
    ax, image_rgb, scales, waterline_y, depth, gt_depth,
    nms_det_boxes, axis_info, waterline_xy=None,
    font_scale=1.0,
    seg_mask=None, nms_boxes_xyxy=None, nms_class_names=None, nms_scores=None,
):
    """
    Ours (Global Grid Matching) 专用绘图面板
    
    核心视觉元素 —— 展示主轴投影机制:
    1. 主轴线 (PCA方向，始终显示)
    2. NMS检测框中心点 → 投影到主轴的投影线
    3. 刻度tick标记画在主轴上的投影位置 (垂直于主轴)
    4. 水线与主轴交点
    5. 深度回归区域沿主轴高亮
    
    与Baseline的视觉差异:
    - Ours: tick在主轴上，有投影线、交点，体现空间投影
    - Baseline: tick在固定X位置，仅按Y排列
    """
    H, W = image_rgb.shape[:2]
    ax.imshow(image_rgb)

    # 叠加检测与分割结果 (如果提供)
    _draw_det_seg_overlay(ax, image_rgb, seg_mask, nms_boxes_xyxy, nms_class_names, nms_scores)

    S = VIZ_STYLE
    _fs = S['font_scale'] * font_scale
    fs = max(16, int(22 * _fs))
    fs_label = int(S['tick_label_fontsize'] * _fs)
    fs_info = int(S['info_box_fontsize'] * _fs)
    fs_wl = int(S['waterline_label_fontsize'] * _fs)
    fs_axis = int(S['axis_label_fontsize'] * _fs)
    lw_tick = S['tick_line_width'] * _fs
    lw_axis = S['axis_line_width'] * _fs
    lw_wl = S['waterline_line_width'] * _fs
    lw_proj = S['projection_line_width'] * _fs
    lw_arrow = S['arrow_line_width'] * _fs
    lw_annotate = S['annotate_arrow_width'] * _fs
    ms = int(S['tick_marker_size'] * _fs)
    ms_center = int(S['center_point_size'] * _fs)
    ms_cross = int(S['waterline_cross_marker_size'] * _fs)

    # ── 过滤有效刻度 ──
    valid_scales = []
    filtered_scales = []
    for s in scales:
        if waterline_y > 0 and s.y_center >= waterline_y:
            filtered_scales.append(s)
        else:
            valid_scales.append(s)

    if axis_info is not None:
        origin = axis_info.origin
        direction = axis_info.direction
        normal = axis_info.normal

        # ── 计算主轴绘制范围 ──
        all_projs = [s.proj_coord for s in scales if s.proj_coord is not None]
        if nms_det_boxes:
            for b in nms_det_boxes:
                p = getattr(b, '_proj_main', None)
                if p is not None:
                    all_projs.append(p)
        if waterline_y > 0 and abs(direction[1]) > 1e-6:
            wl_proj_val = (waterline_y - origin[1]) / direction[1]
            all_projs.append(wl_proj_val)

        if all_projs:
            p_min = min(all_projs)
            p_max = max(all_projs)
            margin = max(abs(p_max - p_min) * 0.15, H * 0.03)
            p_min -= margin
            p_max += margin
        else:
            p_min, p_max = 0, H

        # ── 绘制主轴线 ──
        axis_p1 = origin + p_min * direction
        axis_p2 = origin + p_max * direction
        # 裁剪主轴端点到图像范围内
        axis_p1 = np.clip(axis_p1, [0, 0], [W, H])
        axis_p2 = np.clip(axis_p2, [0, 0], [W, H])
        ax.plot([axis_p1[0], axis_p2[0]], [axis_p1[1], axis_p2[1]],
                color=AXIS_COLOR, linewidth=lw_axis, linestyle='-',
                alpha=0.85, zorder=4, clip_on=True)

        # tick半长 (垂直于主轴方向)
        tick_half = W * 0.07

        # ── 绘制NMS检测框中心 + 到主轴的投影线 ──
        if nms_det_boxes:
            for b in nms_det_boxes:
                cx, cy = b.x_center, b.y_center
                # 仅绘制水线以上的
                if waterline_y > 0 and cy >= waterline_y:
                    continue
                p = getattr(b, '_proj_main', None)
                if p is None:
                    continue
                # 投影点在主轴上的位置
                proj_pt = origin + p * direction

                # 投影线 (检测中心 → 主轴)
                ax.plot([cx, proj_pt[0]], [cy, proj_pt[1]],
                        color=PROJECTION_LINE_COLOR, linewidth=lw_proj,
                        linestyle=':', alpha=0.55, zorder=3)
                # 检测中心点
                ax.plot(cx, cy, 'o', color=BOX_CENTER_COLOR,
                        markersize=ms_center,
                        alpha=S['center_point_alpha'], zorder=4)

        # ── 绘制刻度tick标记 (在主轴上) ──
        for s in valid_scales:
            if s.proj_coord is None:
                continue

            # 刻度在主轴上的位置
            p_axis = origin + s.proj_coord * direction

            # tick两端 (垂直于主轴)
            t1 = p_axis - tick_half * normal
            t2 = p_axis + tick_half * normal

            # 判断是否为Repair刻度:
            #   Detected_Scale = 两个正确检测框字符组成且未经校正的刻度
            #   Repair_Scale = 推断、校正、仅单框、或字符被纠正的刻度
            is_repair = _is_repair_scale(s)
            if is_repair:
                color = SCALE_REPAIR_COLOR
                lstyle = '--'
                marker = 'D'
            else:
                color = SCALE_REAL_COLOR
                lstyle = '-'
                marker = 'o'

            # 垂直于主轴的tick线
            ax.plot([t1[0], t2[0]], [t1[1], t2[1]],
                    color=color, linewidth=lw_tick, linestyle=lstyle,
                    alpha=0.85, zorder=5)
            # 刻度数值标签 (在主轴左侧，即-normal方向)
            label_pt = p_axis - (tick_half + W * 0.025) * normal
            ax.text(label_pt[0], label_pt[1], f'{s.value:.1f} m',
                    horizontalalignment='right',
                    fontsize=fs_label, fontweight='bold', color=color,
                    verticalalignment='center',
                    bbox=dict(boxstyle='round,pad=0.25',
                              facecolor=S['tick_label_bg_color'],
                              edgecolor=color,
                              alpha=S['tick_label_bg_alpha'],
                              linewidth=S['tick_label_edge_width']),
                    zorder=7)

        # ── 过滤刻度 (水线以下，半透明) ──
        for s in filtered_scales:
            if s.proj_coord is None:
                continue
            p_axis = origin + s.proj_coord * direction
            t1 = p_axis - tick_half * 0.6 * normal
            t2 = p_axis + tick_half * 0.6 * normal
            ax.plot([t1[0], t2[0]], [t1[1], t2[1]],
                    color='#BDBDBD', linewidth=lw_tick * 0.6, linestyle=':',
                    alpha=0.5, zorder=3)

        # ── 绘制水线 ──
        if waterline_y > 0:
            ax.axhline(y=waterline_y, color=WATERLINE_COLOR_OURS,
                       linewidth=lw_wl, linestyle='-',
                       alpha=0.9, zorder=8)

            # 水线标签 (透明背景)
            wl_label_y = waterline_y - H * 0.02
            ax.text(W * 0.70, wl_label_y,
                    'Waterline',
                    fontsize=fs_wl, fontweight='bold',
                    color=WATERLINE_COLOR_OURS,
                    verticalalignment='bottom',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='none',
                              edgecolor='none', alpha=0.0),
                    zorder=9)

            # 水线-主轴交点标记 (不显示文字标签)
            if waterline_xy is not None:
                wx, wy = waterline_xy
                ax.plot(wx, wy, 's', color=WATERLINE_COLOR_OURS,
                        markersize=ms_cross, markeredgecolor='white',
                        markeredgewidth=S['waterline_cross_edge_width'],
                        zorder=10)

        # ── 深度回归区域 (沿主轴高亮) ──
        if waterline_y > 0 and valid_scales and waterline_xy is not None:
            closest = max(valid_scales, key=lambda s: s.y_center)
            if closest.proj_coord is not None:
                p_close = origin + closest.proj_coord * direction
                wx, wy = waterline_xy
                # 沿主轴的粗半透明线段表示回归区域
                ax.plot([p_close[0], wx], [p_close[1], wy],
                        color=WATERLINE_COLOR_OURS,
                        linewidth=S['regression_band_width'] * _fs,
                        alpha=0.2, solid_capstyle='round', zorder=2)
                # 回归区域标注箭头
                mid_x = (p_close[0] + wx) / 2
                mid_y = (p_close[1] + wy) / 2
                seg_len = np.sqrt((wx - p_close[0])**2 + (wy - p_close[1])**2)
                if seg_len > H * 0.03:
                    ax.annotate('', xy=(wx, wy),
                                xytext=(p_close[0], p_close[1]),
                                arrowprops=dict(arrowstyle='<->',
                                                color=WATERLINE_COLOR_OURS,
                                                lw=lw_arrow))

    else:
        # ── 无主轴信息时的回退 ──
        tick_x_start = W * 0.02
        tick_x_end = W * 0.20
        label_x = tick_x_end + W * 0.02
        for s in valid_scales:
            y = s.y_center
            is_repair = _is_repair_scale(s)
            color = SCALE_REPAIR_COLOR if is_repair else SCALE_REAL_COLOR
            lstyle = '--' if is_repair else '-'
            marker = 'D' if is_repair else 'o'
            ax.plot([tick_x_start, tick_x_end], [y, y],
                    color=color, linewidth=lw_tick, linestyle=lstyle,
                    alpha=0.85, zorder=5)
            label_x_left = max(0, tick_x_start - W * 0.02)
            ax.text(label_x_left, y, f'{s.value:.1f} m',
                    fontsize=fs_label, fontweight='bold', color=color,
                    verticalalignment='center', horizontalalignment='right',
                    bbox=dict(boxstyle='round,pad=0.25',
                              facecolor=S['tick_label_bg_color'],
                              edgecolor=color,
                              alpha=S['tick_label_bg_alpha'],
                              linewidth=S['tick_label_edge_width']),
                    zorder=7)
        if waterline_y > 0:
            ax.axhline(y=waterline_y, color=WATERLINE_COLOR_OURS,
                       linewidth=lw_wl, linestyle='-',
                       alpha=0.9, zorder=8)

    # ── 深度结果信息框 ──
    depth_str = f'{depth:.4f} m' if depth is not None else 'Failed'
    gt_str = f'{gt_depth:.2f} m' if gt_depth is not None else 'N/A'

    lines = [f'Estimated: {depth_str}']
    lines.append(f'Ground Truth: {gt_str}')
    if depth is not None and gt_depth is not None:
        lines.append(f'|Error|: {abs(depth - gt_depth):.4f} m')

    info_text = '\n'.join(lines)
    ax.text(W * 0.98, H * 0.02, info_text,
            fontsize=fs_info, fontweight='bold', color=DEPTH_TEXT_COLOR,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                      edgecolor=DEPTH_TEXT_COLOR, alpha=S['info_box_bg_alpha'],
                      linewidth=2.0),
            zorder=12, linespacing=1.4)

    # 固定坐标范围，防止绘图元素超出图像边界
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')


def _draw_baseline_panel(
    ax, image_rgb, scales, waterline_y, depth, gt_depth,
    det_boxes_xyxy=None, font_scale=1.0,
    seg_mask=None, nms_boxes_xyxy=None, nms_class_names=None, nms_scores=None,
    ours_axis_info=None,
):
    """
    Baseline (MTL-VDR) 绘图面板
    
    在原图实际检测位置显示刻度和水线，无主轴投影。
    为了与Ours统一显示，绘制一条垂直的主轴线，主轴原点X与Ours一致。
    """
    H, W = image_rgb.shape[:2]
    ax.imshow(image_rgb)

    # 叠加检测与分割结果 (如果提供)
    _draw_det_seg_overlay(ax, image_rgb, seg_mask, nms_boxes_xyxy, nms_class_names, nms_scores)

    S = VIZ_STYLE
    _fs = S['font_scale'] * font_scale
    fs = max(16, int(22 * _fs))
    fs_label = int(S['tick_label_fontsize'] * _fs)
    fs_info = int(S['info_box_fontsize'] * _fs)
    fs_wl = int(S['waterline_label_fontsize'] * _fs)
    lw_tick = S['tick_line_width'] * _fs
    lw_wl = S['waterline_line_width'] * _fs
    lw_axis = S['axis_line_width'] * _fs
    lw_arrow = S['arrow_line_width'] * _fs
    ms = int(S['tick_marker_size'] * _fs)
    ms_center = int(S['center_point_size'] * _fs)

    # ── 确定垂直主轴X位置 (与Ours主轴原点一致) ──
    if ours_axis_info is not None:
        axis_x = float(ours_axis_info.origin[0])
    elif det_boxes_xyxy and len(det_boxes_xyxy) > 0:
        x_min_det = min(float(b[0]) for b in det_boxes_xyxy)
        x_max_det = max(float(b[2]) for b in det_boxes_xyxy)
        axis_x = (x_min_det + x_max_det) / 2
    else:
        axis_x = W * 0.15

    # tick线从轴向两侧延伸
    tick_half_b = W * 0.07
    tick_x_start = max(0, axis_x - tick_half_b)
    tick_x_end = min(W, axis_x + tick_half_b)

    # ── 过滤有效刻度 ──
    valid_scales = []
    filtered_scales = []
    for s in scales:
        if waterline_y > 0 and s.y_center >= waterline_y:
            filtered_scales.append(s)
        else:
            valid_scales.append(s)

    # ── 绘制垂直主轴线 (与Ours统一显示，突出投影变化) ──
    all_ys = [s.y_center for s in valid_scales]
    if waterline_y > 0:
        all_ys.append(waterline_y)
    if all_ys:
        y_top_axis = min(all_ys) - H * 0.05
        y_bot_axis = max(all_ys) + H * 0.05
        y_top_axis = max(0, y_top_axis)
        y_bot_axis = min(H, y_bot_axis)
    else:
        y_top_axis, y_bot_axis = H * 0.1, H * 0.9
    ax.plot([axis_x, axis_x], [y_top_axis, y_bot_axis],
            color=AXIS_COLOR, linewidth=lw_axis, linestyle='-',
            alpha=0.85, zorder=4, clip_on=True)

    # ── 绘制检测框中心点 ──
    if det_boxes_xyxy:
        for b in det_boxes_xyxy:
            cx = (float(b[0]) + float(b[2])) / 2
            cy = (float(b[1]) + float(b[3])) / 2
            if waterline_y > 0 and cy >= waterline_y:
                continue
            ax.plot(cx, cy, 'o', color=BOX_CENTER_COLOR,
                    markersize=ms_center,
                    alpha=S['center_point_alpha'], zorder=4)

    # ── 绘制刻度横向tick标记 (只显示Validated, 不显示Corrected) ──
    for s in valid_scales:
        y = s.y_center
        color = SCALE_REAL_COLOR
        lstyle = '-'

        ax.plot([tick_x_start, tick_x_end], [y, y],
                color=color, linewidth=lw_tick, linestyle=lstyle,
                alpha=0.85, zorder=5)
        label_x_left = max(0, tick_x_start - W * 0.02)
        ax.text(label_x_left, y, f'{s.value:.1f} m',
                fontsize=fs_label, fontweight='bold', color=color,
                verticalalignment='center', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.25',
                          facecolor=S['tick_label_bg_color'],
                          edgecolor=color,
                          alpha=S['tick_label_bg_alpha'],
                          linewidth=S['tick_label_edge_width']),
                zorder=7)

    # ── 过滤刻度 (水线以下，半透明) ──
    for s in filtered_scales:
        y = s.y_center
        ax.plot([tick_x_start, tick_x_end * 0.6], [y, y],
                color='#BDBDBD', linewidth=lw_tick * 0.5, linestyle=':',
                alpha=0.45, zorder=3)
        ax.text(tick_x_end * 0.6 + 5, y, f'{s.value:.1f}',
                fontsize=fs_label - 3, color='#BDBDBD', alpha=0.45,
                verticalalignment='center', zorder=3)

    # ── 绘制水线 (颜色统一, 透明标签) ──
    if waterline_y > 0:
        ax.axhline(y=waterline_y, color=WATERLINE_COLOR_BASELINE,
                   linewidth=lw_wl, linestyle='-',
                   alpha=0.9, zorder=8)
        wl_label_y = waterline_y - H * 0.02
        ax.text(W * 0.70, wl_label_y,
                'Waterline',
                fontsize=fs_wl, fontweight='bold',
                color=WATERLINE_COLOR_BASELINE,
                verticalalignment='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='none',
                          edgecolor='none', alpha=0.0),
                zorder=9)

    # ── 深度回归区域 ──
    if waterline_y > 0 and valid_scales:
        closest = max(valid_scales, key=lambda s: s.y_center)
        y_top = closest.y_center
        y_bot = waterline_y
        if y_bot > y_top:
            rect_zone = plt.Rectangle(
                (tick_x_start, y_top), tick_x_end - tick_x_start, y_bot - y_top,
                facecolor=REGRESSION_ZONE_COLOR_BASELINE, edgecolor='none',
                zorder=2)
            ax.add_patch(rect_zone)
            if y_bot - y_top > H * 0.03:
                mid_x = (tick_x_start + tick_x_end) / 2
                ax.annotate('', xy=(mid_x, y_bot),
                            xytext=(mid_x, y_top),
                            arrowprops=dict(arrowstyle='<->',
                                            color=WATERLINE_COLOR_BASELINE,
                                            lw=lw_arrow))

    # ── 深度结果信息框 ──
    depth_str = f'{depth:.4f} m' if depth is not None else 'Failed'
    gt_str = f'{gt_depth:.2f} m' if gt_depth is not None else 'N/A'

    lines = [f'Estimated: {depth_str}']
    lines.append(f'Ground Truth: {gt_str}')
    if depth is not None and gt_depth is not None:
        lines.append(f'|Error|: {abs(depth - gt_depth):.4f} m')

    info_text = '\n'.join(lines)
    ax.text(W * 0.98, H * 0.02, info_text,
            fontsize=fs_info, fontweight='bold', color=DEPTH_TEXT_COLOR,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                      edgecolor=DEPTH_TEXT_COLOR, alpha=S['info_box_bg_alpha'],
                      linewidth=2.0),
            zorder=12, linespacing=1.4)

    # 固定坐标范围，防止绘图元素超出图像边界
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')


def draw_scale_and_waterline_ours(
    image_rgb, seg_mask, result_dict, gt_depth=None, save_path=None
):
    """绘制 Ours (Global Grid Matching) 的最终刻度与水线可视化"""
    H, W = image_rgb.shape[:2]
    S = VIZ_STYLE
    fig_w = S['single_fig_width']
    fig_h = fig_w * H / W
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    _draw_ours_projection_panel(
        ax, image_rgb,
        scales=result_dict.get('scales', []),
        waterline_y=result_dict.get('waterline_y', -1),
        depth=result_dict.get('depth', None),
        gt_depth=gt_depth,
        nms_det_boxes=result_dict.get('nms_det_boxes', []),
        axis_info=result_dict.get('axis_info', None),
        waterline_xy=result_dict.get('waterline_xy', None),
        font_scale=1.0,
    )

    ax.set_title('Ours: Axis Projection + Scale & Waterline',
                 fontsize=S['title_fontsize'], fontweight='bold', pad=12)

    # 图例: Axis, Detected_Scale, Repair_Scale, Waterline
    legend_elements = [
        Line2D([0], [0], color=AXIS_COLOR, linewidth=4.0,
               linestyle='-', label='Axis'),
        Line2D([0], [0], color=SCALE_REAL_COLOR, linewidth=3.0,
               marker='o', markersize=S['tick_marker_size'] * 0.7,
               markeredgecolor='white',
               label='Detected_Scale'),
        Line2D([0], [0], color=SCALE_REPAIR_COLOR, linewidth=3.0,
               linestyle='--', marker='D', markersize=S['tick_marker_size'] * 0.65,
               markeredgecolor='white',
               label='Repair_Scale'),
        Line2D([0], [0], color=WATERLINE_COLOR_OURS, linewidth=4.0,
               label='Waterline'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9,
              edgecolor='gray', fontsize=S['legend_fontsize'], handlelength=2.5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=S['save_dpi'], bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def draw_scale_and_waterline_baseline(
    image_rgb, seg_mask, result_dict, gt_depth=None, save_path=None,
    det_boxes_xyxy=None,
):
    """绘制 Baseline (MTL-VDR) 的最终刻度与水线可视化"""
    H, W = image_rgb.shape[:2]
    S = VIZ_STYLE
    fig_w = S['single_fig_width']
    fig_h = fig_w * H / W
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    _draw_baseline_panel(
        ax, image_rgb,
        scales=result_dict.get('scales', []),
        waterline_y=result_dict.get('waterline_y', -1),
        depth=result_dict.get('depth', None),
        gt_depth=gt_depth,
        det_boxes_xyxy=det_boxes_xyxy,
        font_scale=1.0,
    )

    ax.set_title('Baseline: Y-Coordinate Scales & Waterline (No Projection)',
                 fontsize=S['title_fontsize'], fontweight='bold', pad=12)

    # 图例: Axis, Validated_Scale, Waterline
    legend_elements = [
        Line2D([0], [0], color=AXIS_COLOR, linewidth=4.0,
               linestyle='-', label='Axis'),
        Line2D([0], [0], color=SCALE_REAL_COLOR, linewidth=3.0,
               marker='o', markersize=S['tick_marker_size'] * 0.7,
               markeredgecolor='white',
               label='Validated_Scale'),
        Line2D([0], [0], color=WATERLINE_COLOR_BASELINE, linewidth=4.0,
               label='Waterline'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9,
              edgecolor='gray', fontsize=S['legend_fontsize'], handlelength=2.5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=S['save_dpi'], bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def draw_side_by_side_summary(
    image_rgb, ours_result, baseline_result, gt_depth, filename,
    save_path=None, det_boxes_xyxy=None,
    seg_mask=None, nms_boxes_xyxy=None, nms_class_names=None, nms_scores=None,
):
    """
    绘制两种算法的并排对比图
    
    左: Ours — 右: Baseline
    同时叠加显示检测与分割结果
    直观对比最终刻度位置、数量、水线位置和深度估计差异
    """
    H, W = image_rgb.shape[:2]
    S = VIZ_STYLE
    fig_w = S['summary_fig_width']
    panel_h = (fig_w / 2.0) * (H / W)
    fig_h = panel_h + 1.5
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, fig_h),
                                    gridspec_kw={'wspace': 0.08})

    # 左侧: Ours (主轴投影)
    _draw_ours_projection_panel(
        ax1, image_rgb,
        scales=ours_result.get('scales', []),
        waterline_y=ours_result.get('waterline_y', -1),
        depth=ours_result.get('depth', None),
        gt_depth=gt_depth,
        nms_det_boxes=ours_result.get('nms_det_boxes', []),
        axis_info=ours_result.get('axis_info', None),
        waterline_xy=ours_result.get('waterline_xy', None),
        font_scale=1.0,
        seg_mask=seg_mask,
        nms_boxes_xyxy=nms_boxes_xyxy,
        nms_class_names=nms_class_names,
        nms_scores=nms_scores,
    )
    ax1.set_title('Structure-Constrained Algorithm (Ours)', fontsize=S['title_fontsize'],
                   fontweight='bold', pad=10)

    # Ours 图例: Axis, Detected_Scale, Repair_Scale, Waterline, Detected Box, Segmentation Water
    det_color = S.get('det_box_color', DET_BOX_UNIFIED_COLOR)
    legend_ours = [
        Line2D([0], [0], color=AXIS_COLOR, linewidth=3.5, label='Axis'),
        Line2D([0], [0], color=SCALE_REAL_COLOR, linewidth=3,
               label='Detected_Scale'),
        Line2D([0], [0], color=SCALE_REPAIR_COLOR, linewidth=3, linestyle='--',
               label='Repair_Scale'),
        Line2D([0], [0], color=WATERLINE_COLOR_OURS, linewidth=3.5,
               label='Waterline'),
        Line2D([0], [0], color=det_color, linewidth=2.5,
               linestyle='-', label='Detected Box'),
        mpatches.Patch(facecolor=WATER_COLOR[:3], alpha=WATER_COLOR[3],
                       edgecolor=S.get('water_seg_edge_color', WATER_EDGE_COLOR),
                       label='Segmentation Water'),
    ]
    ax1.legend(handles=legend_ours, loc='lower right', framealpha=0.9,
               edgecolor='gray', fontsize=S['legend_fontsize'],
               handlelength=2.0)

    # 右侧: Baseline (Y坐标，实际检测位置)
    _draw_baseline_panel(
        ax2, image_rgb,
        scales=baseline_result.get('scales', []),
        waterline_y=baseline_result.get('waterline_y', -1),
        depth=baseline_result.get('depth', None),
        gt_depth=gt_depth,
        det_boxes_xyxy=det_boxes_xyxy,
        font_scale=1.0,
        seg_mask=seg_mask,
        nms_boxes_xyxy=nms_boxes_xyxy,
        nms_class_names=nms_class_names,
        nms_scores=nms_scores,
        ours_axis_info=ours_result.get('axis_info', None),
    )
    ax2.set_title('Geometric Heuristic Algorithm (Baseline)', fontsize=S['title_fontsize'],
                   fontweight='bold', pad=10)

    # Baseline 图例: Axis, Validated_Scale, Waterline, Detected Box, Segmentation Water
    legend_base = [
        Line2D([0], [0], color=AXIS_COLOR, linewidth=3.5, label='Axis'),
        Line2D([0], [0], color=SCALE_REAL_COLOR, linewidth=3,
               label='Validated_Scale'),
        Line2D([0], [0], color=WATERLINE_COLOR_BASELINE, linewidth=3.5,
               label='Waterline'),
        Line2D([0], [0], color=det_color, linewidth=2.5,
               linestyle='-', label='Detected Box'),
        mpatches.Patch(facecolor=WATER_COLOR[:3], alpha=WATER_COLOR[3],
                       edgecolor=S.get('water_seg_edge_color', WATER_EDGE_COLOR),
                       label='Segmentation Water'),
    ]
    ax2.legend(handles=legend_base, loc='lower right', framealpha=0.9,
               edgecolor='gray', fontsize=S['legend_fontsize'],
               handlelength=2.0)

    # 确保两个面板大小完全对齐
    for _ax in (ax1, ax2):
        _ax.set_xlim(0, W)
        _ax.set_ylim(H, 0)

    # ── 总标题: 展示对比数值 ──
    ours_d = ours_result.get('depth', None)
    base_d = baseline_result.get('depth', None)
    gt_str = f'GT: {gt_depth:.2f} m' if gt_depth is not None else 'GT: N/A'
    ours_str = f'Ours: {ours_d:.4f} m' if ours_d is not None else 'Ours: Failed'
    base_str = f'Baseline: {base_d:.4f} m' if base_d is not None else 'Baseline: Failed'
    err_parts = []
    if ours_d is not None and gt_depth is not None:
        err_parts.append(f'Ours |Err|={abs(ours_d - gt_depth):.4f} m')
    if base_d is not None and gt_depth is not None:
        err_parts.append(f'Baseline |Err|={abs(base_d - gt_depth):.4f} m')
    err_str = '  |  '.join(err_parts) if err_parts else ''

    suptitle = f'{filename}    {gt_str}  |  {ours_str}  |  {base_str}'
    if err_str:
        suptitle += f'\n{err_str}'
    fig.suptitle(suptitle, fontsize=S['suptitle_fontsize'], fontweight='bold', y=1.03)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=S['save_dpi'], bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


# ============================================================================
# 主函数
# ============================================================================

def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("船舶吃水深度算法对比可视化")
    print("=" * 70)
    print(f"配置文件: {args.config_file}")
    print(f"模型权重: {args.weights}")
    print(f"数据目录: {args.data_dir}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 70)

    # 加载模型
    cfg = setup_cfg(args)
    print("\n正在加载模型...")
    predictor = MultiTaskPredictor(cfg)
    print("模型加载完成！\n")

    # 图像路径
    image_dir = os.path.join(args.data_dir, "images", args.split)
    image_paths = sorted(
        glob.glob(os.path.join(image_dir, "*.jpg")) +
        glob.glob(os.path.join(image_dir, "*.png"))
    )
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    print(f"共 {len(image_paths)} 张测试图像")

    # 加载深度真值
    depth_csv = os.path.join(args.data_dir, f"{args.split}_draft_values.csv")
    depth_map = load_depth_csv(depth_csv)
    print(f"加载了 {len(depth_map)} 条深度标注\n")

    # 初始化算法
    depth_estimator = StructureConstrainedVesselDraftDepthEstimation(
        class_names=FINAL_DET_CLASSES,
        water_class_id=1,
        min_confidence=args.depth_min_confidence,
    )
    baseline_estimator = BaselineDepthEstimator(
        class_names=FINAL_DET_CLASSES,
        water_class_id=1,
        min_confidence=args.depth_min_confidence,
    )

    # 统计
    stats = {'total': 0, 'ours_success': 0, 'baseline_success': 0,
             'ours_errors': [], 'baseline_errors': []}

    # ====== 逐图像处理 ======
    for img_path in tqdm(image_paths, desc="生成可视化"):
        filename = os.path.basename(img_path)
        filename_no_ext = os.path.splitext(filename)[0]

        # 读取图像
        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            print(f"  [WARN] 无法读取: {img_path}")
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = image_bgr.shape[:2]

        # 真值深度
        gt_depth = depth_map.get(filename_no_ext, None)

        # 模型推理
        outputs = predictor(image_bgr)
        preds = extract_predictions(outputs, img_h, img_w)

        # 创建该图像的输出子目录
        img_out_dir = output_dir / filename_no_ext
        img_out_dir.mkdir(parents=True, exist_ok=True)

        # ========================
        # Step 1: 预处理后的检测与分割 (两个算法共用相同的模型输出, NMS去重逻辑基本一致)
        # ========================
        kept_boxes, kept_labels, kept_scores, kept_cnames = cross_class_nms(
            preds['boxes'], preds['labels'], preds['scores'],
            FINAL_DET_CLASSES, iou_thresh=NMS_IOU_THRESHOLD,
            min_conf=args.depth_min_confidence,
        )

        # 两种算法共享检测+分割可视化(NMS后结果一致)
        draw_detection_and_segmentation(
            image_rgb, preds['seg_mask'],
            kept_boxes, kept_cnames, kept_scores,
            title='Detection & Segmentation (After NMS)',
            gt_depth=gt_depth,
            save_path=str(img_out_dir / 'step1_detection_segmentation.png'),
        )

        # ========================
        # Step 2: Ours — 刻度与水线可视化
        # ========================
        ours_result = run_ours_with_internals(
            depth_estimator, preds['boxes'], preds['labels'],
            preds['scores'], preds['seg_mask'],
        )

        draw_scale_and_waterline_ours(
            image_rgb, preds['seg_mask'], ours_result,
            gt_depth=gt_depth,
            save_path=str(img_out_dir / 'step2_ours_scale_waterline.png'),
        )

        # ========================
        # Step 3: Baseline — 刻度与水线可视化
        # ========================
        baseline_result = run_baseline_with_internals(
            baseline_estimator, preds['boxes'], preds['labels'],
            preds['scores'], preds['seg_mask'],
            FINAL_DET_CLASSES, args.depth_min_confidence,
        )

        draw_scale_and_waterline_baseline(
            image_rgb, preds['seg_mask'], baseline_result,
            gt_depth=gt_depth,
            save_path=str(img_out_dir / 'step3_baseline_scale_waterline.png'),
            det_boxes_xyxy=kept_boxes,
        )

        # ========================
        # Step 4 (可选): 并排对比总结图
        # ========================
        draw_side_by_side_summary(
            image_rgb, ours_result, baseline_result,
            gt_depth, filename,
            save_path=str(img_out_dir / 'comparison_summary.png'),
            det_boxes_xyxy=kept_boxes,
            seg_mask=preds['seg_mask'],
            nms_boxes_xyxy=kept_boxes,
            nms_class_names=kept_cnames,
            nms_scores=kept_scores,
        )

        # 统计
        stats['total'] += 1
        if ours_result['depth'] is not None:
            stats['ours_success'] += 1
            if gt_depth is not None:
                stats['ours_errors'].append(abs(ours_result['depth'] - gt_depth))
        if baseline_result['depth'] is not None:
            stats['baseline_success'] += 1
            if gt_depth is not None:
                stats['baseline_errors'].append(abs(baseline_result['depth'] - gt_depth))

    # ====== 打印统计 ======
    print("\n" + "=" * 70)
    print("可视化生成完毕")
    print("=" * 70)
    print(f"总图像数:         {stats['total']}")
    print(f"Ours 成功:        {stats['ours_success']}/{stats['total']}")
    print(f"Baseline 成功:    {stats['baseline_success']}/{stats['total']}")
    if stats['ours_errors']:
        print(f"Ours MADDE:       {np.mean(stats['ours_errors']):.4f} m")
    if stats['baseline_errors']:
        print(f"Baseline MADDE:   {np.mean(stats['baseline_errors']):.4f} m")
    print(f"\n输出目录: {output_dir}")
    print("每张图像生成 4 张可视化图:")
    print("  1. step1_detection_segmentation.png  — NMS后检测与分割结果")
    print("  2. step2_ours_scale_waterline.png    — Ours: 刻度与水线提取")
    print("  3. step3_baseline_scale_waterline.png — Baseline: 刻度与水线提取")
    print("  4. comparison_summary.png            — 两种算法并排对比")


if __name__ == "__main__":
    main()
