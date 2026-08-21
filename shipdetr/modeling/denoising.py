"""
Contrastive Denoising (CDN) Training for ShipDETR

CDN 是 RT-DETR/DINO 用于稳定训练的核心技术：
1. 对 GT boxes 添加噪声构造去噪查询
2. 每组查询包含正样本（小噪声）和负样本（大噪声）
3. 去噪查询直接与 GT 匹配，不需要匈牙利匹配
4. 使用 Attention Mask 防止信息泄漏

参考: RT-DETR (lyuwenyu/RT-DETR)
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional


def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    """将 (cx, cy, w, h) 格式转换为 (x1, y1, x2, y2) 格式"""
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x: torch.Tensor) -> torch.Tensor:
    """将 (x1, y1, x2, y2) 格式转换为 (cx, cy, w, h) 格式"""
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """逆 Sigmoid 函数"""
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


def get_contrastive_denoising_training_group(
    targets: List[Dict[str, torch.Tensor]],
    num_classes: int,
    num_queries: int,
    class_embed: nn.Module,
    num_denoising: int = 100,
    label_noise_ratio: float = 0.5,
    box_noise_scale: float = 1.0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict]]:
    """
    生成 Contrastive Denoising Training 的查询和 Attention Mask
    
    CDN 的核心思想：
    1. 将 GT boxes 复制多组，每组包含正样本和负样本
    2. 正样本：对 GT 添加小噪声，模型应该恢复原始 GT
    3. 负样本：对 GT 添加大噪声，推到 box 外部，模型应该预测为背景
    4. 使用 Attention Mask 防止不同组之间的信息泄漏
    
    Args:
        targets: GT 列表，每个元素包含 'boxes' 和 'labels'
        num_classes: 类别数
        num_queries: 正常 Query 数量（用于计算 attention mask 大小）
        class_embed: 类别嵌入层 (nn.Embedding)
        num_denoising: 去噪查询的目标数量
        label_noise_ratio: 标签噪声比例
        box_noise_scale: 边界框噪声缩放因子
    
    Returns:
        denoising_class: [B, num_dn, C] 去噪类别查询（已经过 embedding）
        denoising_bbox_unact: [B, num_dn, 4] 去噪边界框（逆 sigmoid 空间）
        attn_mask: [num_dn + num_queries, num_dn + num_queries] 注意力掩码
        dn_meta: 去噪元数据，包含匹配信息
    """
    if num_denoising <= 0:
        return None, None, None, None
    
    # 获取每个样本的 GT 数量
    num_gts = [len(t['labels']) for t in targets]
    device = targets[0]['labels'].device
    
    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, None, None, None
    
    # 计算组数：每组包含 max_gt_num 个正样本和 max_gt_num 个负样本
    num_group = num_denoising // max_gt_num
    num_group = 1 if num_group == 0 else num_group
    
    bs = len(num_gts)
    
    # 初始化输入查询
    # 使用 num_classes 作为 padding 值（表示无效/背景类）
    input_query_class = torch.full([bs, max_gt_num], num_classes, dtype=torch.int64, device=device)
    input_query_bbox = torch.zeros([bs, max_gt_num, 4], device=device)
    pad_gt_mask = torch.zeros([bs, max_gt_num], dtype=torch.bool, device=device)
    
    # 填充 GT 信息
    for i in range(bs):
        num_gt = num_gts[i]
        if num_gt > 0:
            input_query_class[i, :num_gt] = targets[i]['labels']
            input_query_bbox[i, :num_gt] = targets[i]['boxes']
            pad_gt_mask[i, :num_gt] = True
    
    # 每组包含正样本和负样本
    # 复制为 2 * num_group 份（前一半是正样本，后一半是负样本）
    input_query_class = input_query_class.tile([1, 2 * num_group])  # [B, max_gt_num * 2 * num_group]
    input_query_bbox = input_query_bbox.tile([1, 2 * num_group, 1])  # [B, max_gt_num * 2 * num_group, 4]
    pad_gt_mask = pad_gt_mask.tile([1, 2 * num_group])  # [B, max_gt_num * 2 * num_group]
    
    # 创建正负样本掩码
    # 每组中前 max_gt_num 个是正样本，后 max_gt_num 个是负样本
    negative_gt_mask = torch.zeros([bs, max_gt_num * 2, 1], device=device)
    negative_gt_mask[:, max_gt_num:] = 1  # 后半部分是负样本
    negative_gt_mask = negative_gt_mask.tile([1, num_group, 1])  # [B, max_gt_num * 2 * num_group, 1]
    positive_gt_mask = 1 - negative_gt_mask
    
    # 计算正样本的索引（用于后续损失计算）
    positive_gt_mask_squeezed = positive_gt_mask.squeeze(-1) * pad_gt_mask  # [B, num_dn]
    dn_positive_idx = torch.nonzero(positive_gt_mask_squeezed)[:, 1]  # 正样本在 num_dn 维度的索引
    dn_positive_idx = torch.split(dn_positive_idx, [n * num_group for n in num_gts])
    
    # 总的去噪查询数量
    num_dn = int(max_gt_num * 2 * num_group)
    
    # 添加标签噪声
    if label_noise_ratio > 0:
        # 随机将一些标签替换为其他类别
        mask = torch.rand_like(input_query_class, dtype=torch.float) < (label_noise_ratio * 0.5)
        new_label = torch.randint_like(input_query_class, 0, num_classes)
        input_query_class = torch.where(mask & pad_gt_mask, new_label, input_query_class)
    
    # 添加边界框噪声
    if box_noise_scale > 0:
        known_bbox = box_cxcywh_to_xyxy(input_query_bbox)
        
        # 噪声大小与 box 尺寸成正比
        diff = torch.tile(input_query_bbox[..., 2:] * 0.5, [1, 1, 2]) * box_noise_scale  # [B, num_dn, 4]
        
        # 随机方向
        rand_sign = torch.randint_like(input_query_bbox, 0, 2) * 2.0 - 1.0  # -1 or 1
        
        # 随机幅度
        # 正样本：噪声在 box 内部 (rand_part < 1)
        # 负样本：噪声推到 box 外部 (rand_part > 1)
        rand_part = torch.rand_like(input_query_bbox)
        rand_part = (rand_part + 1.0) * negative_gt_mask + rand_part * (1 - negative_gt_mask)
        rand_part *= rand_sign
        
        known_bbox = known_bbox + rand_part * diff
        known_bbox = known_bbox.clamp(min=0.0, max=1.0)
        input_query_bbox = box_xyxy_to_cxcywh(known_bbox)
        input_query_bbox_unact = inverse_sigmoid(input_query_bbox)
    else:
        input_query_bbox_unact = inverse_sigmoid(input_query_bbox)
    
    # 将类别索引转换为嵌入向量
    # 对于 padding 位置（num_classes），我们使用零向量
    # 创建一个安全的索引，将 num_classes 映射到 0（后续会被 mask 掉）
    safe_class_idx = input_query_class.clamp(max=num_classes - 1)
    input_query_class_embed = class_embed(safe_class_idx)  # [B, num_dn, C]
    
    # 对于 padding 位置，将嵌入设为零
    padding_mask = (input_query_class == num_classes).unsqueeze(-1)  # [B, num_dn, 1]
    input_query_class_embed = input_query_class_embed * (~padding_mask).float()
    
    # =========================================================================
    # 构建 Attention Mask
    # =========================================================================
    # 规则：
    # 1. 正常 Query 不能看到去噪 Query
    # 2. 同一组内的去噪 Query 可以互相看到
    # 3. 不同组的去噪 Query 不能互相看到
    
    tgt_size = num_dn + num_queries
    attn_mask = torch.full([tgt_size, tgt_size], False, dtype=torch.bool, device=device)
    
    # 正常 Query 不能看到去噪 Query
    attn_mask[num_dn:, :num_dn] = True
    
    # 不同组的去噪 Query 不能互相看到
    for i in range(num_group):
        start_i = max_gt_num * 2 * i
        end_i = max_gt_num * 2 * (i + 1)
        
        if i == 0:
            # 第一组不能看到后面的组
            attn_mask[start_i:end_i, end_i:num_dn] = True
        if i == num_group - 1:
            # 最后一组不能看到前面的组
            attn_mask[start_i:end_i, :start_i] = True
        else:
            # 中间组不能看到前后的组
            attn_mask[start_i:end_i, end_i:num_dn] = True
            attn_mask[start_i:end_i, :start_i] = True
    
    # 返回结果
    dn_meta = {
        "dn_positive_idx": dn_positive_idx,  # 每个样本的正样本索引
        "dn_num_group": num_group,
        "dn_num_split": [num_dn, num_queries],  # 用于分离去噪输出和正常输出
    }
    
    return input_query_class_embed, input_query_bbox_unact, attn_mask, dn_meta


def get_dn_matched_indices(
    dn_meta: Dict,
    targets: List[Dict[str, torch.Tensor]],
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    获取去噪查询的匹配索引
    
    与匈牙利匹配不同，去噪查询的匹配是预先确定的：
    - 每个去噪查询直接对应一个 GT
    
    Args:
        dn_meta: get_contrastive_denoising_training_group 返回的元数据
        targets: GT 列表
    
    Returns:
        匹配索引列表: [(dn_idx, gt_idx), ...]
    """
    dn_positive_idx = dn_meta["dn_positive_idx"]
    dn_num_group = dn_meta["dn_num_group"]
    
    num_gts = [len(t['labels']) for t in targets]
    device = targets[0]['labels'].device
    
    dn_match_indices = []
    
    for i, num_gt in enumerate(num_gts):
        if num_gt > 0:
            # 每个 GT 在每组中都有一个对应的去噪查询
            gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)
            gt_idx = gt_idx.tile([dn_num_group])  # 复制 num_group 次
            
            assert len(dn_positive_idx[i]) == len(gt_idx), \
                f"dn_positive_idx[{i}] length {len(dn_positive_idx[i])} != gt_idx length {len(gt_idx)}"
            
            dn_match_indices.append((dn_positive_idx[i], gt_idx))
        else:
            dn_match_indices.append((
                torch.zeros(0, dtype=torch.int64, device=device),
                torch.zeros(0, dtype=torch.int64, device=device)
            ))
    
    return dn_match_indices
