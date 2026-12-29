# 水尺字符与水体实例分割

默认模型 `RFDETRSegNano` 以 [RF-DETR-Seg Nano](https://rfdetr.roboflow.com/latest/learn/inference/segmentation/) 为基础。60 个查询使用同一套解码器、分类头、检测框头和掩码头。每个查询都可预测任一字符或水体。类别由分类分数决定，查询编号只在当前图内标识实例。

```mermaid
flowchart LR
    A[水尺裁图] --> B[DINOv2-S/12 与特征投影]
    B --> C[60 个查询]
    C --> D[两层共享解码器]
    B -->|交叉注意力| D
    D --> E[分类头]
    D --> F[框回归头]
    D --> G[掩码头]
    B -->|步长 4 的像素特征| G
    E --> H[按查询编号关联实例]
    F --> H
    G --> H
```

## 训练与标记

- 字符按原检测框逐个生成填满的矩形掩码。左上角向下取整，右下角向上取整，右、下边界不包含在内。框重叠时保留每个实例的完整区域。字符掩码指标衡量矩形区域的重合程度，无法衡量笔画轮廓精度。
- 水体使用原水域多边形生成掩码，从前景像素取得外接框。缺水体标注时只生成字符目标。所有实例的掩码均忽略填充区域。
- 每层按相同的分类、框回归和掩码代价做匈牙利匹配。编码器提议只监督类别和框。后续吃水算法使用类别区分字符与水体，从水域上缘提取水线。

| 模型类别 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 标记 | 0 | 1 | 2 | 3 | 4 | 6 | 8 | M | water |

上表是模型内部词表。原混合数据的字符检测 ID 8 表示字符 5。数据加载器先按原标注排除含字符 5 的自采图，再为水体分配模型类别。自采数据仅用于测试。

训练前将 [Seg Nano COCO 权重](https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth) 放到 `checkpoints/pretrained/rf-detr-seg-nano.pt`。在仓库根目录执行以下命令，只读取公开训练集和验证集。

```bash
bash scripts/run_train.sh --epochs 120 --batch 16
```

新训练默认使用两层解码器和两个对应的掩码细化模块。加载 COCO 权重时先完整初始化四层模型，再保留前两层和对应的掩码模块。这样相同种子和输入尺寸下两种深度的公共参数初始值一致，包括新建的分类头。复现原四层配置可用 `--seg-depth 4 --seg-height 384` 或 `RFDETRSegNano(depth=4, hw=(384, 192))`。推理时 `from_checkpoint` 从训练权重自动识别层数和输入尺寸。

脚本优先查找 `./data/public_reading_multitask_original`，其次查找 `$HOME/data/public_reading_multitask_original`。可用 `--public` 和 `--output` 指定路径。恢复同一实验加 `--resume`。数据划分、训练和评测细节见 [draft_bench](../draft_bench/README.md)。

## 推理与读数接口

默认最佳权重为 `output/draft_perception/rf_seg/best.pt`，可直接传给裁图预测或三阶段 Demo 的 `--stage2-weights`。以下示例将该文件保存在 `checkpoints/draft_perception_seg.pt` 后使用。

```bash
conda run -n draftformer python -m draft_perception.predict \
  --weights ./checkpoints/draft_perception_seg.pt \
  --input ./data/public_reading_multitask_original/images/val \
  --output-dir ./output/perception_predictions --score-thresh 0.3
```

每张裁图输出三份同名文件。NPZ 保存完整实例，JSON 兼容现有读数脚本，JPG 显示叠加预览。

| NPZ 字段 | 含义 |
| --- | --- |
| `query_ids` | 保留下来的原始查询编号，范围 0 至 59，跨帧不保证相同 |
| `labels`、`class_names` | 各实例的类别 ID 和完整类别词表 |
| `scores`、`boxes` | 置信度和原图像素坐标系下的 xyxy 框 |
| `masks` | 形状为 K × H × W 的原图布尔掩码，与框一一对应 |

LabelMe JSON 用 `group_id` 关联同一查询的字符框和掩码轮廓。水体在 JSON 中仅输出多边形，避免读数器把外接框填成水域。NPZ 保留所有类别的框和逐像素掩码，包括空掩码。

```python
from pathlib import Path
from draft_perception.predict import Predictor

predict = Predictor("checkpoints/draft_perception_seg.pt", device="cpu")
result = predict(Path("crop.jpg"))
objects = result.instances
names = result.names        # 送入读数器的字符名称
boxes = result.boxes        # 相应字符框
scores = result.scores
water = result.water        # 所有保留的 water 掩码的并集，无水体时全为 False
```

## 独立网络

网络只依赖 PyTorch，裁图推理另需 NumPy 和 OpenCV。无需安装外部 RF-DETR 包，运行时不下载权重。移植代码时保留[来源与许可证](../THIRD_PARTY.md)。

```python
import torch
from draft_perception import RFDETRSegNano

model = RFDETRSegNano.from_checkpoint("checkpoints/draft_perception_seg.pt").eval()
with torch.inference_mode():
    output = model(torch.rand(1, 3, *model.hw))
```

默认输入与两个检测版 Nano 一致，为高 512、宽 256 的 RGB 浮点张量，范围 [0, 1]。推理时等比缩放、居中填充。模型归一化后仅在骨干内向下补 4 行、向右补 8 列，形成 43×22 个完整的 12×12 图块。模型将各层检测框换算回输入画布，掩码分支在细化前裁去内部补边。调用方无需额外补边或修正坐标。

| 输出 | 默认形状 | 含义 |
| --- | --- | --- |
| `pred_logits` | B × 60 × 9 | 对每个查询取 sigmoid 后最高分类分数和类别 |
| `pred_boxes` | B × 60 × 4 | 画布上的归一化中心 x、y、宽、高 |
| `pred_masks` | B × 60 × 128 × 64 | 掩码原始分数，恢复画布、移除填充、插值回原图后按大于零二值化 |
| `aux_outputs` | 2 组 | 第一层解码结果和编码器提议，中间层掩码只在训练时生成。四层版有 4 组辅助输出 |

[model.py](model.py) 负责模型组装与断点恢复，[backbone.py](backbone.py)、[decoder.py](decoder.py) 和 [segmentation.py](segmentation.py) 分别实现骨干、解码器与实例掩码头。[weights.py](weights.py) 迁移 COCO 权重。[geometry.py](geometry.py) 和 [predict.py](predict.py) 负责图像坐标和结果导出。

早期 Nano 的独立水域头和专用水体查询版本由 `RFMultiTask` 保留。推理自动识别旧权重，旧模型的 `result.instances` 为 `None`。训练实例分割模型需使用 Seg Nano 对应的预训练文件。
