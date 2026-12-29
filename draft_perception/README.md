# 水尺双任务感知模型

`RFMultiTask` 是项目默认的第二阶段模型。字符和水体共享 RF-DETR Nano 骨干与两层解码器。模型输出字符类别、检测框和水域掩码，后续读数算法从水域上缘提取水线。

## 共享解码器

```mermaid
flowchart LR
    A[水尺裁图] --> B[DINOv2-S/16 与 P4 投影]
    B --> C[100 个字符查询]
    C --> D[两层共享解码器]
    W[1 个水体查询] --> D
    B -->|交叉注意力| D
    D -->|字符| E[分类头]
    D -->|字符| F[框回归头]
    D -->|水体| G[掩码向量]
    B --> H[像素特征图]
    G --> I[逐像素内积与上采样]
    H --> I
    I --> J[水域掩码]
```

1. 100 个字符查询沿用 Nano 的两阶段框提议。额外的可学习水体查询以整张裁图为参考区域，避免采样范围局限在小字符框中。
2. 101 个查询共同做自注意力，再通过同一套可变形交叉注意力读取 P4。字符分类、框回归和匈牙利匹配只使用字符查询。水体是一个二值语义区域，同一张图上的所有水体像素共用一个查询。
3. 掩码头将最后一层水体查询投影为 16 维向量。P4 经卷积和 PixelShuffle 生成步长为 4 的 16 通道像素特征图。每个像素与该向量做内积得到水域分数，再双线性插值到输入尺寸。BCE 和 Dice 损失通过水体查询回传到两层解码器。

## 独立使用

`draft_perception/` 可单独复制到其他工程。网络和权重加载只依赖 PyTorch 与标准库，图像预测另需 NumPy 和 OpenCV。运行时不下载模型或访问外部仓库。移植时保留 [RF-DETR 授权与来源](../THIRD_PARTY.md)。

```python
import torch
from draft_perception import CLASS_NAMES, IMAGE_HW, RFMultiTask

model = RFMultiTask.from_checkpoint("checkpoints/draft_perception_shared.pt").eval()
with torch.inference_mode():
    output = model(torch.rand(1, 3, *IMAGE_HW))
    scores, labels = output["pred_logits"].sigmoid().max(-1)
    water = output["mask_logits"] > 0
```

输入为 RGB 浮点张量，范围 [0, 1]，默认高 512、宽 256，模型内完成归一化。字符顺序为 `0 1 2 3 4 6 8 M`。整米标记 M 独立成类。输入图像需等比缩放并居中填充。命令行预测会自动完成预处理、还原原图坐标及阈值过滤。

| 输出 | 默认形状 | 含义 |
| --- | --- | --- |
| `pred_logits` | B × 100 × 8 | 每个查询的八类分数，使用 sigmoid |
| `pred_boxes` | B × 100 × 4 | 画布坐标系中的归一化中心 x、y、宽、高 |
| `mask_logits` | B × 512 × 256 | 水域原始分数，先去除填充并插值回原图，再按大于零二值化 |
| `aux_outputs` | 两组预测 | 第一层解码结果和编码器提议，供训练监督 |

```bash
conda run -n draftformer python -m draft_perception.predict \
  --weights ./checkpoints/draft_perception_shared.pt \
  --input ./data/public_reading_multitask_original/images/test \
  --output-dir ./output/perception_predictions --score-thresh 0.3
```

支持单张图和目录，可传 `--device cpu` 或 `--device cuda`。每张图生成带检测置信度的 LabelMe JSON 和叠加预览。原尺寸二值掩码可通过 `draft_perception.predict.Predictor` 返回值的 `water` 读取。JSON 只记录外轮廓。

## 训练和权重

- `RFMultiTask()` 默认使用共享解码器。使用 `RFMultiTask(weights="checkpoints/pretrained/rf-detr-nano.pth")` 从 [Nano COCO 权重](https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth) 初始化，重新训练字符分类层、水体查询和掩码头。
- `RFMultiTask.from_checkpoint(path)` 依据权重中是否含水体查询自动选择结构，可直接恢复各自的 `best.pt` 或 `last.pt`。原 Nano 权重继续使用独立的 P4 水域头。新结构需单独训练。可通过 `model.shared_decoder` 核对当前加载的结构。
- 训练与评测使用本仓库的 [draft_bench](../draft_bench/README.md)。下方命令只使用公开训练集与验证集。额外传 `--hybrid ./data/hybrid_reading` 才执行公开和自采测试。保留所有公开图像，排除标注含字符 5 的整张自采图。自采图不参与训练或选模。

```bash
bash scripts/run_train.sh --epochs 30 --batch 16
```

训练脚本优先查找 `./data/public_reading_multitask_original`，找不到时查找 `$HOME/data/public_reading_multitask_original`。可用 `--public` 指定其他位置。

最佳权重保存为 `output/draft_perception/rf_shared/best.pt`，可直接传给预测命令或三阶段 Demo 的 `--stage2-weights`。断点恢复加 `--resume`。复现旧模型使用 `RFMultiTask(shared_decoder=False)` 或训练参数 `--models rf`。同一训练计划下对照两版可用 `--models rf_shared rf --output ./output/decoder_comparison`。独立实现的随机初始化顺序与早期外部实现有差异，使用相同种子从 COCO 重新训练也可能得到不同结果。

## 代码分工

| 文件 | 内容 |
| --- | --- |
| [model.py](model.py) | 模型入口、输入归一化、双任务前向 |
| [backbone.py](backbone.py) | DINOv2-S/16 窗口注意力与 P4 投影 |
| [decoder.py](decoder.py) | 字符提议、水体查询、两层共享解码、字符分类与框回归 |
| [heads.py](heads.py) | 水体查询驱动的掩码头和原版 P4 水域头 |
| [weights.py](weights.py) | COCO 初始化、位置编码插值、原有权重键名映射 |
| [geometry.py](geometry.py)、[predict.py](predict.py) | 推理预处理、坐标还原、预测与导出 |
