# 水尺双任务感知模型

`RFMultiTask` 是项目默认的第二阶段模型。它对一张水尺裁图只运行一次 RF-DETR Nano 骨干，字符解码器和水域分割头直接共享 P4 特征。模型预测水域，后续读数算法从水域上缘提取水线。

## 独立使用

`draft_perception/` 可单独复制到其他工程。网络和权重加载只依赖 PyTorch 与标准库，图像预测另需 NumPy 和 OpenCV。运行时不下载模型或访问外部仓库。移植时保留 [RF-DETR 授权与来源](../THIRD_PARTY.md)。

```python
import torch
from draft_perception import CLASS_NAMES, IMAGE_HW, RFMultiTask

model = RFMultiTask.from_checkpoint("checkpoints/draft_perception.pt").eval()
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
  --weights ./checkpoints/draft_perception.pt \
  --input ./data/public_reading_multitask_original/images/test \
  --output-dir ./output/perception_predictions --score-thresh 0.3
```

支持单张图和目录，可传 `--device cpu` 或 `--device cuda`。每张图生成带检测置信度的 LabelMe JSON 和叠加预览。原尺寸二值掩码可通过 `draft_perception.predict.Predictor` 返回值的 `water` 读取。JSON 只记录外轮廓。

## 训练和权重

- `RFMultiTask()` 在本地随机初始化。使用 `RFMultiTask(weights="checkpoints/pretrained/rf-detr-nano.pth")` 从 [Nano COCO 权重](https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth) 初始化，重新训练字符分类层和水域头。
- `RFMultiTask.from_checkpoint(path)` 直接恢复已训练的八类双任务模型。兼容第一轮对照实验的 `rf/best.pt`、`rf/last.pt` 和新格式权重，无需再准备 COCO 文件。旧格式默认使用 512×256。
- 训练与评测使用本仓库的 [draft_bench](../draft_bench/README.md)。下方命令只使用公开训练集与验证集。额外传 `--hybrid ./data/hybrid_reading` 才执行公开和自采测试。保留所有公开图像，排除标注含字符 5 的整张自采图。自采图不参与训练或选模。

```bash
bash scripts/run_train.sh --epochs 30 --batch 16
```

训练脚本优先查找 `./data/public_reading_multitask_original`，找不到时查找 `$HOME/data/public_reading_multitask_original`。可用 `--public` 指定其他位置。

最佳权重保存为 `output/draft_perception/rf/best.pt`，可直接传给预测命令或三阶段 Demo 的 `--stage2-weights`。默认使用固定八类和 100 个查询。断点恢复加 `--resume`。独立实现的随机初始化顺序与早期外部实现有差异，使用相同种子从 COCO 重新训练也可能得到不同结果。

## 代码分工

| 文件 | 内容 |
| --- | --- |
| [model.py](model.py) | 模型入口、输入归一化、双任务前向 |
| [backbone.py](backbone.py) | DINOv2-S/16 窗口注意力与 P4 投影 |
| [decoder.py](decoder.py) | 两阶段提议、两层解码、可变形注意力、字符分类与框回归 |
| [heads.py](heads.py) | 深度卷积与 PixelShuffle 水域分割头 |
| [weights.py](weights.py) | COCO 初始化、位置编码插值、原有权重键名映射 |
| [geometry.py](geometry.py)、[predict.py](predict.py) | 推理预处理、坐标还原、预测与导出 |
