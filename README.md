# ShipDraft

[English](README_EN.md)

从水尺裁图估计船舶吃水深度。主模型使用 **RF-DETR-Seg Nano**，训练和推理的输入均为 **512 × 256（高 × 宽）**。60 个查询共享两层解码器，每个查询同时输出类别、边界框和实例掩码。字符和水体由类别区分。推理时将结果还原到原图坐标，再用结构约束算法计算吃水深度。

## 目录

| 路径 | 用途 |
| --- | --- |
| [shipdraft/vision/](shipdraft/vision/) | 主模型、预训练权重导入 |
| [shipdraft/](shipdraft/) | 数据、训练、推理、评估和[吃水算法](shipdraft/algorithm.py) |
| [archive/](archive/) | 独立的对比模型和消融实验，新实验的代码也放在这里 |
| [checkpoints/](checkpoints/README.md) | 本地预训练权重和选定的模型权重 |
| `runs/` | 每次实验的设置、检查点和结果，仅保存在本地 |
| `shipdetr/`、`tools/`、`tests/` | 区域定位、辅助工具和测试 |
| `docs/` | 本地文档 |

## 环境和权重

在仓库根目录使用 Python 3.11 或更高版本，先安装与本机 CUDA 匹配的 PyTorch 和 torchvision。训练和整套评估使用支持 BF16 的 CUDA 设备。单图和目录推理也支持 CPU。主模型直接使用本仓库的 PyTorch 实现，无需安装 RF-DETR。区域定位、历史工具和归档实验可能另需 Detectron2 等依赖。

```bash
conda run -n draftformer python -m pip install -r requirements.txt
```

训练默认从 `checkpoints/pretrained/rf-detr-seg-nano.pt` 初始化。推理和独立评估默认加载 `checkpoints/draft_perception_seg.pt`。使用 `--weights` 可以分别指定对应的权重，详见[权重说明](checkpoints/README.md)。

## 数据

默认根目录为 `~/data/shipdraft`，可用 `--data` 指定同时包含两个数据集的上级目录。每幅原图和同名的 LabelMe JSON 放在一起。例如 `MLT-VDR/test/VDR_0.jpg` 对应 `MLT-VDR/test/VDR_0.json`。

| 相对目录 | 图像数 | 有吃水真值 | 用途 |
| --- | ---: | ---: | --- |
| `MLT-VDR/train/` | 966 | 908 | 视觉模型训练 |
| `MLT-VDR/val/` | 107 | 102 | 验证与选模 |
| `MLT-VDR/test/` | 45 | 44 | 公开测试，结果目录为 `test/` |
| `PLC/` | 889 | 889 | 平陆运河复核版独立测试，结果目录为 `field/` |

公开集保留原始划分和全部样本，重复图像只记录在实验清单中。PLC 只在测试时读取。主模型的训练与选模均不使用吃水真值。

- JSON 的 `imagePath` 为同目录下的原图文件名，`imageData` 为 `null`，图像尺寸和坐标均按原图记录。
- `shapes` 中的字符为 `0 1 2 3 4 6 8 M`，类型为 `rectangle`。加载时独立填充每个框生成字符掩码。水体使用标签 `water` 和类型 `polygon`。缺少水体标注时保留字符监督。
- 顶层字段 `"draft depth"` 存放以米为单位的数值。原记录为空时保留 `null`，计算读数指标时跳过该真值。
- 复核版 `PLC/` 把整米标记 `M` 标为 `0`。评估字符框和实例掩码时将两者合并为 `0`，在指标中记录 `character_aliases`。吃水读数器和逐图 NPZ 保留原始预测类别。
- 旧版 `PLC/test/` 和公开集分别评价 `M` 与 `0`。旧版按 `source_split` 恢复原测试顺序。两版 PLC 图片不能同时放在同一数据根目录下。

日常训练与评估直接加载 JSON。仅从旧格式重建数据时使用[转换脚本](shipdraft/convert.py)。它核对公开图像和混合数据中的同名图像，读取原 YOLO 标注和读数表，将成对的图片与 JSON 写入新目录。目标数据集非空时拒绝覆盖。

```bash
conda run -n draftformer python -m shipdraft.convert \
  --public ~/data/public_reading_multitask_original --hybrid ~/data/hybrid_reading \
  --destination ~/data/shipdraft
```

## 结构约束读数

[默认读数器](shipdraft/algorithm.py) 接收原图坐标下的字符框、类别、置信度和水体掩码。适用于大致竖直、向下每格递减 0.2 m 的双字符公制水尺，支持一位整数，刻度范围为 0.2 至 9.8 m。视觉模型能识别的字符仍受训练词表限制。

1. 按字符中心纵坐标和字高分行。默认置信度至少 0.30 的框可以建行。单字行可使用同排相邻的弱框补充另一位，最低置信度为 0.05。弱框不能单独建行或改变行高、行中心。取刻度区域内有水列的水体上边缘中位数，保留中心在水线以上的行。
2. 用整数格号 `k` 表示 `k / 5` 米。左位是 `k // 5`，右位按 `k % 5` 从 `M2468` 中取值，右位 `0` 与 `M` 等价。动态规划在递减格号中同时确定整米位与跨格数。两个字符各按匹配置信度投票，整行匹配另加两者的乘积。孤立单字可解释为任一列，只投一次。
3. 以附近实测行距估计格距，跨格数与归一化行距每相差一格，平方误差乘以 3 作为代价。并列最优时返回 `ambiguous_scale`。例如等距的 `3M 28 36 2_` 可恢复为 `3M 28 26 24`，仅见 `_8 _6` 时无法确定整米数。
4. 只在已确定的两行间插值补行。用离水线最近的至多五个实测行拟合读数，单行按 1.3 倍字高估算格距。推断行不参与投票和拟合。单行、整列一致误识和大幅旋转仍可能造成大误差。

评估的 `readings.json` 包含逐图 `scales`，推理的 LabelMe JSON 使用 `predicted_scales`。每行记录观测字符 `raw_char`、解码结果 `corrected`、读数 `value`（米）、行中心 `y_center` 和整行补全标志 `is_inferred`。原始检测类别保持不变。

可用[旧版读数器](archive/reading_v7/)的评估缓存做逐图对比。将 `--cache` 指向含旧版 `manifest.json`、`summary.json` 和两个划分预测的目录。程序先核对原读数，分别记录共同读出、失去和新增读数，交替计时，排除模型前向与文件读写。

```bash
conda run -n draftformer python -m archive.reading_v7.compare \
  --cache runs/baseline_20270101 --output runs/reading_comparison --repeats 7
```

## 训练、评估与推理

```bash
# 仅用公开训练集和验证集，训练结束后统一测试
conda run -n draftformer --no-capture-output python -m shipdraft.train \
  --output runs/seg_nano_120 --epochs 120 --batch 16 --evaluate

# 独立复测某次训练选出的最佳权重
conda run -n draftformer --no-capture-output python -m shipdraft.evaluate \
  --weights runs/seg_nano_120/best.pt

# 使用默认权重推理单幅裁图或整个目录
conda run -n draftformer python -m shipdraft.predict --input ~/data/shipdraft/MLT-VDR/test

conda run -n draftformer python -m unittest discover -s tests -v
```

省略输出目录时，程序在 `runs/` 下按任务和时间创建目录。指定推理输出目录使用 `--output-dir`。恢复训练时沿用原来的参数和 `--output`，加上 `--resume`。

- 训练保存 `plan.json`、`manifest.json`、`history.json`、`last.pt` 和 `best.pt`。按验证集字符框 AP 与水体 IoU 的平均值选模。`--evaluate` 将选定权重的测试结果写入本次实验的 `evaluation/`。
- 评估输出 `summary.json`，以及两套测试集各自的指标、逐图读数和实例预测。速度为单张输入的模型前向耗时。读数误差仅统计有真值且成功读数的图像，覆盖率以全部有真值的图像为分母。
- 推理导出预览图、保留查询编号和原图掩码的 NPZ，以及可在 LabelMe 中打开的预测 JSON。预测读数使用 `predicted_depth_m` 和 `reading_status`，与标注真值分开保存。

[归档对比实验](archive/comparison/README.md)使用独立入口。旧版 DraftFormer 的专用可视化工具依赖历史版本中的模型及配置。第三方代码来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。
