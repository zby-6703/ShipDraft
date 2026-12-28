# hybrid_reading 吃水读数对比

一次训练五个网络，得到六组读数。输入是已经裁剪的标尺图像。区域定位不计入比较。

| 网络 | 读数方式 | 训练监督 |
| --- | --- | --- |
| MTL-VDR（C01） | 原复现的刻度修正和几何换算 | 字符框、水体 |
| VDDNet（C02） | 原复现的有向图选刻度和几何换算 | 字符框、水体 |
| SDRNet（C03） | 原复现的关键点、局部分割、OCR 与小数回归 | 从字符框和水体派生的刻度点、交点，吃水值 |
| shipdraft（PointDraft v5） | 原生融合读数与结构约束读数各一组 | 字符框及底点、水体、派生刻度对、吃水值 |
| DraftFormer | 项目主配置的视觉模型接结构约束读数 | 字符框、水体 |

## 复跑

在 DraftFormer 仓库根目录使用装有 CUDA 版 PyTorch、Detectron2 和本项目依赖的 `draftformer` 环境。数据目录遵循 [data/README.md](../../data/README.md)，另需每个划分的 `{split}_draft_values.csv`，字段为 `filename` 和 `true_depth`（米）。

三个复现目录依赖 ShipDraft-QueryResearch 的共享代码。用 `--reference-root` 指向本地可信检出目录（核对版本为 `15213fb`），其中应有 `archive/_literature/`、`archive/common.py`、`shipdraft-e2e/`。本仓库的模型、读数模块优先导入。该参数只指定共享代码位置。只比较 shipdraft 和 DraftFormer 时可省略该参数。

默认从通用预训练权重开始，训练 120 轮。将所选网络对应的文件放到 `checkpoints/pretrained/` 或用 `--pretrained-dir` 指定目录。运行前检查全部所需文件并记录 SHA-256。缺少权重时会报错，只有显式加 `--from-scratch` 才会随机初始化整个网络。复跑之前的 40 轮对照时，去掉 `--pretrained-dir`，改用 `--from-scratch --epochs 40` 和新的输出目录。

| 网络 | 预训练文件 | 载入范围 |
| --- | --- | --- |
| MTL-VDR | `yolox_s.pth` | COCO YOLOX-S 骨干、特征融合及检测头，跳过分类输出层 |
| VDDNet | `resnet50-11ad3fa6.pth` | ImageNet ResNet-50 骨干 |
| SDRNet | `hrnet_w18_small_imagenet.pt`、`resnet18-f37072fd.pth` | ImageNet HRNet-W18 Small 视觉特征和 ResNet-18 OCR 特征 |
| shipdraft | `rtv4_hgnetv2_s_coco.pth` | COCO RT-DETRv4-S 的 EMA 骨干、混合编码器、三层解码器和编码器输出投影 |
| DraftFormer | `resnet50-11ad3fa6.pth` | ImageNet ResNet-50 输入层与 16 个残差块，跳过新增的 Mamba 模块 |

训练从第 1 轮开始，字符分类、水体分割和吃水读数等新任务层独立初始化。两个 shipdraft 方案始终共享同一份权重。各网络可迁移的层及预训练数据来源不同。与 40 轮随机初始化实验相比，预训练和轮次两项条件都改变了。

Linux 多进程加载 shipdraft 的缓存标注会占用文件描述符。本次训练在软上限 10240 时遇到 `Too many open files`。可先在启动训练的终端用 `ulimit -Sn`、`ulimit -Hn` 检查软、硬上限。硬上限允许且软上限较低时，可执行 `ulimit -Sn 262144`，仅对当前终端和子进程生效。也可在训练命令中加 `--workers 0`，由主进程加载数据。

```bash
conda run -n draftformer --no-capture-output python -B -u -m archive.comparison \
  --data ./data/hybrid_reading \
  --reference-root ../ShipDraft-QueryResearch \
  --pretrained-dir ./checkpoints/pretrained \
  --output ./output/hybrid_comparison/seed3408_pretrained_e120 \
  --models mtlvdr shipdraft sdrnet vddnet draftformer \
  --epochs 120 --batch 16 --lr 0.0003 --seed 3408
```

中断时在原命令末尾加 `--resume`，保留相同的模型顺序和参数。恢复前会比对数据指纹、预训练文件摘要、代码摘要和设置，从最近一个完整轮次恢复模型及优化器。换配置或源代码时请使用新目录。

```bash
conda run -n draftformer python -m unittest discover -s tests -v
```

## 控制条件

- 固定原始 train、val、test 归属。按解码后像素的 SHA-256 查重，保留验证和测试图像。训练清单排除与两者完全重复的图像、训练内部重复项和缺少任一监督的样本。不修改原文件。像素查重无法排除同一船舶或相邻视频帧的相关性。
- 每轮各图曝光一次，使用相同的顺序及逐图增强种子。按原比例缩放并填充到高 640、宽 320，训练时约三分之二的图使用 shipdraft 的平移和颜色增强。验证、测试保持居中填充。
- 训练统一使用 AdamW、权重衰减 0.0001、梯度裁剪 1.0、两轮预热和余弦衰减。SDRNet 保留原三阶段比例，120 轮分配为 66、30、24 轮，每阶段重启优化器和学习率计划。其残差阶段只对能从训练标注算出交点和刻度距离的样本计算损失。各网络保留自己的任务损失。MTL-VDR、VDDNet 和 DraftFormer 训练使用 BF16 自动混合精度。预算按轮数和图像统一，计算量和各任务所需监督不同。
- YOLO 的 5、6、7、8 号类依次表示 6、8、M、5。将表示整米的 M 归为小数位 0，所有字符检测器均使用 `01234568`。结构约束模板中整米位的字符同步改为 0。对训练标注按纵向对齐和水平间距进行一对一配对，合法两位刻度对应 0.2 至 6.0 米。未配对字符保留检测监督。派生的刻度对和交点没有人工复核，仅训练时使用。
- DraftFormer 基于 [主配置](../../configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml)，清空权重路径，使用可训练 BN、RGB 和 8 个检测类别。shipdraft 保留 v5 网络和损失，检测分类器的初始前景先验为 1%。两套结构约束读数共用 [项目估计器](../../utils/algorithms/structure_constrained_vessel_draft_depth_estimation.py)，按精确的缩放比还原到原图，分数须大于 0.1。无法提取水线时记为缺测。文献模型使用各自复现的解码阈值和读数算法，C01/C02 的 `gap=0`。
- 选模使用验证集。对有真值的图按绝对误差计分，缺测每张计 100 cm。整轮没有读数时优先级最低，分数相同取更早轮次。SDRNet 在残差阶段选模。shipdraft 按原生读数选一次权重，同一批次的一次前向同时生成原生读数和送入结构约束算法的检测框、掩码。所有权重确定后才运行测试。

## 结果文件

- `plan.json`、`manifest.json` 记录训练设置、源文件摘要、样本清单及排除原因。
- 各模型目录中有 `history.json`、`last.pt`、`best.pt`、`complete.json` 和 `test.json`。预训练模式还会写入 `initialization.json`，列出文件摘要、已迁移模块、迁移参数量及总参数量。推理时按本实验的八类配置加载最佳检查点。
- `predictions.csv` 保存逐图真值和预测（米）、绝对误差（厘米）与状态。无真值的图保留预测，排除在指标分母外。
- `summary.csv` 中 MAE、中位数、RMSE 和 P95 只对成功读数计算。覆盖率和 4 cm 内命中率使用全部有真值的图为分母。另列含缺测惩罚的 MAE。
- `summary.json` 还提供六组共同成功样本上的指标，以及 shipdraft 两条路径的配对差值和逐图 bootstrap 区间。差值方向为结构约束减原生。单种子结果和逐图区间无法描述多次训练间的波动。

以上产物仅保存在本地输出目录。

## 统一测速

等所有方法选模、测试并生成 `summary.json` 后，在同一台空闲机器运行以下命令。

```bash
conda run -n draftformer --no-capture-output python -B -u scripts/benchmark_hybrid_reading.py \
  --data ./data/hybrid_reading \
  --reference-root ../ShipDraft-QueryResearch \
  --output ./output/hybrid_comparison/seed3408_pretrained_e120 \
  --warmup 30 --repeats 3
```

每条路径使用对应的最佳权重，FP32、batch 1，先预热 30 张，再将测试集按固定顺序遍历 3 遍。计时前后均同步 CUDA。每张图均参与计时，包括缺测或没有深度真值的图。

- `forward` 从已传到 GPU 的张量起计。SDRNet 的 `read` 内部用几何结果决定 OCR 区域，包含内部几何操作。DraftFormer 自带输出后处理，shipdraft 原生路径包含学习式读数头，结构路径只运行其视觉子网。
- `pipeline` 从本地裁图文件开始，包含读取、解码、缩放填充、传输、模型计算和对应读数，直到返回 CPU 读数或缺测为止。文件可能命中系统缓存。跨方法速度优先比较这一列。
- `speed.csv`、`speed.json` 记录平均、中位和 P95 耗时、单张串行 FPS（1000 除以平均毫秒数）以及峰值显存。`speed_per_image.csv` 保存逐图计时。测速采用单图推理，精度表使用最多 8 张一批的评测结果。
