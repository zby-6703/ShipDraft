# DraftFormer

船舶吃水深度估计的完整工程实现。项目将船舶区域定位、多任务视觉解析和结构约束深度估计串联为一条可复现的推理流程。

[English version](README_EN.md)

## 项目流程

1. **区域定位**（`shipdetr/`）：使用 ShipDETR 或 Faster R-CNN 定位 `waterlineArea` 区域。
2. **多任务解析**（`DraftFormer/`）：同时进行刻度字符检测和水域语义分割。
3. **深度估计与评估**（`utils/`）：根据检测、分割结果和结构先验估计吃水深度，并计算检测、分割和深度指标。

## 仓库结构

```text
DraftFormer/
├── DraftFormer/       # 多任务模型、训练与推理
├── shipdetr/          # 区域定位模型
├── utils/             # 深度估计算法与评估指标
├── configs/           # YAML 配置
├── scripts/           # 训练、推理和评估脚本
├── demo/              # 三阶段示例和可视化结果
├── checkpoints/       # 发布的模型权重（Git LFS）
└── data/              # 本地数据目录（当前不公开）
```

## 环境安装

请在仓库根目录执行命令。先安装与 CUDA 匹配的 PyTorch/torchvision，再安装 Detectron2，最后安装其余依赖：

```bash
pip install -r requirements.txt
export PYTHONPATH=.
```

不同 CUDA、PyTorch 和 Detectron2 版本之间需要匹配；建议使用独立的 conda 或 venv 环境。

## 数据与权重

- `data/` 仅提供目录说明，数据集当前不随仓库公开。请将获得授权的数据放到本地 `data/` 下，并在命令行或 YAML 配置中传入路径。
- 权重二进制文件不随源码仓库提交。请从 [GitHub Releases](https://github.com/zby-6703/ShipDraft/releases) 下载 `draftformer.pth` 和 `faster-rcnn.pth`，并放入本地 `checkpoints/` 目录；详见 `checkpoints/README.md`。

- 数据和权重均不应在文档中写入个人机器的绝对路径。下面所有示例都以仓库根目录为当前工作目录，并使用相对路径。

## 快速使用

### DraftFormer 推理

```bash
python scripts/predict_draftformer.py \
  --config ./configs/DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml \
  --weights ./checkpoints/draftformer.pth \
  --input ./data/hybrid_reading/images/test \
  --output-dir ./output/draftformer_predictions \
  --save-vis --save-json
```

### Faster R-CNN 区域定位

```bash
python scripts/predict_shipdetr.py \
  --config-file ./configs/faster_rcnn_ship_component.yaml \
  --weights ./checkpoints/faster-rcnn.pth \
  --input ./demo \
  --output-dir ./output/stage1 \
  --save-vis --save-json
```

如需使用 ShipDETR，请提供与 `configs/shipdetr_ship_component.yaml` 匹配的 ShipDETR 权重。

### 三阶段 Demo

```bash
python demo/demo.py \
  --stage1-weights ./checkpoints/faster-rcnn.pth \
  --stage2-weights ./checkpoints/draftformer.pth \
  --input ./demo \
  --stage1-output ./output/demo_result1 \
  --stage2-output ./output/demo_result2 \
  --stage3-output ./output/demo_result3 \
  --demo-vis-dir ./demo/visualizations \
  --score-thresh 0.3 \
  --device cuda
```

### 从预测结果估计吃水深度

```bash
python scripts/estimate_draft_depth_from_predictions.py \
  --input ./output/demo_result2 \
  --output ./output/demo_result3/predictions_depth.csv
```

训练和评估示例见 `scripts/README.md`、`configs/README.md`。训练前请确认本地数据目录结构与数据注册代码中的 `images/`、`detect_labels/` 和 `segment_labels/` 相符。

仅使用公开水尺数据微调 RT-DETRv4-S 和 RF-DETR Nano，比较字符检测、水域分割和自采图像上的结构读数，请参阅[轻量双任务模型对照](draft_bench/README.md)。

在同一数据划分上重训 MTL-VDR、VDDNet、SDRNet、shipdraft 和 DraftFormer，并比较 shipdraft 的原生读数与结构约束读数，请参阅 [hybrid_reading 对比实验](archive/comparison/README.md)。

## 公开发布前检查

1. 确认 `data/` 中没有数据集、标注或个人路径；仅保留 `data/README.md`。
2. 将权重作为 GitHub Release 附件发布，并确认下载说明和文件名正确。
3. 在干净环境中按本 README 验证导入、推理和 demo 命令。
4. 发布前补充论文引用、许可证和数据集许可信息（如适用）。
