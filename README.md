# DraftFormer

船舶吃水深度估计的完整工程实现。项目将船舶区域定位、多任务视觉解析和结构约束深度估计串联为一条可复现的推理流程。

[English version](README_EN.md)

## 项目流程

1. **区域定位**（`shipdetr/`）：使用 ShipDETR 或 Faster R-CNN 定位 `waterlineArea` 区域。
2. **多任务解析**（`draft_perception/`）使用两层共享解码器的 RF-DETR-Seg Nano，60 个查询统一分割刻度字符和水体。训练和推理均使用 512×256（高×宽）输入。
3. **深度估计与评估**（`utils/`）：根据检测、分割结果和结构先验估计吃水深度，并计算检测、分割和深度指标。

## 仓库结构

```text
DraftFormer/
├── draft_perception/  # 独立的 RF-DETR-Seg Nano 实例分割模型及推理
├── draft_bench/       # 训练、验证和跨数据集评测
├── DraftFormer/       # 原版模型，保留用于复现
├── shipdetr/          # 区域定位模型
├── utils/             # 深度估计算法与评估指标
├── configs/           # YAML 配置
├── scripts/           # 训练、推理和评估脚本
├── demo/              # 三阶段示例和可视化结果
├── checkpoints/       # 本地模型权重
└── data/              # 本地数据目录（当前不公开）
```

## 环境安装

[默认感知模型](draft_perception/README.md)只需 PyTorch，裁图推理另需 NumPy、OpenCV。无需安装 RF-DETR 或下载其源码。完整三阶段流程的区域定位仍需要 Detectron2。所有命令在仓库根目录执行。

```bash
conda run -n draftformer python -m pip install -r draft_perception/requirements.txt
```

训练和区域定位使用项目环境，安装时确保 PyTorch、torchvision、CUDA 与 Detectron2 匹配。其他组件的依赖见 `requirements.txt`。

## 数据与权重

数据和模型权重仅在本地保存。裁图推理与三阶段 Demo 默认共用 `checkpoints/draft_perception_seg.pt`。可将训练生成的 `rf_seg/best.pt` 放到该位置，或通过 `--weights` 和 Demo 的 `--stage2-weights` 分别指定其他权重。详见[权重说明](checkpoints/README.md)与[数据布局](data/README.md)。

## 快速使用

### 训练与裁图推理

```bash
bash scripts/run_train.sh

conda run -n draftformer python -m draft_perception.predict \
  --weights ./output/draft_perception/rf_seg/best.pt \
  --input ./data/public_reading_multitask_original/images/test \
  --output-dir ./output/perception_predictions
```

### Faster R-CNN 区域定位

```bash
conda run -n draftformer python -m scripts.predict_shipdetr \
  --config-file ./configs/faster_rcnn_ship_component.yaml \
  --weights ./checkpoints/faster-rcnn.pth \
  --input ./demo \
  --output-dir ./output/stage1 \
  --save-vis --save-json
```

如需使用 ShipDETR，请提供与 `configs/shipdetr_ship_component.yaml` 匹配的 ShipDETR 权重。

### 三阶段 Demo

默认使用 Nano 权重。复现原版 DraftFormer 时，需同时传入旧权重和对应的 `--stage2-config`。

```bash
conda run -n draftformer python demo/demo.py \
  --stage1-weights ./checkpoints/faster-rcnn.pth \
  --input ./demo \
  --stage1-output ./output/demo_result1 \
  --stage2-output ./output/demo_result2 \
  --stage3-output ./output/demo_result3 \
  --demo-vis-dir ./output/demo_visualizations \
  --score-thresh 0.3 \
  --device cuda
```

### 从预测结果估计吃水深度

```bash
conda run -n draftformer python -m scripts.estimate_draft_depth_from_predictions \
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
