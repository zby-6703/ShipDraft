# scripts 目录说明

本目录存放跨模块脚本，用于训练、推理与分析。

## 当前脚本

- `run_train.sh` 在公开数据上训练 RF-DETR-Seg Nano 字符与水体实例分割模型，推理使用 [`python -m draft_perception.predict`](../draft_perception/README.md)
- `run_train_draftformer.sh`、`predict_draftformer.py` 保留原版 DraftFormer 的批量训练和推理流程
- `predict_shipdetr.py`：ShipDETR/Faster R-CNN 推理脚本
- `evaluate_draftformer.py`、`evaluate_shipdetr.py`：模型评估脚本
- `merge_hybrid_reading.py`：将 hybrid_reading 的 train、val、test 合并为 `all` 分割
- `estimate_draft_depth_from_predictions.py`：从 LabelMe 风格 JSON 估计吃水深度

## 运行约定

请从仓库根目录执行脚本，或直接运行 `bash scripts/run_train.sh`。所有输入、输出和权重路径都应使用命令行参数传入；示例默认使用 `./data/`、`./checkpoints/` 和 `./output/`。

合并数据集后，可将 `--split` 设为 `all`，对完整样本集进行评估。
## 维护建议

1. 脚本优先使用相对路径与参数化设计，减少环境耦合。
2. 对外发布或复现实验时，优先通过本目录统一调用。
