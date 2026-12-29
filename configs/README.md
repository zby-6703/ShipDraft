# configs 目录说明

本目录存放原版 DraftFormer 和区域定位模型 ShipDETR/Faster R-CNN 的 YAML 配置。当前默认的 [RF-DETR-Seg Nano 实例分割模型](../draft_perception/README.md)通过 Python 接口和命令行参数配置，无需 YAML。

## 当前主要配置

- `DraftFormer_HybridBackbone_HybridEncoderPixelDecoder_Dual-QuerySharedDecoder.yaml`
- `DraftFormer_ResNet50.yaml`
- `DraftFormer_DeformableEncoder.yaml`
- `DraftFormer_Dual-DeformableDeocder.yaml`
- `Base-COCO-InstanceSegmentation.yaml`
- `shipdetr_ship_component.yaml`
- `faster_rcnn_ship_component.yaml`

## 使用建议

1. 每次实验复制一份配置，不直接覆盖历史配置。
2. 配置文件名建议包含模型变体或实验目的。
3. 在论文结果表中记录所用配置文件名，保证可追溯。
4. 数据集配置使用仓库相对路径（例如 `./data/hybrid_reading`）；当前数据集不随仓库发布。
5. `MODEL.WEIGHTS` 可指向 `./checkpoints/draftformer.pth` 或 `./checkpoints/faster-rcnn.pth`，也可通过命令行覆盖。
