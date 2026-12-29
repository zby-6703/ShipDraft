# 公开集上的归档对比实验

输入为水尺裁图，区域定位不计入比较。四个归档模型共用一套公开数据加载和评估流程。这里的命令行选项 `shipdraft` 对应 [PointDraft v5](../shipdraft/)，当前主模型另见[项目说明](../../README.md)。

| 模型 | 读数方式 | 预训练文件 |
| --- | --- | --- |
| MTL-VDR（C01） | 刻度修正和几何换算 | `yolox_s.pth` |
| VDDNet（C02） | 有向图选刻度和几何换算 | `resnet50-11ad3fa6.pth` |
| SDRNet（C03） | 关键点、局部分割、OCR 和小数回归 | `hrnet_w18_small_imagenet.pt`、`resnet18-f37072fd.pth` |
| PointDraft v5 | 同一份权重分别用于原生读数与结构约束读数 | `rtv4_hgnetv2_s_coco.pth` |

## 运行

默认使用 `~/data/shipdraft/MLT-VDR` 的原图和同名 LabelMe JSON。可用 `--data` 指定包含 `MLT-VDR/` 的目录。三个文献复现模型还依赖 ShipDraft-QueryResearch 的共享代码。用 `--reference-root` 指向本地检出目录（原复现版本 `15213fb`），其中应有 `archive/_literature/`、`archive/common.py` 和 `shipdraft-e2e/`。只运行 `--models shipdraft` 时可以省略此参数。

```bash
conda run -n draftformer --no-capture-output python -m archive.comparison \
  --reference-root ../ShipDraft-QueryResearch \
  --pretrained-dir ./checkpoints/pretrained --output runs/comparison/seed3408_e120 \
  --models mtlvdr shipdraft sdrnet vddnet --epochs 120 --batch 16 --lr 0.0003 --seed 3408
```

程序检查预训练文件并记录 SHA-256。随机初始化需要将 `--pretrained-dir` 换为 `--from-scratch`。在原命令末尾加 `--resume` 可按原模型顺序、数据、代码和参数恢复训练。如果 Linux 多进程加载出现 `Too many open files`，可用 `--workers 0` 由主进程加载。

## 实验条件

- 联合训练目标需要水体和读数标注。此归档程序在内存中选择标注齐全的 903 张训练图，保留全部 107 张验证图和 45 张公开测试图。原始 JSON 和主模型训练清单保持完整。该程序仅访问公开数据。
- 每轮各图使用相同的顺序和增强种子，等比缩放并填充到高 640、宽 320。训练时约三分之二的图使用平移和颜色增强，验证与测试时居中填充。历史模型的数字词表为 `01234568`，整米标志 M 映射为 0。
- 优化器为 AdamW，权重衰减 0.0001，梯度裁剪 1.0，两轮预热和余弦衰减。SDRNet 依次训练关键点、分割与 OCR、残差回归，每个阶段重新设置优化器。MTL-VDR 和 VDDNet 训练使用 BF16。
- 验证按读数绝对误差选模，缺测计 100 cm，平分时选更早轮次。SDRNet 在残差阶段选模。PointDraft 按原生读数选一次权重，结构约束路径使用[同一估计器](../../shipdraft/algorithm.py)和 0.1 的字符置信度阈值。全部模型选定权重后再测试。
- `plan.json` 和 `manifest.json` 记录运行条件、样本及排除原因。各模型目录保存训练历史、权重和测试结果。`predictions.csv` 是此次评估的预测明细。`summary.csv` 和 `summary.json` 汇总误差与覆盖率。误差按成功读数计算，覆盖率和 4 cm 内命中率以全部有真值图像为分母。
- 迁移前的混合数据实验只作历史记录，其数据划分和模型集合与当前入口不同。

## 统一测速

待所有方法完成测试并生成 `summary.json` 后，在同一台空闲机器运行。

```bash
conda run -n draftformer --no-capture-output python -m archive.comparison.benchmark \
  --reference-root ../ShipDraft-QueryResearch --output runs/comparison/seed3408_e120 \
  --warmup 30 --repeats 3
```

测速使用 FP32、batch 1，在计时前后同步 CUDA。`forward` 从已在 GPU 的张量开始，`pipeline` 从本地裁图文件开始并包含读数过程。结果写入 `speed.csv`、`speed.json` 和 `speed_per_image.csv`。
