# Comparison_Experiment_03 · SDRNet

对比实验 · 已完成 · 简码 C03

**目的**　与整数识别、小数学习的混合方法比较。

**方法**　分阶段训练关键点、局部分割与 OCR、小数回归，分开统计整数和几何失败。

训练、评估、推理共用本项目内的实现。可通过 --help 查看参数。

在仓库根目录运行。以下命令供以后使用。

```powershell
conda run --no-capture-output -n Train python archive/Comparison_Experiment_03/train.py
conda run --no-capture-output -n Train python archive/Comparison_Experiment_03/eval.py --split test
conda run --no-capture-output -n Train python archive/Comparison_Experiment_03/predict.py --input crop.jpg
```

现有结果位于 `runs/Comparison_Experiment_03/recorded`。MAE 36.15 cm。

复训后需要评估新权重时使用 --checkpoint 显式选择 best.pt。已归档的同种子结果优先保留。

[实验总表](../../docs/experimental_log/论文实验清单.md) · [运行约定](../README.md)
