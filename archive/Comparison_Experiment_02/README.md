# Comparison_Experiment_02 · VDDNet

对比实验 · 已完成 · 简码 C02

**目的**　检验图结构标尺重建的精度和稳定性。

**方法**　用加权有向图选刻度序列，再结合预测水线换算，分别报告覆盖与误差。

训练、评估、推理共用本项目内的实现。可通过 --help 查看参数。

在仓库根目录运行。以下命令供以后使用。

```powershell
conda run --no-capture-output -n Train python archive/Comparison_Experiment_02/train.py
conda run --no-capture-output -n Train python archive/Comparison_Experiment_02/eval.py --split test
conda run --no-capture-output -n Train python archive/Comparison_Experiment_02/predict.py --input crop.jpg
```

现有结果位于 `runs/Comparison_Experiment_02/recorded`。MAE 2353.10 cm。

复训后需要评估新权重时使用 --checkpoint 显式选择 best.pt。已归档的同种子结果优先保留。

[实验总表](../../docs/experimental_log/论文实验清单.md) · [运行约定](../README.md)
