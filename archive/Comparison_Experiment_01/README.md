# Comparison_Experiment_01 · MTL-VDR

对比实验 · 已完成 · 简码 C01

**目的**　比较多任务感知后几何换算的效果。

**方法**　训练字符和水域多任务网络，按空间分布修正刻度后换算，保留单档回退和缺测。

训练、评估、推理共用本项目内的实现。可通过 --help 查看参数。

在仓库根目录运行。以下命令供以后使用。

```powershell
conda run --no-capture-output -n Train python archive/Comparison_Experiment_01/train.py
conda run --no-capture-output -n Train python archive/Comparison_Experiment_01/eval.py --split test
conda run --no-capture-output -n Train python archive/Comparison_Experiment_01/predict.py --input crop.jpg
```

现有结果位于 `runs/Comparison_Experiment_01/recorded`。MAE 36.88 cm。

复训后需要评估新权重时使用 --checkpoint 显式选择 best.pt。已归档的同种子结果优先保留。

[实验总表](../../docs/experimental_log/论文实验清单.md) · [运行约定](../README.md)
