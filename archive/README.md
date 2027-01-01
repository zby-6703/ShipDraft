# 对比模型与消融实验

这里保存独立于主模型的实验代码。新增对比或消融实验时，单独建立目录，记录使用的主模型版本、数据划分、训练设置和运行命令。实验专用模型、损失与参数留在本目录，保持主模型代码独立。权重放入 `checkpoints/`，每次运行的结果放入 `runs/`。

- `Comparison_Experiment_01/`、`Comparison_Experiment_02/`、`Comparison_Experiment_03/` 分别保留 MTL-VDR、VDDNet 和 SDRNet 的复现代码。
- `shipdraft/` 是历史 PointDraft v5 对比模型。当前两层实例分割模型位于仓库根目录的 [shipdraft/](../shipdraft/)。
- [comparison/](comparison/README.md) 提供基于公开 LabelMe 数据的对比训练、评估和测速入口。
- [reading_v7/](reading_v7/) 保留重构前的全局网格读数器供历史实验复现。[对比入口](reading_v7/compare.py) 在同一批旧版缓存上核对两版的读数和耗时。
- [reading_v10/](reading_v10/README.md) 用刻度的进位和行距规律联合恢复字符与缺行，提供受控纠错实验和原始预测回放。
- [reading_metres/](reading_metres/README.md) 逐行核对整米偏移，分开评估左右字符与水线误差，并在固定刻度间隔的前提下复核绝对米位。
