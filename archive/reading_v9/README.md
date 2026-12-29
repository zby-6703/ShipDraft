# V9 吃水候选重排实验

在 ShipDraft `4d80d13` 的 [V8.3](../reading_v8/README.md) 上增加局部字符复核。冻结两层 RF-DETR-Seg Nano 主模型，输入高 512、宽 256，批量 16，CUDA BF16。沿用检测框、水体掩码、行聚类、行距代价、水线补偿及回归函数。实验入口独立，默认推理和主模型权重不变。

## 复现

在仓库根目录运行。先按 [V8 说明](../reading_v8/README.md) 准备 `runs/reading_v8/cache` 和 `runs/reading_v8/comparison` 下对应划分的缓存及对照。已有缓存可直接复用。每次训练选新权重路径和输出目录，评估也要求目标划分目录尚不存在。

```bash
conda run -n draftformer --no-capture-output python -m archive.reading_v9.train \
  --output runs/reading_v9/training --epochs 40 --seed 3408
conda run -n draftformer python -m archive.reading_v9.probe
conda run -n draftformer --no-capture-output python -m archive.reading_v9.evaluate \
  --v8 runs/reading_v8 --output runs/reading_v9/verified --splits val --repeats 5
# 在公开验证集上完成设计后冻结规则
conda run -n draftformer --no-capture-output python -m archive.reading_v9.evaluate \
  --v8 runs/reading_v8 --output runs/reading_v9/verified --splits test field --repeats 5
conda run -n draftformer python -m unittest discover -s tests -p test_reading_v9.py -v
```

训练和受控测试使用 CUDA。评估默认用 CUDA 复核字形，可传 `--device cpu`。三个入口均支持 `--data` 与 `--weights`，默认使用项目数据根目录和本地辅助权重 `checkpoints/archive/reading_v9_glyph.pt`。重复训练可指定种子 3409、3410，分别设置新输出目录和新权重路径，评估时显式传相同的 `--weights`。重复训练用来检查波动，主结果使用 3408。

## 复核器及验证

- 只用 MLT-VDR train 的字符框、标签与图像，将和公开 val 重叠的像素哈希及训练内重复图去掉，保留 946 张。按框宽向左右平移采集背景，排除靠近标注字符中心的位置。训练不使用吃水真值、公开 test 或 PLC。原公开划分中 train 与 test 有重图，报告应补充去重指标。
- 以每个框为中心取 48 × 48 灰度区域，中心 32 × 32 对应检测框。用标准化、位置和尺度扰动、剪切、模糊与噪声增强。三组卷积块输出八类字符及背景。抽样权重为类别频数平方根的倒数，批量 256，AdamW 初始学习率 0.002，余弦衰减，标签平滑 0.03。按公开 val 九类平均召回率取最佳轮次。
- `probe` 从公开验证集标注中取孤立的双字符行，给左列注入错误首选、隐藏左列或右列，保留原图。模拟的水平水线只用于调用读数流程，统计整行离散刻度是否正确。该实验用于设计复核规则，不能据此估计真实吃水精度。
- 主体评估只向 `rerank.predict` 传局部模型、原图灰度、V8 框、类别分数和水体掩码。图像按像素哈希配对，参考值只进评估。PLC 曾用于问题诊断，不能作为全新现场验证。可选 `--splits extra` 支持额外压力测试，需另备同格式 V8 缓存和对照、`--data` 指向含 `images/` 的目录。含字符 5 的图单列，避免混入标准划分。

## 路径和分数

V8.3 为每个末行刻度保留一条动态规划路径。V9 在这些路径上重排，不限于 V8 诊断展示的三个备选。相同末行的其他补行方案已被剪枝。只复核通过水线过滤的观测行。改变路径后按对应行距和原水线交点重新回归，沿用原失败状态。

| 分支 | 在原 V8.3 路径分数上的修改 |
|---|---|
| v9.1 | 双框行左框首选为合法整数时，扣去该框对其他整数的次选分数 |
| v9.2 | 在 v9.1 上加入双框行左框的局部字形票 |
| v9.3 | 在 v9.2 上加入单框行相邻位置的字形票 |
| v9.3_soft | 沿用 v9.3 两类字形票，保留检测器全部次选分数 |
| **v9.4** | 在 v9.3 上限制双框局部票最多 0.8，且只在复核器同意该整数时恢复对应次选分数 |

双框行沿法线按框宽的 −0.08、0、0.08 倍取三次，平均分类概率。目标整数概率为 q，字形票为 `max(0, 2q−1)`。V9.4 同意的条件为 q 大于 0.5。背景和缺少识别通道的字符 5 无票。上限来自公开验证集的受控错误测试，不能保证整条路径永远不翻转。

单框行按已有字符尝试缺左或缺右。向左偏移框宽的 0.75、0.85、0.95 倍，向右偏移 0.8、0.9、1.0 倍。中央采样框中心须在图内。邻字平均概率至少 0.75 且两个字符与同一刻度吻合时才加票。两种角色取最大值。单框原来的最佳列解释不会重新求解，可能与新票假设不一致。虚拟框不改变主轴、行坐标或水线。

## 输出与核验

`summary.json` 包含权重及代码指纹、总体和一两行水尺指标、与原版及两种 V8 对照的配对差异。覆盖率与命中率以有参考值图像为分母。MAE、P95 只计成功读数。联合计时包括一次 V8.3 读取、局部字形推理、所有重排分支及诊断，排除主模型前向和磁盘读取。

`comparison.csv` 给出逐图读数、误差与所选路径原名次。`evidence.json` 中 `row` 从零起，`detected` 是已有框的字符。对 `missing_left` 和 `missing_right`，`glyph` 表示相邻位置判定结果。各版本 JSON 中 `rank` 是路径在原始 V8.3 全部终点中的排序，`gain` 是重排后该路径较原首选的得分差。以上分数均未校准为正确率。
