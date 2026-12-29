# 结构约束吃水读数 V8 实验

在 `6885f0c` 的 ShipDraft 上做逐图对照。使用默认两层 RF-DETR-Seg Nano，输入高 512、宽 256，冻结权重，批量 16，CUDA BF16。实验不训练模型。原始读数器和默认推理入口保持不变。

## 复现

在仓库根目录运行。先用 MLT-VDR 验证集检查，再固定参数复测 MLT-VDR test 与 PLC test。准备缓存需要支持 BF16 的 CUDA 设备，回放只用 CPU。缓存和结果按划分写入新的子目录，已存在时拒绝覆盖。

```bash
conda run -n draftformer --no-capture-output python -m archive.reading_v8.prepare \
  --cache runs/reading_v8/cache --splits val
conda run -n draftformer python -m archive.reading_v8.evaluate \
  --cache runs/reading_v8/cache --output runs/reading_v8/comparison --splits val --repeats 5

conda run -n draftformer --no-capture-output python -m archive.reading_v8.prepare \
  --cache runs/reading_v8/cache --splits test field
conda run -n draftformer python -m archive.reading_v8.evaluate \
  --cache runs/reading_v8/cache --output runs/reading_v8/comparison --splits test field --repeats 5
conda run -n draftformer python -m unittest discover -s tests -p test_reading_v8.py -v
```

`prepare` 支持 `--weights`、`--data`。它按原始查询索引对齐字符框和八个 sigmoid 分数，保存原图坐标、水体掩码与查询编号。只存最高类别的旧 NPZ 不足以做此次对照。验证集用 `load_split` 读取读数真值，真值只进入误差统计。PLC 已参与故障分析，不用来调参或选模。

## 变体

| 输出 | 匹配方式 |
| --- | --- |
| baseline | 现有结构约束读数器，取字符最高分和相应类别 |
| v8.1 | 固定原网格的行间隔，按完整类别分数匹配物理值。单框同时尝试左右列 |
| v8.2 | 在 V8.1 基础上允许动态规划改变相邻行间隔 |
| v8.3 | 利用低分字符补充单框的列信息，输出替代读数和风险标记，仍保留原始首选读数 |
| v8.3_top1 | 屏蔽 V8.3 输入中每个字符框的非最高分，其余处理相同，检验次选类别的作用 |
| withheld | 将带标记的 V8.3 读数计为未读出，单独评估覆盖率损失 |

所有分支使用相同的水体、原始强框阈值 0.30、NMS、主轴投影、物理行聚类、水线提取与补偿、倒影过滤和深度回归。新分数的量纲与原模板不同，不沿用旧的 −10 分拒绝规则。没有可行路径时匹配失败。原始比较中并列按模板顺序取首解，实际使用前需核查歧义。

## 匹配细节

- 状态按原模板从 6.0 到 0.2 m 排序，每级 0.2 m。整数位 5 无检测通道，证据置零。行分数为目标字符对应的 sigmoid 分数之和，作为有界奖励使用。双框使用原分列逻辑。单框取左、右解释的较高分，存在完整行时按列中心中位数偏差扣分，偏离一个框宽及以上扣 0.4。固定行集合中单框的常数缺字惩罚对各路径相同，省去该常数。
- V8.2 和 V8.3 在前后三段内找行距与相邻平均字高之比在 [0.85, 1.75] 的其他间隔，以其像素距离中位数估计局部步长 s。没有参考时取相邻平均字高的 1.25 倍。这个回退值来自公开验证集的行距量级。对投影距离 d 和正整数跳数 n，代价为 `0.65 × Huber(√n × log(d/(ns)) / 0.2) + 0.12 × (n−1)`，Huber 转折点为 1。√n 项采用各间隔噪声独立的近似，强透视下可能失准。
- 对每个终点保留累计行分数减间隔代价最大的路径。时间复杂度为 O(NK²)，N 为观测行数，K 为模板长度。回溯后按路径补行，沿用最后至多三段步长均值和单行字高乘 1.8 的回归约定。当前每个观测行必须被匹配，尚不能跳过整行误检。
- V8.3 在单框附近选择至多一个低分同排字符。分数范围 [0.05, 0.30)，只允许投向最近行。检查字高比例、横纵间距，按距预期位置的偏差衰减得分。弱框只贡献类别分数，不移动原检测框、行投影或水线。
- 按不同末行物理值的路径分数排序，最多列出三个与首选读数相差至少 0.2 m 的替代解。同一末行值的其他路径未保留。水线上方最强整数位支持低于 0.30 时标记 `weak_integer`。首个替代解与首选解的分差除以 √N 小于 0.10 时标记 `competing_depth`。两项均为实验启发式规则，不能解读为校准后的错误概率。

## 结果口径

每个划分的 `comparison.csv` 列出所有读数、误差、标记和首个替代解。各分支的 JSON 保留详细结果，`levels_m` 是逐观测行的解码值，不含补行。`summary.json` 记录权重和匹配代码哈希、全量指标、1–2 个观测行的子集指标、与基线共同读出样本的变化及单张耗时。耗时包含 CPU 读数和诊断，排除模型前向和文件读写，轮换分支顺序，先取逐图重复中位数再汇总。重复回放会检查逐图一致性。

MAE、RMSE、中位数和 P95 仅统计有真值且读出成功的图。覆盖率及阈值命中率使用全部有真值图作分母。`secondary_scores` 对比仅保留最高分与使用全部分数的 V8.3。`flagged` 统计有风险标记的原始结果。评估拒读策略时同时检查 `withheld` 的覆盖率和共同样本误差。
