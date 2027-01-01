# 整米位误差诊断与平移对照

以 `3ec0e8d` 的递减刻度读数器为基线。默认算法和视觉模型不变。本目录只做离线诊断和候选规则回放，不训练模型，不改标注。

## 复现

在仓库根目录运行。下列三个输入分别是原始预测、`archive.reading_v7.compare` 生成的基线读数和相同权重下的逐类别分数。输出目录需为新目录。

```bash
cache=runs/baseline_20270101
ref=runs/scale_ticks_20270101/final
scores=runs/plc91/scores

# 已有逐类别缓存可跳过。仅有首选缓存时，需用同一权重补取各类别分数。
conda run -n draftformer python -m archive.reading_v8.prepare \
    --cache "$scores" --splits val test field

conda run -n draftformer python -m archive.reading_metres.diagnose \
    --cache "$cache" --reference "$ref" --scores "$scores" --output runs/plc91/diagnosis

conda run -n draftformer python -m archive.reading_metres.compare \
    --cache "$cache" --reference "$ref" --scores "$scores" --output runs/plc91/compare

conda run -n draftformer python -m pytest -q tests/test_reading_metres.py
```

`diagnose` 默认检查 PLC，可用 `--group test` 检查 MLT-VDR 测试集。省略 `--scores` 仍可进行行配对及替换实验，此时只能判断首选是否支持目标米位。程序校验数据、清单及基线逐图读数。比较程序还在两个测试集核对模型、样本、查询顺序、框、首选类别及分数和水体掩码。验证集使用同一模型的逐类别缓存直接回放。

## 如何读结果

- `diagnosis.json` 保存有读数且绝对误差超过 20 cm 的样本。对观测行与完整双字标注行按中心纵坐标做一对一匹配，容差为两者较大字高的一半。角标 `indices` 指向缓存字符数组。补行不参与匹配。
- 每格 20 cm，右侧 M 和 0 等价。`integer_offset_m` 仅在所有有效对应行的预测格号减参考格号都相同且是 5 的倍数时记录。正号为高估，零为对应行一致，空值为缺乏有效配对或偏移不符。单行无法验证行间一致性。
- `translations` 给出保持全部行差和右位不变的合法整米平移与原字符得分。根据标注偏移回移整列，计算各双字观测左框中所需数字的最佳排名 `best_left_rank`。这是事后证据分析。未匹配行的目标米位依赖整列平移假设。
- `oracle_error_cm` 的 left、right、both 只替换匹配的双字行内横向中心差不超过较大字宽 0.75 倍的对应字符，保留分数和几何，重新解码。water 替换水体，marks 替换全部框和类别并置分数为 1，all 同时替换两者。后三种会重新取水线并筛行。各替换实验不可相加。
- `comparison.json` 记录每个划分的指标、各规则改变过的样本与耗时。MAE 等只用有参考值且读出的图，覆盖率和命中率分母为有参考值的图。计时对已分组且成功解码的行预热后回放 7 次，报告每轮平均微秒数的中位数，不含模型、读取、分组或原始解码。

## 候选规则

固定已解码的格号序列。每行左字只支持一个整体平移量，即该数字减当前格号的整数米位。合法平移不会改变行距、小数位、补行数或水线回归斜率。右字给所有平移的固定分数可消去。右字匹配时保留原配对加成。能由右位解释的单字没有区分力。

以行中心到水线的距离 d 和字高 h 构造权重 d/(d+h)，减小贴水行在冲突中的影响。对同一行分别累计左框首选和前两名的分数，次名并列时一并保留。只有两次投票都给出相同且唯一的合法平移才采纳。单行、平票、无读数和证据冲突保持原结果。先平移未截断深度，再截零。规则不读取图名、标注或参考深度。

类别数固定时只扫描观测行一次，不重新运行动态规划。`top1`、`top2` 是分开的对照，`agreement` 为两者达成一致的方案。两种证据来自同一模型。当前方案经超差样本启发，泛化性能仍需独立数据确认。
