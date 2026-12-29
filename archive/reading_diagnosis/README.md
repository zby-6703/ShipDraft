# 结构约束读数误差诊断

以 `0504bfd` 的两层 RF-DETR-Seg Nano 和结构约束读数器为基线，使用 `shipdraft.evaluate` 导出的原图坐标预测，分别检查 MLT-VDR test 和 PLC test。无需训练、GPU 或重新运行视觉模型。只在离线诊断中使用标注和吃水真值。

在仓库根目录运行，将路径替换成本地评估和诊断目录。

```bash
conda run -n draftformer python -m archive.reading_diagnosis.diagnose \
  --evaluation runs/migration_labelme_512 --output runs/reading_diagnosis
```

输入包含 `manifest.json`、`summary.json`、两个划分各自的 `readings.json` 和逐图 NPZ。程序先用当前读数器逐图复算，文件名、真值、状态、原始水线或读数不符时会报错。修改算法后请使用相同版本生成的新评估目录。结果仅保存在本地。

## 如何读结果

`test.csv` 和 `field.csv` 按原始绝对误差降序列出全部样本。每种输入组合分别记录状态、读数（米）和绝对误差（厘米）。缺少标注的替换实验记作 `unavailable`。没有真值或没有读数时误差留空。

| 前缀 | 相对原始预测的改动 |
| --- | --- |
| baseline | 无 |
| water | 将水体换成标注多边形掩码，保留预测字符及取水线的横向范围 |
| left | 只纠正原匹配器分到左列、且与标注匹配的字符类别 |
| labels | 纠正所有与标注匹配的字符类别 |
| marks | 使用全部标注框及类别，置信度设为 1，保留预测水体 |
| both | 使用全部标注字符和标注水体 |

- `left` 和 `labels` 对达到读数阈值的预测框和标注框做一对一匹配，最大化总 IoU，忽略类别。默认 IoU 至少 0.30，可用 `--min-iou .5` 在另一目录复核。保留原框、原置信度、未匹配的预测及原水体。匹配有误或漏配会影响该对照。
- `marks` 也改变有效框数量、位置、权重、网格和取水线的范围。所有替换都重新运行读数器。标注本身可能存在不一致，各项改善量不可相加。
- `pred_y_px` 和 `ref_mask_y_px` 都是原图上补偿前的水线，负值表示未找到。`delta_y_px` 为前者减后者，正值表示预测偏下。后者由同一算法从标注掩码提取。
- `columns` 和 `reference_columns` 为匹配器在过滤倒影前实际打分的左右列，分别基于预测框和标注框。每组两个字符，`_` 表示缺位，`__` 表示补行。`observed_rows` 忽略补行。`left_corrections` 中 `2>3` 表示原左列预测 2、匹配标注 3。
- `first_m` 是最优模板的首行值，`best_ties` 是最高分窗口数，`score_margin` 是前两名分差。模板分数按字符累加，不宜直接跨图比较。
- 仅对原误差大于 20 cm 的样本，按原打分降序、同分沿用原顺序，逐个固定模板窗口重算，保留原拒绝规则。`first_hit_rank` 表示首次误差小于 10 cm 的排名，未命中留空。这项检查借助真值衡量候选范围，无法直接用于选解。
- 对 `no_water_at_scale`，若存在水体候选，`fallback_water_error_cm` 给出单独使用最高分水体掩码的误差。该对照不改变正式评估的覆盖率。

`diagnosis.json` 中 `measured` 为原始成功且有真值的样本数，`measured_gt20` 给出其中大误差数量及其占绝对误差总和的比例。`paired_metrics` 限于六种组合都成功且有真值的共同样本，`paired_gt20_metrics` 再限定原误差大于 20 cm。两表中的 `lt10` 和 `gt20` 均为张数。未读出和无真值样本另计。
