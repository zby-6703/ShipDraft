# 水尺实例分割与感知模型对照

默认使用 [RF-DETR-Seg Nano](../draft_perception/README.md) 对水尺裁图进行字符与水体实例分割。另保留 [RT-DETRv4-S](https://github.com/AIMIA-PKU/RT-DETRv4) 和 [RF-DETR Nano](https://github.com/roboflow/rf-detr) 的双任务版本。区域定位不参与本实验。各模型共用同一套结构约束读数算法。

## 准备

在仓库根目录使用支持 BF16 的 CUDA 设备和项目的 `draftformer` 环境。网络和权重加载均由本项目实现，无需安装 RF-DETR 包或检出原仓库。

```bash
bash scripts/run_train.sh --public ./data/public_reading_multitask_original --output ./output/draft_perception
```

训练前将所选模型的 COCO 权重放在 `checkpoints/pretrained/`，按下表命名。训练会记录所用文件的 SHA-256。

| 文件 | 来源 | 迁移方式 |
| --- | --- | --- |
| `rf-detr-seg-nano.pt` | [Roboflow Seg Nano COCO 权重](https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth) | 使用 DINOv2-S/12、投影、前两层解码器及对应掩码模块，取首组前 60 个查询，将位置编码从 26×26 插值到 43×22。可选保留全部四层。 |
| `rtv4_hgnetv2_s_coco.pth` | [官方 Performance 表中的 S 行](https://github.com/AIMIA-PKU/RT-DETRv4#-performance) | 使用 EMA 的 HGNetv2、混合编码器、框提议、三层解码、分布式框精修和质量估计。微调阶段关闭蒸馏与去噪。 |
| `rf-detr-nano.pth` | [Roboflow Nano COCO 权重](https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth) | 使用 DINOv2、投影层、两层解码器和第一个查询组的前 100 个查询，将位置编码从 24×24 插值到 32×16。 |

各模型均重新初始化分类层。`rf_shared` 和 `rf` 使用检测版 COCO 权重。训练计划按模型名和权重摘要区分各结构，避免共用断点。

| 模型名 | 查询 | 水域分割方式 |
| --- | --- | --- |
| `rf_seg`（默认） | 60 个查询，任意查询均可预测字符或水体 | 每个查询都输出九类分数、框和实例掩码 |
| `rf_shared` | 100 个字符查询和 1 个水体查询共同解码 | 解码后的水体向量与 P4 投影得到的像素特征做内积 |
| `rf` | 100 个字符查询 | 从 P4 直接预测水域，保留第一轮 Nano 基线 |
| `rt` | 100 个字符查询 | 从 P3 直接预测水域，与 `rf` 使用相同的水域头 |

## 对照实验与测试

默认只训练和验证两层实例分割版 Nano。传入 `--models rf_seg rf_shared rf` 可在相同的 512×256 输入尺寸下对照三种结构。其骨干步长、查询和掩码监督有差异。下方的 `--models rt rf` 用于复现原来的双模型对照。传入 `--hybrid` 可在选模完成后运行测速、公开测试和自采测试。恢复实验时需保持模型列表和数据划分一致。

以下命令可在相同输入尺寸下比较两层与四层。要复现早期四层、384×192 配置，使用 `--seg-depth 4 --seg-height 384`。`--resume` 自动采用原实验的层数和尺寸，旧版 `plan.json` 缺失层数时按四层处理。显式指定与原记录不同的层数或尺寸会拒绝恢复。

```bash
for depth in 2 4; do
  bash scripts/run_train.sh --models rf_seg --seg-depth "$depth" --seg-height 512 \
    --epochs 120 --batch 16 --workers 4 --lr 0.0002 --seed 3408 \
    --output "./output/seg_depth/d${depth}"
done
```

```bash
conda run -n draftformer --no-capture-output python -u -m draft_bench \
  --models rt rf \
  --public ./data/public_reading_multitask_original \
  --hybrid ./data/hybrid_reading \
  --output ./output/det_public/s3408_e30 \
  --epochs 30 --batch 16 --lr 0.0002 --seed 3408
```

两个根目录均采用 [YOLO 目录结构](../data/README.md)。`--hybrid` 还需提供各划分的 `{split}_draft_values.csv`，列为 `filename` 和以米计的 `true_depth`。路径可直接指向现有数据目录。程序只读源文件。在相同代码下用原命令加 `--resume` 继续中断的实验，启动时会检查清单、训练设置、设备和依赖版本、预训练文件摘要。完成训练后再次执行会重跑测速和两组测试。

- 公开集使用原版检测和分割标注。完整保留原训练、验证、测试三个划分。对解码后像素完全相同的图只记录关系，跨划分重复可能抬高公开集成绩。训练和选模不读取参考读数。公开测试图按文件名和像素与混合目录匹配，仅读数评估使用混合目录的本地参考值。
- 自采集汇集混合目录 train、val、test 中名称含 `pl_` 的图，跳过 all 镜像。逐图检查检测标注，含任一字符 5 的整张图排除。YOLO ID 0 至 8 分别为 `0 1 2 3 4 6 8 M 5`，ID 5 是字符 6。无检测标注的图仍可参与其他有标注的任务。程序核对公开和自采数据之间的像素重叠。该检查无法确认是否同船或同一视频。
- 所有模型仅在公开训练图上微调。按相同顺序和增强种子进行等比缩放、平移、颜色等增强。输入为 RGB，RF 额外使用其预训练均值和标准差。默认画布为高 512、宽 256。`rf_seg` 在骨干内部补齐步长 12 的图块，输出框和掩码均对应原画布。训练时实例掩码批次使用普通内存预取，避免耗尽锁页内存。
- `rf_seg` 将每个字符检测框独立填充为矩形掩码，水体多边形生成掩码及其外接框。缺水体标注时只生成字符实例。60 个查询逐层统一匹配，Focal、L1 和 GIoU 权重为 2、5、2，每层解码均增加掩码 BCE 与 Dice。以面积池化保留部分覆盖的前景像素，忽略填充区域。其余模型保留 100 个字符查询的检测损失和二值水域分割损失。
- AdamW 权重衰减 0.0001，骨干学习率为其余参数的 0.1 倍，首轮线性预热，余弦衰减至峰值的 0.1 倍，梯度范数上限 1。首轮、每个偶数轮和末轮运行公开验证，按字符 AP 和水域 IoU 的算术平均值选模，同分取较早一轮。所有模型选定权重后才运行测试。

## 读结果

`plan.json` 和 `manifest.json` 保存参数、数据清单、重复与排除记录。模型目录下有 `history.json`、`best.pt`、`last.pt` 和 `complete.json`。启用测试时，汇总见 `summary.json`。每个模型的 `test/` 与 `field/` 分别保存公开、自采指标、逐图读数和原尺寸预测缓存，可用于后续固定视觉输出比较估计器。

- 按查询取最高分类别。裁到图像边界并过滤零面积框。字符框 COCO AP 取 IoU 0.50 至 0.95、步长 0.05，不预设置信度门槛。AP50 只用 IoU 0.50。微平均精确率和召回率使用置信度 ≥ 0.3、IoU ≥ 0.5。无字符标注的图跳过检测计分。
- `rf_seg` 另报实例掩码 `mask_ap`、`mask_ap50`、`character_rect_mask_ap` 和 `water_mask_ap`。字符参照掩码为原始标注框填充的矩形。水体实例用原多边形计分。对水线和读数评估，只合并置信度 ≥ 0.3 的水体掩码，保留全部字符的预测分数。
- 水域按原图插值后概率大于 0.5 二值化，按有标注图的总像素汇总前景 IoU 和 Dice。水线上缘距离只在两掩码都有水的共同列上计算，先图内再图间平均，另报共同列覆盖率。
- 结构读数使用原始 M 字符和 0.3 的检测阈值。未找到原始水线的结果计缺测，保留旧算法原始输出供核验。误差单位为 cm，MAE、RMSE、中位数和 P95 按成功且有参考的图计算。覆盖率、严格小于 5 或 10 cm 的比例及超过 20 cm 的比例以全部有参考图为分母，同时单列缺测、无参考却输出读数的数量。
- 延迟在 GPU 上对同一张验证裁图测量，BF16，单张串行，预热 20 次后同步计时 100 次。包含双任务前向，排除文件读取、预处理、传输和读数。模型参数量包含两项任务头。

只在本地保留数据、权重和实验输出。测试命令为 `conda run -n draftformer python -m unittest discover -s tests -v`。
