import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors
from math import pi

# ==========================================
# IEEE 期刊级图表全局格式设置
# ==========================================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 600  # 所有图表统一 600 DPI
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'

# 载入数据 (请确保路径正确)
df3 = pd.read_excel(r'results/tables/table3.xlsx')
df4 = pd.read_excel(r'results/tables/table4.xlsx', skiprows=2, header=None)
df4.columns = [
    'Method', 'Ours_valid', 'Ours_MADDE', 'Ours_RMSE', 'Ours_P0.05', 'Ours_P0.1',
    'Base_valid', 'Base_MADDE', 'Base_RMSE', 'Base_P0.05', 'Base_P0.1'
]
df4 = df4.dropna(subset=['Method']).reset_index(drop=True)

# 定义您期望的统一显示顺序 (用于排序和筛选)
model_order = [
    'Faster R-CNN + DeepLabV3',
    'Faster R-CNN + Mask2Former ', # 注意原表可能带空格
    'Faster R-CNN + U-Net',
    'Deformable DETR + DeepLabV3', 
    'Deformable DETR + Mask2Former', 
    'Deformable DETR + U-Net',
    'RT-DETR + YOLOv11l-seg ',
    'YOLOv11l + YOLOv11l-seg',
    'YOLOv11l-MultiTask*',
    'HybridNet',
    'YOLOP',
    'DraftFormer'
]

# 图 1 横轴可配置参数
PLOT1_X_MIN = 10
PLOT1_X_MAX = 120
PLOT1_X_BREAK = 60
PLOT1_X_STEP_LEFT = 5
PLOT1_X_STEP_RIGHT = 60


def plot1_map_x(x_val):
    """分段映射横轴: [10,60]每10等距, (60,120]每30等距。"""
    if x_val <= PLOT1_X_BREAK:
        return (x_val - PLOT1_X_MIN) / PLOT1_X_STEP_LEFT
    left_span_units = (PLOT1_X_BREAK - PLOT1_X_MIN) / PLOT1_X_STEP_LEFT
    return left_span_units + (x_val - PLOT1_X_BREAK) / PLOT1_X_STEP_RIGHT


left_ticks = np.arange(PLOT1_X_MIN, PLOT1_X_BREAK + 1, PLOT1_X_STEP_LEFT)
right_ticks = np.arange(PLOT1_X_BREAK + PLOT1_X_STEP_RIGHT, PLOT1_X_MAX + 1, PLOT1_X_STEP_RIGHT)
plot1_actual_ticks = np.concatenate([left_ticks, right_ticks])
if PLOT1_X_MAX not in plot1_actual_ticks:
    plot1_actual_ticks = np.append(plot1_actual_ticks, PLOT1_X_MAX)
plot1_actual_ticks = np.unique(plot1_actual_ticks)
plot1_mapped_ticks = [plot1_map_x(v) for v in plot1_actual_ticks]

# ---------------------------------------------------------
# 图 1: 多维帕累托权衡图 (Pareto Trade-off Plot)
# ---------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(9, 5))

# 绘制散点 (颜色映射mAP)
scatter = ax1.scatter(
    df3['Inference FPS'].apply(plot1_map_x), df3['MAVD (px)'], 
    s=df3['Params (M)'] * 5, # 气泡大小
    c=df3['Detection mAP50'], cmap=plt.cm.viridis,
    alpha=0.85, edgecolors='white', linewidth=1.5, zorder=3
)

# 移除帕累托前沿的计算和绘制代码...

# ========================================================
# 🎨 标签手动调位控制台 (手动防止重叠)
# 格式： '模型名': (水平偏移 px, 垂直偏移 px)
# 如果标签偏右了，把 x 改负数；如果太靠上了，把 y 改负数
# ========================================================
label_offsets = {
    'Faster R-CNN + DeepLabV3': (40, -10),
    'Faster R-CNN + Mask2Former':(15, -35),
    'Faster R-CNN + U-Net':(30, -25),
    'Deformable DETR + DeepLabV3':(-45, -10),
    'Deformable DETR + Mask2Former':(-7, 12),
    'Deformable DETR + U-Net':(10, 20),
    'RT-DETR + YOLOv11l-seg':(-15, 15),
    'YOLOv11l + YOLOv11l-seg':(20,-30),
    'DraftFormer': (0, 15),                # 您的模型，默认向上浮动
    'YOLOv11l-MultiTask*': (0, 10), 
    'YOLOP' :(-15, 0),     # 向下浮动
    # 如果没在这里配置的模型，默认偏移 (0, 10)
}

# 添加带背景框的智能标签
for i, row in df3.iterrows():
    m_name = row['Method']
    # 判断是否是主角 DraftFormer
    is_ours = ('DraftFormer' in str(m_name))
    
    text_color = 'darkred' if is_ours else 'black'
    weight = 'bold' if is_ours else 'normal'
    
    # 从字典获取偏移量，如果没有则默认 (0, 10)
    offset = label_offsets.get(m_name.strip(), (0, 10)) 
    
    ax1.annotate(m_name.replace('+', '\n+'), 
                 (plot1_map_x(row['Inference FPS']), row['MAVD (px)']),
                 xytext=offset, textcoords='offset points',
                 ha='center', va='bottom', fontsize=8, color=text_color, weight=weight,
                 bbox=dict(boxstyle="round,pad=0.2", fc="none", ec="none", alpha=0.6),
                 zorder=4)

cbar = plt.colorbar(scatter, ax=ax1, pad=0.02)
cbar.set_label('Detection mAP50', rotation=270, labelpad=15, weight='bold')

# 按配置设置横轴范围和刻度
ax1.set_xlim(plot1_map_x(PLOT1_X_MIN), plot1_map_x(PLOT1_X_MAX))
ax1.set_xticks(plot1_mapped_ticks)
ax1.set_xticklabels([str(int(v)) for v in plot1_actual_ticks])

ax1.set_xlabel('Inference Speed (FPS) $\\rightarrow$', weight='bold')
ax1.set_ylabel('MAVD (px) $\\downarrow$', weight='bold')
ax1.set_title('Performance Trade-off Analysis', weight='bold', pad=15)
plt.savefig('IEEE_Plot1_Tradeoff.png', dpi=600, bbox_inches='tight')
plt.close(fig1)
print("图 1 生成完毕！(如重叠，请修改 label_offsets 字典里的坐标)")

# ==========================================
# 图 2: 多模态能力雷达图 (Holistic Radar Chart) for Top 12 Models
# ==========================================

# 您提供的 12 个对比模型
models_to_compare = [
    'Faster R-CNN + DeepLabV3',
    'Faster R-CNN + Mask2Former ',
    'Faster R-CNN + U-Net',
    'Deformable DETR + DeepLabV3', 
    'Deformable DETR + Mask2Former', 
    'Deformable DETR + U-Net',
    'RT-DETR + YOLOv11l-seg ',
    'YOLOv11l + YOLOv11l-seg',
    'YOLOv11l-MultiTask*',
    'HybridNet',
    'YOLOP',
    'DraftFormer'
]

# 提取这些模型的数据
df_radar = df3[df3['Method'].isin(models_to_compare)].copy()

# 定义雷达图的5个评估维度
categories = ['mAP@50', 'mIoU', 'Inference FPS', '1 / MAVD', '1 / Params ']
N = len(categories)

# 数据归一化处理 (将所有指标映射到 0~1 之间)
norm_data = {}
for m in models_to_compare:
    # 确保模型名称匹配，避免因找不到模型报错
    matched_rows = df_radar[df_radar['Method'].str.strip() == m.strip()]
    if matched_rows.empty:
        print(f"警告: 数据表中未找到模型 '{m}'，请检查名称拼写或空格！")
        continue
    
    row = matched_rows.iloc[0]
    vals = [
        row['Detection mAP50'],
        row['Segmentation mIoU'],
        row['Inference FPS'],
        1.0 / row['MAVD (px)'],  
        1.0 / row['Params (M)']  
    ]
    norm_data[m] = vals

# 提取最大最小值进行全局 Min-Max 归一化
max_vals = np.max(list(norm_data.values()), axis=0)
min_vals = np.min(list(norm_data.values()), axis=0)
range_vals = max_vals - min_vals
range_vals[range_vals == 0] = 1 # 防止除以0

for m in norm_data:
    norm_data[m] = (norm_data[m] - min_vals) / range_vals

# 计算雷达图的角度
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1] # 闭合多边形

# 开始绘图 (拉宽画布，给右侧图例留出充足空间)
fig2, ax2 = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))
ax2.set_theta_offset(pi / 2)   # 将第一个轴放在正上方
ax2.set_theta_direction(-1)    # 顺时针绘制

# 绘制 X 轴标签
plt.xticks(angles[:-1], categories, size=11, weight='bold')

# 绘制 Y 轴刻度
ax2.set_rlabel_position(0)
plt.yticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.50", "0.75", "Max"], color="grey", size=9)
plt.ylim(0, 1.1)

# ================= 论文级配色与线型策略 =================
# 11 种高质量学术冷暖对比色 (分配给 Baseline，不包含刺眼的纯色)
baseline_colors = [
    '#1D3557', '#457B9D', '#2A9D8F', '#E9C46A', '#F4A261', 
    '#E76F51', '#6A4C93', '#8AB17D', '#5C6B73', '#0077B6', "#D7CB71"
]
baseline_linestyles = ['--', '-.', ':'] # Baseline 专用的三种虚线

baseline_idx = 0

for m in models_to_compare:
    if m not in norm_data: continue # 跳过不存在的模型
    
    values = list(norm_data[m])
    values += values[:1] # 闭合多边形
    
    # 针对您的模型 DraftFormer 进行视觉高亮
    is_ours = ('DraftFormer' in m)
    
    if is_ours:
        color = '#E63946'           # 醒目的绛红色
        linewidth = 3.5             # 加粗线条
        linestyle = '-'             # 实线
        alpha = 0.25                # 内部带半透明填充
        zorder = 10                 # 图层置于最顶层，不会被 Baseline 遮挡
    else:
        color = baseline_colors[baseline_idx % len(baseline_colors)]
        linestyle = baseline_linestyles[baseline_idx % len(baseline_linestyles)]
        linewidth = 1.2             # 较细线条
        alpha = 0.0                 # Baseline *坚决不填充*，避免雷达图变脏糊成一团
        zorder = 2                  # 置于底层
        baseline_idx += 1
    
    # 绘制折线
    ax2.plot(angles, values, color=color, linewidth=linewidth, linestyle=linestyle, label=m.strip(), zorder=zorder)
    # 绘制填充 (仅自己的模型填充)
    if alpha > 0:
        ax2.fill(angles, values, color=color, alpha=alpha, zorder=zorder)

# ================= 优化图例与布局 =================
# bbox_to_anchor 定位在右下角偏外侧，ncol=1 排成一竖列，不会遮挡雷达图
plt.legend(
    loc='center left', 
    bbox_to_anchor=(1.0, 0.2), # 放在雷达图的正右侧偏中
    framealpha=0.9, 
    fontsize=10, 
    ncol=1,                     # 如果一列太长，可改为 ncol=2
    title='Evaluated Models',
    title_fontproperties={'weight':'bold', 'size':11}
)

plt.title('Holistic Capability Comparison (Normalized)', size=15, weight='bold', y=1.12)

# 防止图例被切掉，采用 tight_layout 并且手动留出右侧空间
plt.subplots_adjust(right=0.65) # 将主图压缩在左侧 65% 的区域，右边全部留给图例

plt.savefig('IEEE_Plot2_Radar_Chart.png', dpi=600, bbox_inches='tight')
plt.close(fig2)
print("图 2 (雷达图) 生成完毕！")


# ---------------------------------------------------------
# 图 3: 克利夫兰哑铃图 (Dumbbell Plot for MADDE Reduction)
# ---------------------------------------------------------
fig3, ax3 = plt.subplots(figsize=(7, 6))

# 根据您指定的列表进行强制排序
# 1. 先过滤出列表中存在的模型
df4_ordered = df4[df4['Method'].str.strip().isin([m.strip() for m in model_order])].copy()
# 2. 将 Method 列转换为有序分类类型
df4_ordered['Method'] = pd.Categorical(df4_ordered['Method'].str.strip(), categories=[m.strip() for m in model_order], ordered=True)
# 3. 按指定的顺序排序，但是要 ascending=False 反向一下，这样第一个元素才会画在 Y 轴最上面
df4_ordered = df4_ordered.sort_values('Method', ascending=False).reset_index(drop=True)

y_pos = np.arange(len(df4_ordered))

for i, row in df4_ordered.iterrows():
    # 绘制连接线
    ax3.plot([row['Ours_MADDE'], row['Base_MADDE']], [i, i], color='gray', linestyle='-', linewidth=2, zorder=1)
    
    # 绘制 Baseline 和 Ours 的散点
    ax3.scatter(row['Base_MADDE'], i, color='#E76F51', s=120, edgecolors='black', zorder=2, label='Baseline' if i==len(df4_ordered)-1 else "")
    ax3.scatter(row['Ours_MADDE'], i, color='#2A9D8F', s=120, edgecolors='black', zorder=2, label='Our' if i==len(df4_ordered)-1 else "")
    
    # 计算并标注下降百分比
    improvement = ((row['Base_MADDE'] - row['Ours_MADDE']) / row['Base_MADDE']) * 100
    mid_x = (row['Base_MADDE'] + row['Ours_MADDE']) / 2
    # 增加字体大小使其更清晰
    ax3.text(mid_x, i + 0.18, f"↓ {improvement:.1f}%", ha='center', va='bottom', fontsize=10, color='darkgreen', weight='bold')

ax3.set_yticks(y_pos)
# 对超长文本进行换行处理，防止 Y 轴文字撑爆画布
ax3.set_yticklabels([str(m).replace(' + ', '\n+') for m in df4_ordered['Method']], fontsize=10)
ax3.set_xlabel('MADDE (m)')
ax3.set_title('Impact of Structure-Constrained Algorithm on MADDE Reduction', weight='bold', pad=15)

# 图例位置微调
ax3.legend(loc='lower right', framealpha=0.9, title='Algorithm Variant')
ax3.grid(axis='y', linestyle='', alpha=0) 
ax3.grid(axis='x', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('IEEE_Plot3_Dumbbell_Plot.png', dpi=600, bbox_inches='tight')
plt.close(fig3)
print("图 3 生成完毕！(已按照指定列表由上到下顺序排布)")


# ---------------------------------------------------------
# 图 4: 双轴复合性能对比图 (Dual-Axis Complex Combo Chart)
# ---------------------------------------------------------
# (图 4 保持原样，由于您不需要改动，此处仅做 600dpi 的兼容输出)
fig4, ax4a = plt.subplots(figsize=(12, 6))
ax4b = ax4a.twinx() # 创建双Y轴

# 此处若您也希望图 4 按指定顺序，可以通过上面生成的 df4_ordered 替换 df4，代码如下：
# 若想保留原表格顺序，则把下面的 df4_ordered 改回 df4 即可。
plot_df = df4_ordered.iloc[::-1].reset_index(drop=True) # 反转回来，让 X 轴从左到右按列表顺序

x = np.arange(len(plot_df['Method']))
width = 0.35

bar1 = ax4a.bar(x - width/2, plot_df['Ours_MADDE'], width, label='MADDE (Ours)', color='#457B9D', edgecolor='black', zorder=3)
bar2 = ax4a.bar(x + width/2, plot_df['Base_MADDE'], width, label='MADDE (Baseline)', color='#A8DADC', edgecolor='black', zorder=3)

line1 = ax4b.plot(x, plot_df['Ours_P0.05'], color='#E63946', marker='D', markersize=8, linewidth=2, label='$P_{0.05m}$ (Ours)', zorder=4)
line2 = ax4b.plot(x, plot_df['Base_P0.05'], color='#F1FAEE', marker='o', markersize=8, markeredgecolor='#E63946', markeredgewidth=2, linewidth=2, linestyle='--', label='$P_{0.05m}$ (Baseline)', zorder=4)

ax4a.set_ylabel('MADDE Error (m) $\\downarrow$', weight='bold', color='black')
ax4b.set_ylabel('Accuracy $P_{0.05m}$ (%) $\\uparrow$', weight='bold', color='black')
ax4a.set_xticks(x)
ax4a.set_xticklabels([str(m).replace(' + ', '\n+') for m in plot_df['Method']], rotation=45, ha='right')

lines_bars = [bar1, bar2, line1[0], line2[0]]
labels = [l.get_label() for l in lines_bars]
ax4a.legend(lines_bars, labels, loc='upper left', bbox_to_anchor=(0.01, 1), framealpha=0.9, ncol=2)

ax4a.set_title('Dual-Axis Comparison: MADDE Error vs. $P_{0.05m}$ Accuracy', weight='bold', pad=15)
ax4a.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('IEEE_Plot4_DualAxis_Combo.png', dpi=600, bbox_inches='tight')
plt.close(fig4)
print("图 4 生成完毕！")


# ---------------------------------------------------------
# 图 4.1: 图4变体（将 P0.05 线替换为 mAP50 与 mIoU）
# ---------------------------------------------------------
fig41, ax41a = plt.subplots(figsize=(7,6))
ax41b = ax41a.twinx() # 创建双Y轴

# 用去空格后的 Method 进行对齐，避免因尾随空格匹配失败
plot_df41 = plot_df.copy()
plot_df41['Method_key'] = plot_df41['Method'].astype(str).str.strip()

df3_metric = df3[['Method', 'Detection mAP50', 'Segmentation mIoU']].copy()
df3_metric['Method_key'] = df3_metric['Method'].astype(str).str.strip()

plot_df41 = pd.merge(
    plot_df41,
    df3_metric[['Method_key', 'Detection mAP50', 'Segmentation mIoU']],
    on='Method_key',
    how='left'
)

x41 = np.arange(len(plot_df41['Method']))

bar41_1 = ax41a.bar(x41, plot_df41['Ours_MADDE'], width, label='MADDE', color='#4F81BD', edgecolor='black', zorder=3)

line41_1 = ax41b.plot(x41, plot_df41['Detection mAP50'], color='#F79646', marker='o', markersize=6, linewidth=2, linestyle='--', label='mAP50', zorder=4)
line41_2 = ax41b.plot(x41, plot_df41['Segmentation mIoU'], color='#9BBB59', marker='D', markersize=6, linewidth=2, label='mIoU', zorder=4)

ax41a.set_ylabel('MADDE (m) $\\downarrow$', weight='bold', color='black')
ax41b.set_ylabel('Detection/Segmentation Score $\\uparrow$', weight='bold', color='black')
ax41a.set_yticks([0.0, 0.1, 0.3, 0.6, 0.9, 1.2, 1.4])
ax41a.set_ylim(0.0, 1.4)
ax41a.set_xticks(x41)
ax41a.set_xticklabels([str(m).replace(' + ', '\n+') for m in plot_df41['Method']], rotation=45, ha='right')

lines_bars41 = [bar41_1, line41_1[0], line41_2[0]]
labels41 = [l.get_label() for l in lines_bars41]
ax41a.legend(lines_bars41, labels41, loc='upper left', bbox_to_anchor=(0.01, 1), framealpha=0.9, ncol=3)

ax41a.set_title('Dual-Axis Comparison: MADDE Error vs. mAP50/mIoU', weight='bold', pad=15)
ax41a.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('IEEE_Plot4_1_DualAxis_Combo_mAP_mIoU.png', dpi=600, bbox_inches='tight')
plt.close(fig41)
print("图 4.1 生成完毕！")


# ---------------------------------------------------------
# 图 5 / 图 6: 检测与分割指标分别对物理误差散点图 (Scatter Plot)
# 图 5 X: Detection mAP50
# 图 6 X: Segmentation mIoU
# Y: Ours_MADDE (仅使用我们的算法结果)
# ---------------------------------------------------------
# 为避免名称尾随空格导致匹配失败，统一使用 strip 后的模型名进行关联
df3_scatter = df3[['Method', 'Detection mAP50', 'Segmentation mIoU']].copy()
df3_scatter['Method_key'] = df3_scatter['Method'].astype(str).str.strip()

df4_scatter = df4[['Method', 'Ours_MADDE']].copy()
df4_scatter['Method_key'] = df4_scatter['Method'].astype(str).str.strip()

scatter_df = pd.merge(
    df3_scatter[['Method_key', 'Detection mAP50', 'Segmentation mIoU']],
    df4_scatter[['Method_key', 'Ours_MADDE']],
    on='Method_key',
    how='inner'
)

if scatter_df.empty:
    print("警告: 图 5 和图 6 未生成，table3 与 table4 没有可匹配的模型名称。")
else:
    scatter_df = scatter_df.dropna(subset=['Detection mAP50', 'Segmentation mIoU', 'Ours_MADDE']).copy()

    # 分段映射：X 轴 [0.5,0.8] 压缩为 1 个单位；(0.8,0.95] 每 0.025 为 1 个单位
    def plot56_map_x(x_val):
        if x_val <= 0.8:
            return (x_val - 0.5) / 0.3
        return 1.0 + (x_val - 0.8) / 0.025

    # 分段映射：Y 轴 [0,0.2] 每 0.04 为 1 个单位；(0.2,1.4] 压缩为 1 个单位
    def plot56_map_y(y_val):
        if y_val <= 0.2:
            return y_val / 0.04
        return 5.0 + (y_val - 0.2) / 1.2

    x_ticks_actual = np.concatenate(([0.5, 0.8], np.arange(0.825, 0.951, 0.025)))
    x_ticks_actual = np.unique(np.round(x_ticks_actual, 3))
    x_ticks_mapped = [plot56_map_x(v) for v in x_ticks_actual]

    y_ticks_actual = np.concatenate((np.arange(0.0, 0.201, 0.04), [1.4]))
    y_ticks_actual = np.unique(np.round(y_ticks_actual, 3))
    y_ticks_mapped = [plot56_map_y(v) for v in y_ticks_actual]

    # 每个模型使用不同颜色，图 5 与图 6 保持一致
    method_keys = list(dict.fromkeys(scatter_df['Method_key'].tolist()))
    cmap = plt.cm.get_cmap('tab20', max(len(method_keys), 1))
    method_color = {m: mcolors.to_hex(cmap(i)) for i, m in enumerate(method_keys)}
    scatter_df['point_color'] = scatter_df['Method_key'].map(method_color)

    # 图 5: mAP vs Ours_MADDE
    fig5, ax5 = plt.subplots(figsize=(10, 7))
    ax5.scatter(
        scatter_df['Detection mAP50'].apply(plot56_map_x),
        scatter_df['Ours_MADDE'].apply(plot56_map_y),
        s=120,
        c=scatter_df['point_color'],
        edgecolors='black',
        alpha=0.9,
        zorder=3
    )

    for _, row in scatter_df.iterrows():
        is_ours = ('DraftFormer' in row['Method_key'])
        ax5.annotate(
            row['Method_key'].replace(' + ', '\n+'),
            (plot56_map_x(row['Detection mAP50']), plot56_map_y(row['Ours_MADDE'])),
            xytext=(6, 6 if is_ours else 4),
            textcoords='offset points',
            fontsize=9,
            color='darkred' if is_ours else 'black',
            weight='bold' if is_ours else 'normal'
        )

    if len(scatter_df) >= 2:
        coeffs = np.polyfit(scatter_df['Detection mAP50'], scatter_df['Ours_MADDE'], 1)
        x_line = np.linspace(scatter_df['Detection mAP50'].min(), scatter_df['Detection mAP50'].max(), 100)
        y_line = coeffs[0] * x_line + coeffs[1]
        ax5.plot(
            [plot56_map_x(v) for v in x_line],
            [plot56_map_y(v) for v in y_line],
            linestyle='--',
            linewidth=1.8,
            color='#1D3557',
            alpha=0.8,
            label='Linear trend'
        )
        ax5.legend(loc='best', framealpha=0.9)

    ax5.set_xlim(plot56_map_x(0.5), plot56_map_x(0.95))
    ax5.set_ylim(plot56_map_y(0.0), plot56_map_y(1.4))
    ax5.set_xticks(x_ticks_mapped)
    ax5.set_xticklabels([f"{v:.3f}".rstrip('0').rstrip('.') for v in x_ticks_actual])
    ax5.set_yticks(y_ticks_mapped)
    ax5.set_yticklabels([f"{v:.2f}".rstrip('0').rstrip('.') for v in y_ticks_actual])

    ax5.set_xlabel('Detection mAP50', weight='bold')
    ax5.set_ylabel('Physical Error MADDE (Ours Only, m)', weight='bold')
    ax5.set_title('Detection mAP50 vs. Structure-Constrained MADDE', weight='bold', pad=15)
    ax5.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig('IEEE_Plot5_Scatter_mAP_vs_OursMADDE.png', dpi=600, bbox_inches='tight')
    plt.close(fig5)
    print("图 5 生成完毕！")

    # 图 6: mIoU vs Ours_MADDE
    fig6, ax6 = plt.subplots(figsize=(10, 7))
    ax6.scatter(
        scatter_df['Segmentation mIoU'].apply(plot56_map_x),
        scatter_df['Ours_MADDE'].apply(plot56_map_y),
        s=120,
        c=scatter_df['point_color'],
        edgecolors='black',
        alpha=0.9,
        zorder=3
    )

    for _, row in scatter_df.iterrows():
        is_ours = ('DraftFormer' in row['Method_key'])
        ax6.annotate(
            row['Method_key'].replace(' + ', '\n+'),
            (plot56_map_x(row['Segmentation mIoU']), plot56_map_y(row['Ours_MADDE'])),
            xytext=(6, 6 if is_ours else 4),
            textcoords='offset points',
            fontsize=9,
            color='darkred' if is_ours else 'black',
            weight='bold' if is_ours else 'normal'
        )

    if len(scatter_df) >= 2:
        coeffs = np.polyfit(scatter_df['Segmentation mIoU'], scatter_df['Ours_MADDE'], 1)
        x_line = np.linspace(scatter_df['Segmentation mIoU'].min(), scatter_df['Segmentation mIoU'].max(), 100)
        y_line = coeffs[0] * x_line + coeffs[1]
        ax6.plot(
            [plot56_map_x(v) for v in x_line],
            [plot56_map_y(v) for v in y_line],
            linestyle='--',
            linewidth=1.8,
            color='#1D3557',
            alpha=0.8,
            label='Linear trend'
        )
        ax6.legend(loc='best', framealpha=0.9)

    ax6.set_xlim(plot56_map_x(0.5), plot56_map_x(0.95))
    ax6.set_ylim(plot56_map_y(0.0), plot56_map_y(1.4))
    ax6.set_xticks(x_ticks_mapped)
    ax6.set_xticklabels([f"{v:.3f}".rstrip('0').rstrip('.') for v in x_ticks_actual])
    ax6.set_yticks(y_ticks_mapped)
    ax6.set_yticklabels([f"{v:.2f}".rstrip('0').rstrip('.') for v in y_ticks_actual])

    ax6.set_xlabel('Segmentation mIoU', weight='bold')
    ax6.set_ylabel('Physical Error MADDE (Ours Only, m)', weight='bold')
    ax6.set_title('Segmentation mIoU vs. Structure-Constrained MADDE', weight='bold', pad=15)
    ax6.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig('IEEE_Plot6_Scatter_mIoU_vs_OursMADDE.png', dpi=600, bbox_inches='tight')
    plt.close(fig6)
    print("图 6 生成完毕！")

    # 图 7: 加权综合分数 vs Ours_MADDE
    # 默认权重 0.5 / 0.5，可按需调整
    WEIGHT_MAP50 = 0.3
    WEIGHT_MIOU = 0.7
    weight_sum = WEIGHT_MAP50 + WEIGHT_MIOU
    if weight_sum == 0:
        WEIGHT_MAP50_NORM = 0.5
        WEIGHT_MIOU_NORM = 0.5
    else:
        WEIGHT_MAP50_NORM = WEIGHT_MAP50 / weight_sum
        WEIGHT_MIOU_NORM = WEIGHT_MIOU / weight_sum

    scatter_df['Weighted_Score'] = (
        WEIGHT_MAP50_NORM * scatter_df['Detection mAP50'] +
        WEIGHT_MIOU_NORM * scatter_df['Segmentation mIoU']
    )

    fig7, ax7 = plt.subplots(figsize=(10, 7))
    ax7.scatter(
        scatter_df['Weighted_Score'].apply(plot56_map_x),
        scatter_df['Ours_MADDE'].apply(plot56_map_y),
        s=120,
        c=scatter_df['point_color'],
        edgecolors='black',
        alpha=0.9,
        zorder=3
    )

    for _, row in scatter_df.iterrows():
        is_ours = ('DraftFormer' in row['Method_key'])
        ax7.annotate(
            row['Method_key'].replace(' + ', '\n+'),
            (plot56_map_x(row['Weighted_Score']), plot56_map_y(row['Ours_MADDE'])),
            xytext=(6, 6 if is_ours else 4),
            textcoords='offset points',
            fontsize=9,
            color='darkred' if is_ours else 'black',
            weight='bold' if is_ours else 'normal'
        )

    if len(scatter_df) >= 2:
        coeffs = np.polyfit(scatter_df['Weighted_Score'], scatter_df['Ours_MADDE'], 1)
        x_line = np.linspace(scatter_df['Weighted_Score'].min(), scatter_df['Weighted_Score'].max(), 100)
        y_line = coeffs[0] * x_line + coeffs[1]
        ax7.plot(
            [plot56_map_x(v) for v in x_line],
            [plot56_map_y(v) for v in y_line],
            linestyle='--',
            linewidth=1.8,
            color='#1D3557',
            alpha=0.8,
            label='Linear trend'
        )
        ax7.legend(loc='best', framealpha=0.9)

    ax7.set_xlim(plot56_map_x(0.5), plot56_map_x(0.95))
    ax7.set_ylim(plot56_map_y(0.0), plot56_map_y(1.4))
    ax7.set_xticks(x_ticks_mapped)
    ax7.set_xticklabels([f"{v:.3f}".rstrip('0').rstrip('.') for v in x_ticks_actual])
    ax7.set_yticks(y_ticks_mapped)
    ax7.set_yticklabels([f"{v:.2f}".rstrip('0').rstrip('.') for v in y_ticks_actual])

    ax7.set_xlabel(
        f'Weighted Score = {WEIGHT_MAP50_NORM:.2f}*mAP50 + {WEIGHT_MIOU_NORM:.2f}*mIoU',
        weight='bold'
    )
    ax7.set_ylabel('Physical Error MADDE (Ours Only, m)', weight='bold')
    ax7.set_title('Weighted mAP50/mIoU Score vs. Structure-Constrained MADDE', weight='bold', pad=15)
    ax7.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig('IEEE_Plot7_Scatter_WeightedScore_vs_OursMADDE.png', dpi=600, bbox_inches='tight')
    plt.close(fig7)
    print("图 7 生成完毕！")