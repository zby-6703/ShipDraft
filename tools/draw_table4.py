import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors
from math import pi

# ==========================================
# IEEE 期刊级图表全局格式设置
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['xtick.labelsize'] = 13
plt.rcParams['ytick.labelsize'] = 13
plt.rcParams['legend.fontsize'] = 13
plt.rcParams['legend.title_fontsize'] = 13
plt.rcParams['figure.dpi'] = 600  # 所有图表统一 600 DPI
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'

# 载入数据 (请确保路径正确)
df3 = pd.read_excel('results/tables/Comparision Experiment Table3.xlsx')
df4 = pd.read_excel('results/tables/Comparision Experiment Table4.xlsx', skiprows=2, header=None)
df4.columns = [
    'Method', 'Ours_valid', 'Ours_MADDE', 'Ours_RMSE', 'Ours_P0.05', 'Ours_P0.1',
    'Base_valid', 'Base_MADDE', 'Base_RMSE', 'Base_P0.05', 'Base_P0.1'
]
df4 = df4.dropna(subset=['Method']).reset_index(drop=True)

# 定义您期望的统一显示顺序 (用于排序和筛选)
model_order = [
    'Fast R-CNN + DeepLabV3',
    'Fast R-CNN + Mask2Former ', # 注意原表可能带空格
    'Fast R-CNN + U-Net',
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

# ---------------------------------------------------------
# 图 1: 多维帕累托权衡图 (Pareto Trade-off Plot)
# ---------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(7, 5))

# 绘制散点 (颜色映射mAP)
scatter = ax1.scatter(
    df3['Inference FPS'], df3['MAVD (px)'], 
    s=df3['Params (M)'] * 10, # 气泡大小
    c=df3['Detection mAP@50'], cmap=plt.cm.viridis,
    alpha=0.85, edgecolors='white', linewidth=1.5, zorder=3
)

# 移除帕累托前沿的计算和绘制代码...

# ========================================================
# 🎨 标签手动调位控制台 (手动防止重叠)
# 格式： '模型名': (水平偏移 px, 垂直偏移 px)
# 如果标签偏右了，把 x 改负数；如果太靠上了，把 y 改负数
# ========================================================
label_offsets = {
    'DraftFormer': (0, 15),                # 您的模型，默认向上浮动
    'YOLOv11l-MultiTask*': (0, -20),       # 向下浮动
    'Fast R-CNN + Mask2Former ': (30, 0),  # 向右浮动
    'Fast R-CNN + U-Net': (-30, -15),      # 向左下浮动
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
                 (row['Inference FPS'], row['MAVD (px)']),
                 xytext=offset, textcoords='offset points',
                 ha='center', va='bottom', fontsize=11, color=text_color, weight=weight,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.6),
                 zorder=4)

cbar = plt.colorbar(scatter, ax=ax1, pad=0.02)
cbar.set_label('Detection mAP@50', rotation=270, labelpad=15, weight='bold')

ax1.set_xlabel('Inference Speed (FPS) $\\rightarrow$', weight='bold')
ax1.set_ylabel('MAVD (px) $\\downarrow$', weight='bold')
ax1.set_title('Performance Trade-off Analysis', weight='bold', pad=15)
plt.savefig('IEEE_Plot1_Tradeoff.png', dpi=600, bbox_inches='tight')
plt.close(fig1)
print("图 1 生成完毕！(如重叠，请修改 label_offsets 字典里的坐标)")

# ---------------------------------------------------------
# 图 2: 多模态能力雷达图 (Holistic Radar Chart) - 您已优化，跳过绘制
# ---------------------------------------------------------
# (此处省略图 2 代码，请直接使用您本地已优化好的代码)


# ---------------------------------------------------------
# 图 3: 克利夫兰哑铃图 (Dumbbell Plot for MADDE Reduction)
# ---------------------------------------------------------
fig3, ax3 = plt.subplots(figsize=(8, 8))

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
    ax3.scatter(row['Base_MADDE'], i, color='#E76F51', s=140, edgecolors='black', zorder=2, label='Baseline' if i==len(df4_ordered)-1 else "")
    ax3.scatter(row['Ours_MADDE'], i, color='#2A9D8F', s=140, edgecolors='black', zorder=2, label='Our' if i==len(df4_ordered)-1 else "")
    
    # 计算并标注下降百分比
    improvement = ((row['Base_MADDE'] - row['Ours_MADDE']) / row['Base_MADDE']) * 100
    mid_x = (row['Base_MADDE'] + row['Ours_MADDE']) / 2
    ax3.text(mid_x, i + 0.22, f"↓ {improvement:.1f}%", ha='center', va='bottom', fontsize=12, color='darkgreen', weight='bold')

ax3.set_yticks(y_pos)
# 对超长文本进行换行处理，防止 Y 轴文字撑爆画布
ax3.set_yticklabels([str(m).replace(' + ', '\n+') for m in df4_ordered['Method']], fontsize=13)
ax3.set_xlabel('MADDE(m)')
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
fig4, ax4a = plt.subplots(figsize=(9, 5))
ax4b = ax4a.twinx() # 创建双Y轴

# 此处若您也希望图 4 按指定顺序，可以通过上面生成的 df4_ordered 替换 df4，代码如下：
# 若想保留原表格顺序，则把下面的 df4_ordered 改回 df4 即可。
plot_df = df4_ordered.iloc[::-1].reset_index(drop=True) # 反转回来，让 X 轴从左到右按列表顺序

x = np.arange(len(plot_df['Method']))
width = 0.35

bar1 = ax4a.bar(x - width/2, plot_df['Ours_MADDE'], width, label='MADDE (Ours)', color='#457B9D', edgecolor='black', zorder=3)
bar2 = ax4a.bar(x + width/2, plot_df['Base_MADDE'], width, label='MADDE (Baseline)', color='#A8DADC', edgecolor='black', zorder=3)

line1 = ax4b.plot(x, plot_df['Ours_P0.05'], color='#E63946', marker='D', markersize=10, linewidth=2.5, label='$P_{0.05m}$ (Ours)', zorder=4)
line2 = ax4b.plot(x, plot_df['Base_P0.05'], color='#F1FAEE', marker='o', markersize=10, markeredgecolor='#E63946', markeredgewidth=2, linewidth=2.5, linestyle='--', label='$P_{0.05m}$ (Baseline)', zorder=4)

ax4a.set_ylabel('MADDE Error (m) [Bars: Lower is Better]', weight='bold', color='#1D3557')
ax4b.set_ylabel('Accuracy $P_{0.05m}$ (%) [Lines: Higher is Better]', weight='bold', color='#E63946')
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