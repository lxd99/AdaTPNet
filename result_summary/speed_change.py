import json
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter
import numpy as np
import seaborn as sns
import os

os.chdir('..')
model_name = 'TPNet'
data = json.load(open(f'result_summary/table/{model_name}_speed_change.json','r'))

x = [0, 20, 40, 60, 80, 100]

# Seaborn 样式
sns.set_theme(style='whitegrid')
plt.figure(figsize=(6,6))

# 画线
for dataset in data.keys():
    plt.plot(x, data[dataset], marker='o', label=dataset, linewidth=1.5)

plt.xlabel('Memory Fraction p (%)', fontsize=12)
plt.ylabel('Test Time (min/epoch)', fontsize=12)
plt.yscale('log')

ax = plt.gca()

# 主刻度：10^n（显示为 1,10,100…）
ax.yaxis.set_major_locator(LogLocator(base=10.0))

# 次刻度线：1~9，但不显示标签
ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(1, 10), numticks=100))
ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ''))

# 刻度线样式：主刻度明显，次刻度细淡
ax.tick_params(axis='y', which='major', length=7, width=1.2)
ax.tick_params(axis='y', which='minor', length=3, width=0.7, colors='gray')

# 网格
ax.grid(which='major', linestyle='-', linewidth=0.9, alpha=0.8)
ax.grid(which='minor', linestyle='--', linewidth=0.5, alpha=0.25)

plt.title(f'Speed Change of {model_name}', fontsize=14)
plt.legend()
plt.tight_layout()
plt.savefig(f'result_summary/figure/{model_name}_speed_change.pdf', dpi=1000)
plt.show()
