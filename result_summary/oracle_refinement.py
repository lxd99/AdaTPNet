"""Fig. 2(b): test MRR of memory-only predictions, TPNet, and the oracle refinement of Section IV.

Reads results/oracle/oracle_refinement.json (recipes/analysis/TPNet_oracle.sh) and writes
result_summary/figure/oracle_refinement.pdf. The label above each oracle bar is the fraction of candidates
that the oracle refines, averaged over three seeds.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
results = json.load(open("results/oracle/oracle_refinement.json"))
datasets = ["tgbl-wiki", "tgbl-coin", "tgbl-comment", "tgbl-flight"]


def mean(dataset, key):
    return 100 * np.mean([results[f"{dataset}_seed{seed}"][key] for seed in range(3)])


series = [
    ("Memory", "mrr_memory", "#FDD9A6", "//"),
    ("TPNet", "mrr_tpnet", "#A6CEE3", "\\\\"),
    ("Oracle", "mrr_oracle", "#B2DF8A", "xx"),
]
fig, ax = plt.subplots(figsize=(5.2, 3.0))
width = 0.25
x = np.arange(len(datasets))
for i, (label, key, color, hatch) in enumerate(series):
    values = [mean(d, key) for d in datasets]
    bars = ax.bar(x + (i - 1) * width, values, width, label=label, color=color,
                  edgecolor="#555555", hatch=hatch, linewidth=0.8)
    if key == "mrr_oracle":
        for bar, dataset in zip(bars, datasets):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7,
                    f"{mean(dataset, 'refined_fraction'):.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=9.5)
ax.set_xlabel("Dataset", fontsize=10)
ax.set_ylabel("Test MRR (%)", fontsize=10)
ax.tick_params(axis="y", labelsize=9.5)
ax.set_ylim(50, 107)
ax.set_yticks(range(50, 101, 10))
ax.set_title("Oracle Refinement", fontsize=11)
ax.legend(loc="upper center", fontsize=9, ncol=3, frameon=True)
ax.yaxis.grid(True, linestyle="--", alpha=0.45)
ax.set_axisbelow(True)
fig.subplots_adjust(left=0.13, right=0.98, top=0.89, bottom=0.17)
os.makedirs("result_summary/figure", exist_ok=True)
plt.savefig("result_summary/figure/oracle_refinement.pdf")
