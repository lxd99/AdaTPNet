"""Fig. 2(a): test-split runtime of TPNet under random memory assignment fractions p.

Redrawn with the same figsize and margins as oracle_refinement.py from the exact coordinates
recorded in the original TPNet_speed_change.pdf.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

x = [0, 20, 40, 60, 80, 100]
data = {
    "tgbl-wiki":    [10.07, 7.98, 6.14, 4.05, 2.08, 0.15],
    "tgbl-coin":    [32.89, 27.37, 20.99, 15.06, 8.97, 2.07],
    "tgbl-comment": [67.06, 55.90, 43.28, 30.78, 18.70, 4.83],
    "tgbl-flight":  [94.85, 79.64, 61.80, 44.59, 24.78, 4.62],
}
colors = {
    "tgbl-wiki":    "#4C72B0",
    "tgbl-coin":    "#DD8452",
    "tgbl-comment": "#55A868",
    "tgbl-flight":  "#C44E52",
}

fig, ax = plt.subplots(figsize=(5.2, 3.0))
for dataset, values in data.items():
    ax.plot(x, values, marker="o", markersize=4.5, linewidth=1.6,
            color=colors[dataset], label=dataset)

ax.set_xlabel("Memory Fraction p (%)", fontsize=10)
ax.set_ylabel("Test Runtime (min)", fontsize=10)
ax.set_yscale("log")
ax.set_xticks(x)
ax.tick_params(axis="both", which="major", labelsize=9.5)
ax.yaxis.set_major_locator(LogLocator(base=10.0))
ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(1, 10), numticks=100))
ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))
ax.grid(True, which="major", linestyle="--", alpha=0.45)
ax.grid(True, which="minor", linestyle=":", alpha=0.22)
ax.set_axisbelow(True)
ax.set_title("Speed Change of TPNet", fontsize=11)
ax.legend(loc="lower left", fontsize=9, frameon=True)
fig.subplots_adjust(left=0.13, right=0.98, top=0.89, bottom=0.17)
os.makedirs("result_summary/figure", exist_ok=True)
plt.savefig("result_summary/figure/TPNet_speed_change.pdf")
