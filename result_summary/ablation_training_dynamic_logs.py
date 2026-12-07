"""Training trajectories of AdaTPNet and its ablation variants (seed 0), parsed from the run logs."""

import os
import re

import matplotlib.pyplot as plt

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["legend.fontsize"] = 12
plt.rcParams["xtick.labelsize"] = 12
plt.rcParams["ytick.labelsize"] = 12
plt.rcParams["pdf.fonttype"] = 42

SOURCES = {
    "tgbl-wiki": ("std", "TPNet-iclr"),
    "tgbl-coin": ("merged_thr", "TPNet"),
    "tgbl-comment": ("merged_thr", "TPNet"),
    "tgbl-flight": ("std", "TPNet"),
}
VARIANTS = [
    ("abl_nocond", "w/o. condition"),
    ("abl_nolog", "w/o. log"),
    ("abl_norank", "w/o. rank loss"),
    ("soft3", "AdaTPNet"),
]
COLORS = ["#A3C76C", "#6C8EBF", "#F6A978", "#D72638"]
LINESTYLES = [(0, (5, 1)), "--", "-.", "-"]


def parse(path):
    mrr, ratio = [], []
    for line in open(path, errors="ignore"):
        match = re.search(r"INFO:root:train (mrr|ratio), ([0-9.]+)", line)
        if match:
            (mrr if match.group(1) == "mrr" else ratio).append(float(match.group(2)))
    return mrr, ratio


os.makedirs("result_summary/figure", exist_ok=True)
for dataset, (mode, source) in SOURCES.items():
    fig, (ax_mrr, ax_ratio) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    for (prefix, label), color, linestyle in zip(VARIANTS, COLORS, LINESTYLES):
        path = f"runs/{prefix}_{mode}_{source}_{dataset}_seed0.out"
        if prefix.startswith("abl_"):
            path = f"runs/{prefix}_{source}_{dataset}_seed0.out"
        mrr, ratio = parse(path)
        epochs = list(range(1, len(mrr) + 1))
        ax_mrr.plot(epochs, mrr, label=label, color=color, linestyle=linestyle, linewidth=3)
        ax_ratio.plot(epochs[: len(ratio)], ratio, label=label, color=color, linestyle=linestyle, linewidth=3)
    ax_mrr.set_ylabel("Train MRR", fontsize=14)
    ax_mrr.set_title(dataset, fontsize=16)
    ax_mrr.grid(True, linestyle="--", alpha=0.4)
    ax_ratio.set_ylabel("Train Fraction", fontsize=14)
    ax_ratio.set_xlabel("Epochs", fontsize=14)
    ax_ratio.grid(True, linestyle="--", alpha=0.4)
    ax_mrr.legend()
    ax_ratio.legend()
    plt.tight_layout()
    out = f"result_summary/figure/ablation_{dataset}_train_metrics_seed0.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)
