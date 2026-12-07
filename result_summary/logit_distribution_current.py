"""Fig. 2(b) and the supplementary logit figures from the stored test logits of the current pipeline (seed 0).

For each dataset, the memory and embedding logits of positive and negative candidates are binned into 200 shared bins
between the 0.05th and 99.95th percentiles, and each of the four histograms is normalized to unit area. tgbl-wiki uses
the memory head of the main results (memory tag iclr). The script also prints how reliable a memory logit below -5 is.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MEMORY_TAG = {"tgbl-wiki": "_iclr", "tgbl-coin": "", "tgbl-comment": "", "tgbl-flight": ""}
GROUPS = [
    ("memory_pos", "Positive Memory", "#E69F00", 0.5),
    ("embed_pos", "Positive Embedding", "#FDD9A6", 0.4),
    ("memory_neg", "Negative Memory", "#0072B2", 0.5),
    ("embed_neg", "Negative Embedding", "#A6CEE3", 0.4),
]
CHUNK = 50000

for dataset, tag in MEMORY_TAG.items():
    base = f"dataset/{dataset}/TPNet_seed0_test_ratio100"
    M = np.load(f"{base}_memory_logit{tag}.npy", mmap_mode="r")
    E = np.load(f"{base}_embedding_logit.npy", mmap_mode="r")
    rows = np.linspace(0, len(M) - 1, min(len(M), 200000)).astype(int)
    sample = np.concatenate([np.asarray(M[rows]).ravel(), np.asarray(E[rows]).ravel()])
    lo, hi = np.percentile(sample, [0.05, 99.95])
    edges = np.linspace(lo, hi, 201)
    counts = {key: np.zeros(200) for key, *_ in GROUPS}
    pos_below = neg_below = pos_total = neg_total = 0
    for start in range(0, len(M), CHUNK):
        m = np.asarray(M[start:start + CHUNK], dtype=np.float32)
        e = np.asarray(E[start:start + CHUNK], dtype=np.float32)
        counts["memory_pos"] += np.histogram(m[:, 0], edges)[0]
        counts["embed_pos"] += np.histogram(e[:, 0], edges)[0]
        counts["memory_neg"] += np.histogram(m[:, 1:], edges)[0]
        counts["embed_neg"] += np.histogram(e[:, 1:], edges)[0]
        pos_below += int((m[:, 0] < -5).sum())
        neg_below += int((m[:, 1:] < -5).sum())
        pos_total += m.shape[0]
        neg_total += m[:, 1:].size
    print(f"{dataset}: positives with memory logit < -5: {pos_below / pos_total:.2%}; "
          f"negatives with memory logit < -5: {neg_below / neg_total:.2%}; "
          f"share of negatives among candidates below -5: {neg_below / (neg_below + pos_below):.4%}")

    width = edges[1] - edges[0]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for key, label, color, alpha in GROUPS:
        density = counts[key] / (counts[key].sum() * width)
        ax.stairs(density, edges, fill=True, color=color, alpha=alpha, label=label)
        ax.stairs(density, edges, color="#555555", linewidth=0.3)
    ax.set_title(f"Logits of {dataset}", fontsize=10)
    ax.set_xlabel("Logit Value", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, loc="upper left", frameon=True)
    plt.tight_layout()
    os.makedirs("result_summary/figure", exist_ok=True)
    plt.savefig(f"result_summary/figure/{dataset}_logit_distribution_current.pdf")
    plt.close(fig)
