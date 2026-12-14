"""Rule-based selector vs. AdaTPNet on the stored test logits (current pipeline).

The rule keeps the memory score of a candidate when it is at most a threshold and uses the
embedding score otherwise. Thresholds are quantiles of the test memory logits, which favors
the rule baseline. MRR follows the TGB definition and is averaged over batches of 200 queries,
matching the evaluation of the selector.

Pass --from_json to re-render the PDFs directly from results/selection/rule_comparison_current.json.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

DATASETS = {
    "tgbl-wiki": {"memory_tag": "iclr", "result": "soft3_std_link_TPNet-iclr_tgbl-wiki_supvd_sNet_seed{seed}.json"},
    "tgbl-coin": {"memory_tag": None, "result": "soft3_merged_thr_link_TPNet_tgbl-coin_supvd_sNet_seed{seed}.json"},
    "tgbl-comment": {"memory_tag": None, "result": "soft3_merged_thr_link_TPNet_tgbl-comment_supvd_sNet_seed{seed}.json"},
    "tgbl-flight": {"memory_tag": None, "result": "soft3_std_link_TPNet_tgbl-flight_supvd_sNet_seed{seed}.json"},
}
ANNOTATE_STYLE = {
    "tgbl-wiki": {"xytext": (-10, -14), "ha": "right", "va": "top"},
    "tgbl-coin": {"xytext": (0, 10), "ha": "center", "va": "bottom"},
    "tgbl-comment": {"xytext": (4, 8), "ha": "left", "va": "bottom"},
    "tgbl-flight": {"xytext": (0, 10), "ha": "center", "va": "bottom"},
}
FRACTIONS = np.linspace(0.0, 1.0, 21)
BATCH = 200


def batch_mean_mrr(logits):
    pos = logits[:, :1]
    neg = logits[:, 1:]
    optimistic = (neg > pos).sum(axis=1)
    pessimistic = (neg >= pos).sum(axis=1)
    reciprocal = 1.0 / (0.5 * (optimistic + pessimistic) + 1.0)
    starts = np.arange(0, len(reciprocal), BATCH)
    sums = np.add.reduceat(reciprocal, starts)
    counts = np.diff(np.append(starts, len(reciprocal)))
    return float(np.mean(sums / counts))


def plot_dataset(dataset, curve, neural):
    curve = np.asarray(curve)
    style = ANNOTATE_STYLE[dataset]
    plt.figure(figsize=(6, 6))
    plt.plot(curve[:, 0], curve[:, 1], marker="o", color="tab:blue", label="Rule selector", linewidth=2, markersize=6)
    plt.scatter(neural["ratio"], neural["mrr"], color="red", marker="*", s=150, label="AdaTPNet", zorder=5)
    plt.annotate(
        "AdaTPNet",
        (neural["ratio"], neural["mrr"]),
        textcoords="offset points",
        xytext=style["xytext"],
        ha=style["ha"],
        va=style["va"],
        fontsize=14,
    )
    plt.xlabel("Fraction", fontsize=18)
    plt.ylabel("MRR", fontsize=18)
    plt.title(dataset, fontsize=20)
    plt.legend(fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tick_params(axis="both", labelsize=14)
    plt.tight_layout()
    plt.savefig(f"result_summary/figure/experiment_rule_comparison_{dataset}.pdf", dpi=600)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from_json", action="store_true", help="Plot directly from cached rule_comparison_current.json")
    args = parser.parse_args()

    os.makedirs("result_summary/figure", exist_ok=True)
    summary_path = "results/selection/rule_comparison_current.json"

    if args.from_json:
        summary = json.load(open(summary_path))
        for dataset in DATASETS:
            plot_dataset(dataset, summary[dataset]["rule"], summary[dataset]["adatpnet"])
            print("Replotted from JSON:", dataset)
        return

    summary = {}
    for dataset, cfg in DATASETS.items():
        suffix = f"_{cfg['memory_tag']}" if cfg["memory_tag"] else ""
        curves = []
        for seed in range(3):
            base = f"dataset/{dataset}/TPNet_seed{seed}_test_ratio100"
            memory = np.load(f"{base}_memory_logit{suffix}.npy", mmap_mode="r")
            embedding = np.load(f"{base}_embedding_logit.npy", mmap_mode="r")
            memory = np.asarray(memory)
            embedding = np.asarray(embedding)
            sample = memory.reshape(-1)[:: max(1, memory.size // 5_000_000)]
            points = []
            for fraction in FRACTIONS:
                if fraction <= 0.0:
                    use_memory = np.zeros_like(memory, dtype=bool)
                elif fraction >= 1.0:
                    use_memory = np.ones_like(memory, dtype=bool)
                else:
                    use_memory = memory <= np.quantile(sample, fraction)
                merged = np.where(use_memory, memory, embedding)
                points.append((float(use_memory.mean()), batch_mean_mrr(merged)))
            curves.append(points)
        curve = np.mean(np.array(curves), axis=0)
        results = [
            json.load(open(f"saved_results/{cfg['result'].format(seed=seed)}"))["test metrics"]
            for seed in range(3)
        ]
        neural = {
            "ratio": float(np.mean([r["ratio"] for r in results])),
            "mrr": float(np.mean([r["mrr"] for r in results])),
        }
        summary[dataset] = {"rule": curve.tolist(), "adatpnet": neural}
        plot_dataset(dataset, curve, neural)
        print(dataset, "AdaTPNet", neural, "rule near AdaTPNet fraction:",
              [p for p in curve.tolist() if abs(p[0] - neural["ratio"]) < 0.06])

    os.makedirs("results/selection", exist_ok=True)
    json.dump(summary, open(summary_path, "w"), indent=2)


if __name__ == "__main__":
    main()
