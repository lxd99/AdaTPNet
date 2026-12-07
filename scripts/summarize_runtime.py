"""Summarize the test-split runtimes of Table I (minutes, mean +- sample std over seeds).

Usage: python scripts/summarize_runtime.py [--baselines results/runtime_baselines] [--tpnet results/runtime_clean]
"""

import argparse
import glob
import json
import statistics
from collections import defaultdict

DATASETS = ["tgbl-wiki", "tgbl-coin", "tgbl-comment", "tgbl-flight"]
ORDER = ["dyrep", "graphmixer", "tgat", "tgn", "ctan", "dygformer", "tncn", "hyperevent", "tpnet_full", "adatpnet_soft3"]

parser = argparse.ArgumentParser()
parser.add_argument("--baselines", default="results/runtime_baselines")
parser.add_argument("--tpnet", default="results/runtime_clean")
args = parser.parse_args()

runs = defaultdict(list)
for path in glob.glob(f"{args.baselines}/*.json") + glob.glob(f"{args.tpnet}/*.json"):
    result = json.load(open(path))
    runs[(result["tag"], result["dataset"])].append((result["seed"], result["test_minutes"]))

print(f"{'method':<16}" + "".join(f"{d:>22}" for d in DATASETS) + f"{'average':>10}")
for tag in ORDER:
    cells, means = [], []
    for dataset in DATASETS:
        values = [minutes for _, minutes in sorted(runs.get((tag, dataset), []))]
        if not values:
            cells.append(f"{'N/A':>22}")
            continue
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else float("nan")
        means.append(mean)
        cells.append(f"{mean:>10.2f} +- {std:<6.2f}({len(values)})")
    average = f"{statistics.mean(means):>10.2f}" if len(means) == len(DATASETS) else f"{'N/A':>10}"
    print(f"{tag:<16}" + "".join(cells) + average)
