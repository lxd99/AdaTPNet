"""Test-split inference time and MRR of temporal graph heuristics on TGB.

Vendors the official tracker classes from github.com/king/graph-heuristics (Apache-2.0, commit b4a4f8c).
Follows the same runtime protocol as the other baselines: training and validation splits are replayed
to bring the tracker state to the start of the test split without timing, and only test-split scoring
against the official TGB negative sampler and Evaluator (plus online test updates) is timed.
Full-graph ranking (do_full_mrr) is disabled to match the TGB sampled evaluation protocol.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from shared_utils.runtime_lock import runtime_load_lock
import logging
from shared_utils.utils import set_random_seed
from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
from tgb.linkproppred.evaluate import Evaluator

from trackers.combination_ranker import (
    CombinationTracker,
    LocalGlobalRecencyComboTracker,
    LocalRecencyLocalPopularityGlobalRecencyComboTracker,
)
from trackers.global_tracker import GlobalRecencyTracker
from trackers.local_tracker import LocalRecencyTracker
from trackers.popularity_tracker import GlobalPopularityTracker, LocalPopularityTracker

BIPARTITE_DATASETS = {"tgbl-wiki", "tgbl-subreddit", "tgbl-lastfm", "tgbl-review"}


class LocalRecencyLocalPopularityTracker(CombinationTracker):
    def __init__(self, all_timestamps, num_nodes, num_edges):
        super().__init__(
            all_timestamps,
            num_nodes,
            num_edges,
            trackers_list=[
                LocalRecencyTracker(all_timestamps, num_nodes, num_edges),
                LocalPopularityTracker(all_timestamps, num_nodes, num_edges),
            ],
        )


class LocalPopularityLocalRecencyTracker(CombinationTracker):
    def __init__(self, all_timestamps, num_nodes, num_edges):
        super().__init__(
            all_timestamps,
            num_nodes,
            num_edges,
            trackers_list=[
                LocalPopularityTracker(all_timestamps, num_nodes, num_edges),
                LocalRecencyTracker(all_timestamps, num_nodes, num_edges),
            ],
        )


TRACKER_REGISTRY = {
    "local_global": LocalGlobalRecencyComboTracker,
    "local_rec_local_pop": LocalRecencyLocalPopularityTracker,
    "local_pop_local_rec": LocalPopularityLocalRecencyTracker,
    "local_rec_local_pop_global_rec": LocalRecencyLocalPopularityGlobalRecencyComboTracker,
    "global_recency": GlobalRecencyTracker,
    "global_popularity": GlobalPopularityTracker,
}


def group_edges_by_time(split_data):
    edges_by_time = defaultdict(list)
    for src, dst, t in zip(split_data.src.tolist(), split_data.dst.tolist(), split_data.t.tolist()):
        edges_by_time[t].append((src, dst))
    return edges_by_time


def develop_ranks_from_tuples(scores):
    score2idx = {score: idx for idx, score in enumerate(sorted(set(scores)))}
    return [score2idx[score] for score in scores]


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser("Measure test-split runtime and MRR of temporal graph heuristics")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--tracker", type=str, required=True, choices=sorted(TRACKER_REGISTRY.keys()))
    parser.add_argument("--run_ids", type=str, default="0,1,2")
    parser.add_argument("--output_dir", type=str, default="results/runtime_baselines")
    parser.add_argument("--tag_prefix", type=str, default="heuristic")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    logger = logging.getLogger(f"runtime_heuristic_{args.tracker}_{args.dataset_name}")
    run_ids = [int(x) for x in args.run_ids.split(",") if x.strip()]
    os.makedirs(args.output_dir, exist_ok=True)

    with runtime_load_lock():
        dataset = PyGLinkPropPredDataset(name=args.dataset_name, root="datasets")
        data = dataset.get_TemporalData()
        train_data = data[dataset.train_mask]
        val_data = data[dataset.val_mask]
        test_data = data[dataset.test_mask]
        dataset.load_test_ns()

    if args.dataset_name in BIPARTITE_DATASETS:
        num_nodes = int(data.dst.unique().shape[0])
    else:
        num_nodes = int(max(int(data.src.max().item()), int(data.dst.max().item())) + 1)

    train_by_t = group_edges_by_time(train_data)
    val_by_t = group_edges_by_time(val_data)
    test_by_t = group_edges_by_time(test_data)

    train_times = sorted(train_by_t.keys())
    val_times = sorted(val_by_t.keys())
    test_times = sorted(test_by_t.keys())
    all_ts = sorted(set(train_times) | set(val_times) | set(test_times))
    all_ts_map = {x: idx for idx, x in enumerate(all_ts)}
    num_edges = len(train_data) + len(val_data) + len(test_data)

    evaluator = Evaluator(name=args.dataset_name)
    neg_sampler = dataset.negative_sampler
    tracker_cls = TRACKER_REGISTRY[args.tracker]

    for seed in run_ids:
        set_random_seed(seed=seed)
        tracker = tracker_cls(all_ts_map, num_nodes, num_edges)
        is_tuple = tracker.tracker_score_type() == tuple

        t_replay_start = time.perf_counter()
        for t in train_times:
            for s, d in train_by_t[t]:
                tracker.update(s, d, t)
        for t in val_times:
            for s, d in val_by_t[t]:
                tracker.update(s, d, t)
        replay_minutes = (time.perf_counter() - t_replay_start) / 60.0

        t_test_start = time.perf_counter()
        mrr_list = []
        for t in test_times:
            edges = test_by_t[t]
            for s, d in edges:
                if not tracker.contains_dst(s, d):
                    mrr_list.append(0.0)
                else:
                    negs = neg_sampler.query_batch(
                        np.array([s]), np.array([d]), np.array([t]), split_mode="test"
                    )[0]
                    pos_score = tracker.get_score(s, d)
                    neg_scores = [tracker.get_score(s, neg) for neg in negs]
                    if is_tuple:
                        ranked = develop_ranks_from_tuples([pos_score] + neg_scores)
                        pos_val, neg_vals = ranked[0], ranked[1:]
                    else:
                        pos_val, neg_vals = pos_score, neg_scores
                    mrr = evaluator.eval(
                        {
                            "y_pred_pos": np.array([pos_val]),
                            "y_pred_neg": np.array(neg_vals),
                            "eval_metric": ["mrr"],
                        }
                    )["mrr"]
                    mrr_list.append(float(mrr))
            for s, d in edges:
                tracker.update(s, d, t)
        test_minutes = (time.perf_counter() - t_test_start) / 60.0
        test_mrr = float(np.mean(mrr_list))

        result = {
            "tag": f"{args.tag_prefix}_{args.tracker}",
            "model": f"Heuristic({args.tracker})",
            "tracker_class": tracker_cls.__name__,
            "dataset": args.dataset_name,
            "seed": seed,
            "test_mrr": test_mrr,
            "test_minutes": test_minutes,
            "replay_minutes": replay_minutes,
            "test_edges": len(mrr_list),
            "loadavg_1min_at_end": os.getloadavg()[0],
        }
        out_path = os.path.join(
            args.output_dir, f"{args.tag_prefix}_{args.tracker}_{args.dataset_name}_seed{seed}.json"
        )
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        logger.info("runtime result: %s", result)


if __name__ == "__main__":
    main()
