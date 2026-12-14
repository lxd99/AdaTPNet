"""Oracle analysis of how many candidates need the embedding refinement.

For each query, the oracle knows which candidate is positive and refines the fewest candidates such that the
positive link is ranked no worse than when every candidate is refined (full TPNet). Ties count against the
positive link, as in Section V. We minimize the number of refinements, not the rank; at equal cost we keep
the positive memory score. Computing the two conditional optima takes O(n) time per query.

Usage: python -m scripts.oracle_refinement --output results/oracle/oracle_refinement.json
"""

import argparse
import json
import os

import numpy as np

MEMORY_TAG = {"tgbl-wiki": "_iclr", "tgbl-coin": "", "tgbl-comment": "", "tgbl-flight": ""}


def minimum_refinements(memory, embedding):
    """Return the minimum cost and resulting rank per row (positive in column 0)."""
    pos_m, pos_e = memory[:, :1], embedding[:, :1]
    neg_m, neg_e = memory[:, 1:], embedding[:, 1:]
    target = 1 + (neg_e >= pos_e).sum(axis=1)

    # For a fixed positive score, each helpful switch improves rank by exactly one.
    # Stop at the target even if further improvements are possible.
    memory_rank = 1 + (neg_m >= pos_m).sum(axis=1)
    need_keep = np.maximum(memory_rank - target, 0)
    available = ((neg_m >= pos_m) & (neg_e < pos_m)).sum(axis=1)

    # With the positive refined, full TPNet always supplies a feasible solution.
    rank_after_positive = 1 + (neg_m >= pos_e).sum(axis=1)
    need_switch = np.maximum(rank_after_positive - target, 0)
    switch_cost = 1 + need_switch
    keep = (need_keep <= available) & (need_keep <= switch_cost)
    cost = np.where(keep, need_keep, switch_cost)
    rank = np.where(keep, memory_rank - need_keep, rank_after_positive - need_switch)
    return cost, rank, memory_rank, target


def analyze(memory_path, embedding_path, chunk=20000):
    M = np.load(memory_path, mmap_mode="r")
    E = np.load(embedding_path, mmap_mode="r")
    if M.shape != E.shape or M.ndim != 2 or not M.size:
        raise ValueError(f"Expected matching nonempty query matrices, got {M.shape} and {E.shape}")
    num_queries, num_candidates = M.shape
    refined, no_refine = 0, 0
    rr = {"memory": 0.0, "tpnet": 0.0, "oracle": 0.0}
    per_query = []
    for start in range(0, num_queries, chunk):
        m = np.asarray(M[start:start + chunk], dtype=np.float32)
        e = np.asarray(E[start:start + chunk], dtype=np.float32)
        if not (np.isfinite(m).all() and np.isfinite(e).all()):
            raise ValueError(f"Non-finite logits in chunk starting at query {start}")
        refine, rank, memory_rank, target = minimum_refinements(m, e)
        refined += int(refine.sum())
        no_refine += int((refine == 0).sum())
        rr["memory"] += float((1.0 / memory_rank).sum())
        rr["tpnet"] += float((1.0 / target).sum())
        rr["oracle"] += float((1.0 / rank).sum())
        per_query.append(refine / num_candidates)
    per_query = np.concatenate(per_query)
    return {
        "queries": int(num_queries),
        "candidates_per_query": int(num_candidates),
        "refined_fraction": refined / (num_queries * num_candidates),
        "no_refine_query_fraction": no_refine / num_queries,
        "per_query_refined_p90": float(np.percentile(per_query, 90)),
        "per_query_refined_p99": float(np.percentile(per_query, 99)),
        "mrr_memory": rr["memory"] / num_queries,
        "mrr_tpnet": rr["tpnet"] / num_queries,
        "mrr_oracle": rr["oracle"] / num_queries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/oracle/oracle_refinement.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    results = {}
    for dataset, tag in MEMORY_TAG.items():
        for seed in args.seeds:
            base = f"dataset/{dataset}/TPNet_seed{seed}_test_ratio100"
            result = analyze(f"{base}_memory_logit{tag}.npy", f"{base}_embedding_logit.npy")
            results[f"{dataset}_seed{seed}"] = result
            print(dataset, seed, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()}))
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(results, open(args.output, "w"), indent=2)
