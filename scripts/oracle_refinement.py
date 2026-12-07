"""Oracle analysis of how many candidates need the embedding refinement.

For each query, the oracle knows which candidate is positive and refines the fewest candidates such that the
positive link is ranked no worse than when every candidate is refined (full TPNet). Given whether the positive
link is refined, refining a negative candidate helps only if its memory score ties or beats the positive score
while its embedding score does not, so the minimal selection is exact and costs O(n) per query. Ties are counted
against the positive link, as in Section V.

Usage: python -m scripts.oracle_refinement --output results/oracle/oracle_refinement.json
"""

import argparse
import json
import os

import numpy as np

MEMORY_TAG = {"tgbl-wiki": "_iclr", "tgbl-coin": "", "tgbl-comment": "", "tgbl-flight": ""}


def analyze(memory_path, embedding_path, chunk=20000):
    M = np.load(memory_path, mmap_mode="r")
    E = np.load(embedding_path, mmap_mode="r")
    num_queries, num_candidates = M.shape
    refined, no_refine = 0, 0
    rr = {"memory": 0.0, "tpnet": 0.0, "oracle": 0.0}
    per_query = []
    for start in range(0, num_queries, chunk):
        m = np.asarray(M[start:start + chunk], dtype=np.float32)
        e = np.asarray(E[start:start + chunk], dtype=np.float32)
        pos_m, pos_e, neg_m, neg_e = m[:, :1], e[:, :1], m[:, 1:], e[:, 1:]
        beaten_tpnet = (neg_e >= pos_e).sum(1)
        beaten_memory = (neg_m >= pos_m).sum(1)
        beaten_keep = ((neg_m >= pos_m) & (neg_e >= pos_m)).sum(1)
        refine_keep = ((neg_m >= pos_m) & (neg_e < pos_m)).sum(1)
        beaten_refine = ((neg_m >= pos_e) & (neg_e >= pos_e)).sum(1)
        refine_refine = 1 + ((neg_m >= pos_e) & (neg_e < pos_e)).sum(1)
        keep = (beaten_keep <= beaten_tpnet) & (refine_keep <= refine_refine)
        refine = np.where(keep, refine_keep, refine_refine)
        beaten_oracle = np.where(keep, beaten_keep, beaten_refine)
        refined += int(refine.sum())
        no_refine += int((refine == 0).sum())
        rr["memory"] += float((1.0 / (1 + beaten_memory)).sum())
        rr["tpnet"] += float((1.0 / (1 + beaten_tpnet)).sum())
        rr["oracle"] += float((1.0 / (1 + beaten_oracle)).sum())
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
