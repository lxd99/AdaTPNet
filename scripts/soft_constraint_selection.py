"""Compare checkpoint selection rules on per-epoch selectors saved by train_AdaTPNet.py --save_epoch_dir.

Candidates are every saved epoch plus the zero-lambda selector. Rules:
  threshold  max small-val memory ratio s.t. small-val MRR >= alpha, else the zero-lambda selector
  soft(mu)   max ratio - mu * max(0, (alpha - MRR) / (max(R) - min(R)))
"""

import argparse
import json
from pathlib import Path

import torch
from tgb.linkproppred.evaluate import Evaluator

from data_utils.get_dataset import get_dataloader, get_performance_threshold, logit_source_name
from data_utils.get_performance_threshold import (
    _get_merged_metrics,
    _zero_lam_path,
    load_merged_performance,
    load_performance_threshold,
)
from shared_models.adatpnet_selector import AdaTPNetSelector


def threshold_pick(candidates, alpha):
    passing = [c for c in candidates if c["epoch"] is not None and c["mrr"] >= alpha]
    if not passing:
        return next(c for c in candidates if c["epoch"] is None)
    return max(passing, key=lambda c: (c["ratio"], -c["epoch"]))


def soft_pick(candidates, alpha, scale, mu):
    def score(c):
        return c["ratio"] - mu * max(0.0, (alpha - c["mrr"]) / scale)

    return max(candidates, key=lambda c: (score(c), c["mrr"]))


def load_selector(path, device):
    save_object = torch.load(path, map_location="cpu")
    saved_args = save_object["args"]
    model = AdaTPNetSelector(
        hidden_dim=saved_args["selector_hidden_dim"],
        num_layer=saved_args["selector_num_layer"],
        not_set_embedding=saved_args.get("not_set_embedding", False),
    )
    model.load_state_dict(save_object["model"])
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--load_model_name", default="TPNet")
    parser.add_argument("--memory_tag", default=None)
    parser.add_argument("--threshold_mode", default="two_branch", choices=["two_branch", "with_merged"])
    parser.add_argument("--epoch_dir", required=True)
    parser.add_argument("--mu", type=float, nargs="+", default=[10.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    evaluator = Evaluator(name=args.dataset_name)
    source_name = logit_source_name(args.load_model_name, args.memory_tag)
    results = load_performance_threshold(
        args.load_model_name, args.dataset_name, args.gpu, memory_tag=args.memory_tag
    )
    merged = load_merged_performance(
        args.load_model_name, args.dataset_name, args.gpu, memory_tag=args.memory_tag
    )

    report = []
    for seed in args.seeds:
        alpha = get_performance_threshold(
            args.dataset_name,
            args.load_model_name,
            args.gpu,
            seed,
            threshold_mode=args.threshold_mode,
            memory_tag=args.memory_tag,
        )
        reference = [results["small_val_memory_mrr"][seed], results["small_val_embedding_mrr"][seed]]
        if args.threshold_mode == "with_merged":
            reference.append(merged["small_val_merged_mrr"][seed])
        scale = max(reference) - min(reference)

        candidates = []
        for path in sorted((Path(args.epoch_dir) / f"seed{seed}").glob("epoch*.pkl")):
            meta = torch.load(path, map_location="cpu")
            candidates.append(
                {
                    "epoch": meta["epoch"],
                    "mrr": meta["small_val_mrr"],
                    "ratio": meta["small_val_ratio"],
                    "path": str(path),
                }
            )
        candidates.append(
            {
                "epoch": None,
                "mrr": merged["small_val_merged_mrr"][seed],
                "ratio": merged["small_val_merged_ratio"][seed],
                "path": _zero_lam_path(source_name, args.dataset_name, seed),
            }
        )

        picks = {"threshold": threshold_pick(candidates, alpha)}
        for mu in args.mu:
            picks[f"soft_mu{mu:g}"] = soft_pick(candidates, alpha, scale, mu)

        _, _, full_val_loader, full_test_loader = get_dataloader(
            dataset_name=args.dataset_name,
            model_name=args.load_model_name,
            ckpt_seed=seed,
            train_batch_size=200,
            val_test_batch_size=200,
            gpu=args.gpu,
            memory_tag=args.memory_tag,
        )
        evaluated = {}
        for rule, pick in picks.items():
            if pick["path"] not in evaluated:
                model = load_selector(pick["path"], device)
                metrics = {}
                metrics.update(_get_merged_metrics(model, full_val_loader, "val", device, evaluator))
                metrics.update(_get_merged_metrics(model, full_test_loader, "test", device, evaluator))
                evaluated[pick["path"]] = metrics
            entry = {
                "seed": seed,
                "rule": rule,
                "alpha": alpha,
                "scale": scale,
                "num_epochs": len(candidates) - 1,
                "epoch": pick["epoch"],
                "small_val_mrr": pick["mrr"],
                "small_val_ratio": pick["ratio"],
                **evaluated[pick["path"]],
            }
            report.append(entry)
            print(
                f"seed {seed} {rule:12s} alpha {alpha * 100:.2f} epoch {str(pick['epoch']):>4s} "
                f"small-val {pick['mrr'] * 100:.2f} ({pick['ratio'] * 100:.1f}%) "
                f"test {entry['test_merged_mrr'] * 100:.2f} ({entry['test_merged_ratio'] * 100:.1f}%)",
                flush=True,
            )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.output, "w"), indent=2)


if __name__ == "__main__":
    main()
