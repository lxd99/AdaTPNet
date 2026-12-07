import argparse
import json
from pathlib import Path

import numpy as np
from tgb.linkproppred.evaluate import Evaluator

from data_utils.get_dataset import NumpyMemmapDataLoader


def parse_args():
    parser = argparse.ArgumentParser("Evaluate extracted dual logits")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True, choices=["CNEN", "TPNet"])
    parser.add_argument("--split", type=str, default="test", choices=["memory", "val", "test"])
    parser.add_argument("--ratio", type=int, default=100)
    parser.add_argument("--logit_type", type=str, required=True, choices=["embedding", "memory"])
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--save_path", type=str, default="")
    return parser.parse_args()


def evaluate_seed(base_path: str, dataset_name: str, logit_type: str, batch_size: int) -> float:
    memory_path = Path(f"{base_path}_memory_logit.npy")
    embedding_path = Path(f"{base_path}_embedding_logit.npy")
    if not memory_path.exists() or not embedding_path.exists():
        raise FileNotFoundError(f"Missing logits files for base path: {base_path}")

    loader = NumpyMemmapDataLoader(base_path=base_path, batch_size=batch_size)
    evaluator = Evaluator(name=dataset_name)

    mrr_values = []
    for batch_memory_logits, batch_embedding_logits in loader:
        batch_logits = batch_embedding_logits if logit_type == "embedding" else batch_memory_logits
        eval_input = {
            "y_pred_pos": batch_logits[:, 0],
            "y_pred_neg": batch_logits[:, 1:],
            "eval_metric": ["mrr"],
        }
        mrr_values.append(float(evaluator.eval(eval_input)["mrr"]))

    return float(np.mean(mrr_values))


def main():
    args = parse_args()

    per_seed = []
    for seed in args.seeds:
        base_path = (
            f"dataset/{args.dataset_name}/{args.model_name}_seed{seed}_"
            f"{args.split}_ratio{args.ratio}"
        )
        mrr = evaluate_seed(
            base_path=base_path,
            dataset_name=args.dataset_name,
            logit_type=args.logit_type,
            batch_size=args.batch_size,
        )
        per_seed.append({"seed": seed, "mrr": mrr})

    mrr_list = [item["mrr"] for item in per_seed]
    summary = {
        "dataset_name": args.dataset_name,
        "model_name": args.model_name,
        "split": args.split,
        "ratio": args.ratio,
        "logit_type": args.logit_type,
        "batch_size": args.batch_size,
        "seeds": args.seeds,
        "per_seed": per_seed,
        "mean_mrr": float(np.mean(mrr_list)),
        "std_mrr": float(np.std(mrr_list)),
    }

    print(json.dumps(summary, indent=2))

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
