import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from tgb.linkproppred.evaluate import Evaluator


def _get_mrr_metrics(dataloader, prefix, evaluator):
    memory_mrr_list = []
    embedding_mrr_list = []

    for batch_memory_logits, batch_embedding_logits in dataloader:
        memory_mrr_list.append(
            evaluator.eval(
                {
                    "y_pred_pos": batch_memory_logits[:, 0],
                    "y_pred_neg": batch_memory_logits[:, 1:],
                    "eval_metric": ["mrr"],
                }
            )["mrr"]
        )
        embedding_mrr_list.append(
            evaluator.eval(
                {
                    "y_pred_pos": batch_embedding_logits[:, 0],
                    "y_pred_neg": batch_embedding_logits[:, 1:],
                    "eval_metric": ["mrr"],
                }
            )["mrr"]
        )

    return {
        f"{prefix}_memory_mrr": float(np.mean(memory_mrr_list)),
        f"{prefix}_embedding_mrr": float(np.mean(embedding_mrr_list)),
    }


def load_performance_threshold(model_name, dataset_name, gpu, memory_tag=None):
    from data_utils.get_dataset import get_dataloader, logit_source_name

    save_path = f"config/{logit_source_name(model_name, memory_tag)}_performance_threshold.json"
    save_path_lock = save_path + ".lock"
    expected_keys = [
        "small_val_memory_mrr",
        "small_val_embedding_mrr",
        "val_memory_mrr",
        "val_embedding_mrr",
        "test_memory_mrr",
        "test_embedding_mrr",
    ]

    with FileLock(save_path_lock):
        if os.path.exists(save_path):
            final_results = json.load(open(save_path, "r"))
        else:
            final_results = {}
        cached_result = final_results.get(dataset_name)
        if cached_result is not None and all(key in cached_result for key in expected_keys):
            return cached_result

    evaluator = Evaluator(name=dataset_name)

    # Use extracted dual-logit features from the corresponding ckpt seed directly.
    # Keep training/eval batch size aligned with current AdaTPNet setup (last_train=True).
    train_batch_size = 200
    val_batch_size = 200

    metric_list = []
    for seed in range(3):
        _, small_val_loader, full_val_loader, full_test_loader = get_dataloader(
            dataset_name=dataset_name,
            model_name=model_name,
            ckpt_seed=seed,
            train_batch_size=train_batch_size,
            val_test_batch_size=val_batch_size,
            gpu=gpu,
            memory_tag=memory_tag,
        )

        run_metrics = {}
        run_metrics.update(_get_mrr_metrics(small_val_loader, "small_val", evaluator))
        run_metrics.update(_get_mrr_metrics(full_val_loader, "val", evaluator))
        run_metrics.update(_get_mrr_metrics(full_test_loader, "test", evaluator))
        metric_list.append(run_metrics)

    threshold_dict = {
        key: [run_metric[key] for run_metric in metric_list] for key in metric_list[0]
    }

    with FileLock(save_path_lock):
        if os.path.exists(save_path):
            final_results = json.load(open(save_path, "r"))
        else:
            final_results = {}
        final_results.setdefault(dataset_name, {}).update(threshold_dict)
        json.dump(final_results, open(save_path, "w"), indent=4)

    return final_results[dataset_name]


def _zero_lam_path(model_name, dataset_name, seed):
    return f"./saved_models/zero_lam_link_{model_name}_{dataset_name}_AdaTPNetSelector_seed{seed}.pkl"


@torch.no_grad()
def _get_merged_metrics(model, dataloader, prefix, device, evaluator):
    mrr_list = []
    ratio_list = []
    for batch_memory_logits, batch_embedding_logits in dataloader:
        memory_arm_logits, _, _, merged_logits = model.compute_logits_offline(
            memory_logits=batch_memory_logits.to(device),
            embedding_logits=batch_embedding_logits.to(device),
        )
        mrr_list.append(
            evaluator.eval(
                {
                    "y_pred_pos": merged_logits[:, 0],
                    "y_pred_neg": merged_logits[:, 1:],
                    "eval_metric": ["mrr"],
                }
            )["mrr"]
        )
        ratio_list.append(torch.sum(memory_arm_logits >= 0).item() / memory_arm_logits.numel())

    return {
        f"{prefix}_merged_mrr": float(np.mean(mrr_list)),
        f"{prefix}_merged_ratio": float(np.mean(ratio_list)),
    }


def load_merged_performance(model_name, dataset_name, gpu, memory_tag=None):
    """Validation/test results of the zero-lambda selector (lam=0, weighted early stopping).

    The zero-lambda checkpoints are trained from the stored dual logits when absent.
    """
    from data_utils.get_dataset import get_dataloader, logit_source_name
    from shared_models.adatpnet_selector import AdaTPNetSelector

    source_name = logit_source_name(model_name, memory_tag)
    save_path = f"config/{source_name}_performance_threshold.json"
    save_path_lock = save_path + ".lock"
    expected_keys = [
        f"{split}_merged_{metric}"
        for split in ["small_val", "val", "test"]
        for metric in ["mrr", "ratio"]
    ]

    with FileLock(save_path_lock):
        if os.path.exists(save_path):
            final_results = json.load(open(save_path, "r"))
        else:
            final_results = {}
        cached_result = final_results.get(dataset_name)
        if cached_result is not None and all(key in cached_result for key in expected_keys):
            return cached_result

    if not all(os.path.exists(_zero_lam_path(source_name, dataset_name, seed)) for seed in range(3)):
        cmd = [
            sys.executable,
            "train_AdaTPNet.py",
            "--prefix",
            "zero_lam",
            "--dataset_name",
            dataset_name,
            "--gpu",
            f"{gpu}",
            "--lam",
            "0.0",
            "--eval_strategy",
            "weighted",
            "--load_model_name",
            model_name,
        ]
        if memory_tag:
            cmd += ["--memory_tag", memory_tag]
        res = subprocess.run(cmd, env={**os.environ, "WANDB_MODE": "disabled"})
        assert res.returncode == 0, res

    device = f"cuda:{gpu}" if torch.cuda.is_available() and gpu >= 0 else "cpu"
    evaluator = Evaluator(name=dataset_name)

    metric_list = []
    for seed in range(3):
        save_object = torch.load(_zero_lam_path(source_name, dataset_name, seed), map_location="cpu")
        saved_args = save_object["args"]
        model = AdaTPNetSelector(
            hidden_dim=saved_args["selector_hidden_dim"],
            num_layer=saved_args["selector_num_layer"],
            not_set_embedding=saved_args.get("not_set_embedding", False),
        )
        model.load_state_dict(save_object["model"])
        model = model.to(device)
        model.eval()

        _, small_val_loader, full_val_loader, full_test_loader = get_dataloader(
            dataset_name=dataset_name,
            model_name=model_name,
            ckpt_seed=seed,
            train_batch_size=saved_args["batch_size"],
            val_test_batch_size=saved_args["val_batch_size"],
            gpu=gpu,
            memory_tag=memory_tag,
        )

        run_metrics = {}
        run_metrics.update(_get_merged_metrics(model, small_val_loader, "small_val", device, evaluator))
        run_metrics.update(_get_merged_metrics(model, full_val_loader, "val", device, evaluator))
        run_metrics.update(_get_merged_metrics(model, full_test_loader, "test", device, evaluator))
        metric_list.append(run_metrics)

    merged_dict = {
        key: [run_metric[key] for run_metric in metric_list] for key in metric_list[0]
    }

    with FileLock(save_path_lock):
        if os.path.exists(save_path):
            final_results = json.load(open(save_path, "r"))
        else:
            final_results = {}
        final_results.setdefault(dataset_name, {}).update(merged_dict)
        json.dump(final_results, open(save_path, "w"), indent=4)

    return final_results[dataset_name]


def construct_threshold_df(model_name):
    final_results = json.load(open(f"config/{model_name}_performance_threshold.json", "r"))

    methods = ["memory", "embedding", "merged"]
    splits = ["small_val", "val", "test"]

    df_dict = defaultdict(list)
    for dataset, dataset_data in final_results.items():
        for method in methods:
            df_dict["dataset"].append(dataset)
            df_dict["method"].append(method)
            for split in splits:
                key = f"{split}_mrr"
                source_key = f"{split}_{method}_mrr"
                df_dict[key].append(dataset_data.get(source_key, None))

    df = pd.DataFrame(df_dict)
    df.to_csv("point_performance_threshold.csv", index=False, encoding="utf-8-sig")
