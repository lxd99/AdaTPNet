"""Test-split inference time of TPNet and of TPNet with an adaptive selector (AdaTPNet).

Both modes share one code path. --full_embedding scores every candidate with the TPNet
embedding branch; otherwise the selector decides which candidates need it. The validation
split is replayed with positive edges only, so the maintained representations reach the
test split in the same state as in the standard evaluation.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from evaluate_AdaTPNet import evaluate_model_link_prediction_adatpnet
from models.TPNet import RandomProjectionModule, TPNet
from models.modules import MemoryFeaturePredictor
from utils.DataLoader import get_idx_data_loader, get_link_prediction_data
from utils.graph_sampler import get_neighbor_sampler
from utils.load_configs import get_link_prediction_args

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from shared_models.adatpnet_selector import AdaTPNetSelector
from shared_utils.EarlyStopping import EarlyStopping
from shared_utils.utils import get_logger, set_random_seed, set_thread
from tgb.linkproppred.evaluate import Evaluator


class EmbeddingOnlySelector(nn.Module):
    def compute_logits_online(self, memory_logits):
        return torch.ones_like(memory_logits, dtype=torch.bool), memory_logits


class ZeroHead(nn.Module):
    def forward(self, features):
        return torch.zeros(features.shape[0], 1, device=features.device)


def replay_positive_edges(random_projections, data, batch_size):
    loader = get_idx_data_loader(
        indices_list=list(range(len(data.src_node_ids))), batch_size=batch_size, shuffle=False
    )
    for indices in loader:
        indices = indices.numpy()
        random_projections.update(
            src_node_ids=data.src_node_ids[indices],
            dst_node_ids=data.dst_node_ids[indices],
            node_interact_times=data.node_interact_times[indices],
        )


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    warnings.filterwarnings("ignore")

    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument("--full_embedding", action="store_true")
    extra_parser.add_argument("--memory_head_prefix", type=str, default=None)
    extra_parser.add_argument(
        "--selector_ckpt",
        type=str,
        default=None,
        help="selector checkpoint path with {seed} placeholder",
    )
    extra_parser.add_argument("--output_dir", type=str, default="results/runtime")
    extra_parser.add_argument("--tag", type=str, required=True)
    extra_args, remaining = extra_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    args = get_link_prediction_args(is_evaluation=True)
    if not extra_args.full_embedding and extra_args.selector_ckpt is None:
        raise ValueError("--selector_ckpt is required unless --full_embedding is set")

    ckpt_prefix = args.load_prefix or args.prefix
    memory_head_prefix = extra_args.memory_head_prefix or ckpt_prefix
    logger = get_logger(
        prefix=f"[runtime]_{extra_args.tag}",
        dataset_name=args.dataset_name,
        model_name=args.model_name,
    )

    (
        node_raw_features,
        edge_raw_features,
        full_data,
        train_data,
        val_data,
        test_data,
        eval_neg_edge_sampler,
        eval_metric_name,
    ) = get_link_prediction_data(dataset_name=args.dataset_name, logger=logger)
    full_neighbor_sampler = get_neighbor_sampler(
        data=full_data,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        time_scaling_factor=args.time_scaling_factor,
        seed=1,
    )
    eval_batch_size = 20 if args.dataset_name in ["tgbl-wiki", "tgbl-review"] else args.batch_size
    test_idx_data_loader = get_idx_data_loader(
        indices_list=list(range(len(test_data.src_node_ids))),
        batch_size=eval_batch_size,
        shuffle=False,
    )
    evaluator = Evaluator(name=args.dataset_name)
    os.makedirs(extra_args.output_dir, exist_ok=True)

    run_ids = args.run_ids if args.run_ids is not None else list(range(args.num_runs))
    for run in run_ids:
        set_random_seed(seed=run, deterministic_alg=True)
        set_thread(3)
        args.seed = run

        random_projections = RandomProjectionModule(
            node_num=node_raw_features.shape[0],
            edge_num=edge_raw_features.shape[0],
            dim_factor=args.rp_dim_factor,
            num_layer=args.rp_num_layer,
            time_decay_weight=args.rp_time_decay_weight,
            device=args.device,
            use_matrix=args.rp_use_matrix,
            beginning_time=train_data.node_interact_times[0],
            not_scale=args.rp_not_scale,
            enforce_dim=args.enforce_dim,
        )
        model = TPNet(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=full_neighbor_sampler,
            time_feat_dim=args.time_feat_dim,
            output_dim=args.output_dim,
            random_projections=None if args.encode_not_rp else random_projections,
            num_neighbors=args.num_neighbors,
            num_layers=args.num_layers,
            dropout=args.dropout,
            device=args.device,
            decode_not_rp=args.decode_not_rp,
            not_encode=args.not_encode,
            not_embedding=args.not_embedding,
        )
        EarlyStopping(
            patience=0,
            save_model_path=f"./saved_models/{ckpt_prefix}_link_{args.dataset_name}_{args.model_name}_seed{run}.pkl",
            logger=logger,
            model_name=args.model_name,
        ).load_checkpoint(model, map_location="cpu")
        model = model.to(args.device)
        model.eval()

        if extra_args.full_embedding:
            memory_head, selector = ZeroHead(), EmbeddingOnlySelector()
        else:
            memory_head = MemoryFeaturePredictor(
                memory_feature_dim=random_projections.pair_wise_feature_dim,
                output_dim=args.output_dim,
            ).to(args.device)
            memory_ckpt = torch.load(
                f"./saved_models/[memory_head]_{memory_head_prefix}_link_{args.dataset_name}_{args.model_name}_seed{run}.pkl",
                map_location=args.device,
            )
            state_dict = memory_ckpt.get("model", memory_ckpt)
            memory_head.load_state_dict(
                {k[2:]: v for k, v in state_dict.items() if k.startswith("1.")}, strict=True
            )
            selector_ckpt = torch.load(extra_args.selector_ckpt.format(seed=run), map_location=args.device)
            selector_args = selector_ckpt.get("args", {})
            selector = AdaTPNetSelector(
                hidden_dim=int(selector_args.get("selector_hidden_dim", 128)),
                num_layer=int(selector_args.get("selector_num_layer", 4)),
                not_set_embedding=bool(selector_args.get("not_set_embedding", False)),
            ).to(args.device)
            selector.load_state_dict(selector_ckpt["model"], strict=True)

        with torch.no_grad():
            replay_positive_edges(random_projections, val_data, eval_batch_size)

        torch.cuda.synchronize(device=args.device)
        start = time.time()
        _, test_metrics = evaluate_model_link_prediction_adatpnet(
            dataset_name=args.dataset_name,
            model=model,
            memory_head=memory_head,
            selector=selector,
            dtype="test",
            eval_metric_name=eval_metric_name,
            neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=test_idx_data_loader,
            evaluate_neg_edge_sampler=eval_neg_edge_sampler,
            evaluate_data=test_data,
            evaluator=evaluator,
            loss_func=nn.BCEWithLogitsLoss(),
        )
        torch.cuda.synchronize(device=args.device)
        elapsed = time.time() - start

        result = {
            "tag": extra_args.tag,
            "dataset": args.dataset_name,
            "seed": run,
            "full_embedding": extra_args.full_embedding,
            "test_minutes": elapsed / 60,
            "test_mrr": float(np.mean([m[eval_metric_name] for m in test_metrics])),
            "test_memory_fraction": float(np.mean([m["ratio"] for m in test_metrics])),
        }
        logger.info(f"runtime result: {result}")
        json.dump(
            result,
            open(f"{extra_args.output_dir}/{extra_args.tag}_{args.dataset_name}_seed{run}.json", "w"),
            indent=2,
        )
