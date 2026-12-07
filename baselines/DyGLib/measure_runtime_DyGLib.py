"""Test-split inference time of the DyGLib baselines (TGAT, DyRep, TGN, GraphMixer, DyGFormer).

The protocol follows baselines/TPNet/measure_runtime_TPNet_sNet.py. The timed region is the standard
test-split evaluation against the TGB negatives, with the same evaluation batch sizes as TPNet. The
parameters are randomly initialized, because the inference cost of these models does not depend on the
parameter values. Memory-based models first replay the positive validation edges without timing, so
that every node seen in the validation split carries a pending message when the test split starts.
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

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from models.DyGFormer import DyGFormer
from models.GraphMixer import GraphMixer
from models.MemoryModel import MemoryModel, compute_src_dst_node_time_shifts
from models.TGAT import TGAT
from models.modules import LinkPredictor_v1
from shared_utils.runtime_lock import runtime_load_lock
from shared_utils.utils import get_logger, set_random_seed, set_thread
from tgb.linkproppred.evaluate import Evaluator
from utils.DataLoader import get_idx_data_loader, get_link_prediction_data
from utils.evaluate_models_utils import evaluate_model_link_prediction
from utils.graph_sampler import get_neighbor_sampler
from utils.load_configs import get_link_prediction_args

MEMORY_MODELS = ["DyRep", "TGN"]
SUPPORTED_MODELS = ["TGAT", "GraphMixer", "DyGFormer"] + MEMORY_MODELS


def build_backbone(args, node_raw_features, edge_raw_features, neighbor_sampler, train_data):
    if args.model_name == "TGAT":
        return TGAT(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=neighbor_sampler,
            time_feat_dim=args.time_feat_dim,
            output_dim=args.output_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            device=args.device,
        )
    if args.model_name in MEMORY_MODELS:
        (
            src_node_mean_time_shift,
            src_node_std_time_shift,
            dst_node_mean_time_shift_dst,
            dst_node_std_time_shift,
        ) = compute_src_dst_node_time_shifts(
            train_data.src_node_ids, train_data.dst_node_ids, train_data.node_interact_times
        )
        return MemoryModel(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=neighbor_sampler,
            output_dim=args.output_dim,
            time_feat_dim=args.time_feat_dim,
            model_name=args.model_name,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            src_node_mean_time_shift=src_node_mean_time_shift,
            src_node_std_time_shift=src_node_std_time_shift,
            dst_node_mean_time_shift_dst=dst_node_mean_time_shift_dst,
            dst_node_std_time_shift=dst_node_std_time_shift,
            device=args.device,
            beta=args.pint_beta,
            num_hop=args.pint_hop,
        )
    if args.model_name == "GraphMixer":
        return GraphMixer(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=neighbor_sampler,
            time_feat_dim=args.time_feat_dim,
            output_dim=args.output_dim,
            num_tokens=args.num_neighbors,
            num_layers=args.num_layers,
            dropout=args.dropout,
            device=args.device,
        )
    if args.model_name == "DyGFormer":
        return DyGFormer(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=neighbor_sampler,
            time_feat_dim=args.time_feat_dim,
            output_dim=args.output_dim,
            channel_embedding_dim=args.channel_embedding_dim,
            patch_size=args.patch_size,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            max_input_sequence_length=args.max_input_sequence_length,
            device=args.device,
        )
    raise ValueError(f"Unsupported model {args.model_name}; expected one of {SUPPORTED_MODELS}")


@torch.no_grad()
def replay_positive_edges(backbone, data, batch_size, num_neighbors):
    loader = get_idx_data_loader(
        indices_list=list(range(len(data.src_node_ids))), batch_size=batch_size, shuffle=False
    )
    for indices in loader:
        indices = indices.numpy()
        backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=data.src_node_ids[indices],
            dst_node_ids=data.dst_node_ids[indices],
            node_interact_times=data.node_interact_times[indices],
            edge_ids=data.edge_ids[indices],
            edges_are_positive=True,
            num_neighbors=num_neighbors,
        )


class LimitedLoader:
    """Yields only the first `limit` batches; used by --smoke to check a configuration quickly."""

    def __init__(self, loader, limit):
        self.loader, self.limit = loader, limit

    def __iter__(self):
        for batch_idx, batch in enumerate(self.loader):
            if batch_idx >= self.limit:
                break
            yield batch

    def __len__(self):
        return min(self.limit, len(self.loader))


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    warnings.filterwarnings("ignore")

    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument("--output_dir", type=str, default="results/runtime_baselines")
    extra_parser.add_argument("--tag", type=str, default=None)
    extra_parser.add_argument("--run_ids", type=int, nargs="+", default=None)
    extra_parser.add_argument("--smoke", type=int, default=0, help="time only this many test batches and skip saving")
    extra_parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="override the TPNet evaluation batch size when a model does not fit into GPU memory",
    )
    extra_args, remaining = extra_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    args = get_link_prediction_args(is_evaluation=True)
    tag = extra_args.tag or args.model_name.lower()

    logger = get_logger(prefix=f"[runtime]_{tag}", dataset_name=args.dataset_name, model_name=args.model_name)
    with runtime_load_lock():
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
    if extra_args.eval_batch_size is not None:
        eval_batch_size = extra_args.eval_batch_size
    test_idx_data_loader = get_idx_data_loader(
        indices_list=list(range(len(test_data.src_node_ids))), batch_size=eval_batch_size, shuffle=False
    )
    if extra_args.smoke:
        test_idx_data_loader = LimitedLoader(test_idx_data_loader, extra_args.smoke)
    evaluator = Evaluator(name=args.dataset_name)
    os.makedirs(extra_args.output_dir, exist_ok=True)

    run_ids = extra_args.run_ids if extra_args.run_ids is not None else list(range(args.num_runs))
    for run in run_ids:
        set_random_seed(seed=run)
        set_thread(3)
        args.seed = run

        backbone = build_backbone(args, node_raw_features, edge_raw_features, full_neighbor_sampler, train_data)
        link_predictor = LinkPredictor_v1(
            input_dim1=args.output_dim,
            input_dim2=args.output_dim,
            hidden_dim=args.output_dim,
            output_dim=1,
            random_projections=None,
            not_encode=args.not_encode,
        )
        model = nn.Sequential(backbone, link_predictor).to(args.device)
        model.eval()

        replay_minutes = 0.0
        if args.model_name in MEMORY_MODELS:
            backbone.set_neighbor_sampler(full_neighbor_sampler)
            replay_start = time.time()
            replay_positive_edges(backbone, val_data, eval_batch_size, args.num_neighbors)
            replay_minutes = (time.time() - replay_start) / 60

        torch.cuda.synchronize(device=args.device)
        start = time.time()
        _, test_metrics = evaluate_model_link_prediction(
            dataset_name=args.dataset_name,
            model_name=args.model_name,
            model=model,
            dtype="test",
            eval_metric_name=eval_metric_name,
            neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=test_idx_data_loader,
            evaluate_neg_edge_sampler=eval_neg_edge_sampler,
            evaluate_data=test_data,
            evaluator=evaluator,
            loss_func=nn.BCEWithLogitsLoss(),
            num_neighbors=args.num_neighbors,
            time_gap=args.time_gap,
        )
        torch.cuda.synchronize(device=args.device)
        elapsed = time.time() - start

        result = {
            "tag": tag,
            "model": args.model_name,
            "dataset": args.dataset_name,
            "seed": run,
            "random_init": True,
            "eval_batch_size": eval_batch_size,
            "test_minutes": elapsed / 60,
            "replay_minutes": replay_minutes,
            "test_batches": len(test_metrics),
            "loadavg_1min_at_end": os.getloadavg()[0],
        }
        logger.info(f"runtime result: {result}")
        if not extra_args.smoke:
            json.dump(
                result,
                open(f"{extra_args.output_dir}/{tag}_{args.dataset_name}_seed{run}.json", "w"),
                indent=2,
            )
