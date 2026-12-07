import logging
import time
import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
os.environ["WANDB_MODE"] = "disabled"  # disable wandb logging
os.environ["WANDB__SERVICE_WAIT"] = "300"
os.environ["WANDB_INIT_TIMEOUT"] = "120"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
project_path = Path(__file__).parent.resolve()
os.environ["WANDB_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CACHE_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CONFIG_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_DATA_DIR"] = f"{project_path}/wandb"

import numpy as np
import warnings
import json
import torch.nn as nn
from models.TPNet import RandomProjectionModule, TPNet
from models.modules import LinkPredictor_v1, LinkPredictor_v2
from shared_utils.utils import (
    set_random_seed,
    convert_to_gpu,
    get_parameter_sizes,
    set_thread,
    get_logger,
)
from utils.graph_sampler import get_neighbor_sampler, NegativeEdgeSampler
from train_TPNet import evaluate_model_link_prediction
from utils.DataLoader import (
    get_idx_data_loader,
    get_link_prediction_data,
)
from shared_utils.EarlyStopping import EarlyStopping
from utils.load_configs import get_link_prediction_args
from shared_utils.metrics import WandbLinkLogger
from tgb.linkproppred.evaluate import Evaluator
import torch

if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))

    warnings.filterwarnings("ignore")

    for dataset in ["tgbl-wiki", "tgbl-coin", "tgbl-comment", "tgbl-flight"]:
        # get arguments
        sys.argv = [
            "ckpt_convertor.py",
            "--dataset_name",
            dataset,
            "--load_best_configs",
            "--use_random_projection",
        ]
        args = get_link_prediction_args(is_evaluation=True)

        logger = get_logger(
            prefix="[convertor]_" + args.prefix,
            dataset_name=args.dataset_name,
            model_name=args.model_name,
        )

        # get data for training, validation and testing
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

        # initialize validation and test neighbor sampler to retrieve temporal graph
        full_neighbor_sampler = get_neighbor_sampler(
            data=full_data,
            sample_neighbor_strategy=args.sample_neighbor_strategy,
            time_scaling_factor=args.time_scaling_factor,
            seed=1,
        )

        if args.dataset_name == "tgbl-wiki" or args.dataset_name == "tgbl-review":
            val_idx_data_loader = get_idx_data_loader(
                indices_list=list(range(len(val_data.src_node_ids))),
                batch_size=20,
                shuffle=False,
            )
            test_idx_data_loader = get_idx_data_loader(
                indices_list=list(range(len(test_data.src_node_ids))),
                batch_size=20,
                shuffle=False,
            )
        else:
            val_idx_data_loader = get_idx_data_loader(
                indices_list=list(range(len(val_data.src_node_ids))),
                batch_size=args.batch_size,
                shuffle=False,
            )
            test_idx_data_loader = get_idx_data_loader(
                indices_list=list(range(len(test_data.src_node_ids))),
                batch_size=args.batch_size,
                shuffle=False,
            )

        # we separately evaluate EdgeBank, since EdgeBank does not contain any trainable parameters and has a different evaluation pipeline
        evaluator = Evaluator(name=args.dataset_name)
        val_metric_all_runs, test_metric_all_runs = [], []

        for run in range(args.num_runs):

            set_random_seed(
                seed=run,
                deterministic_alg=args.use_random_projection
                or args.model_name == "NAT",
            )
            set_thread(3)

            args.seed = run

            run_start_time = time.time()
            logger.info(f"********** Run {run + 1} starts. **********")

            logger.info(f"configuration is {args}")

            # create model
            random_projections = None
            if args.use_random_projection:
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
            logger.info(f"model -> {model}")
            logger.info(
                f"model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4} B, "
                f"{get_parameter_sizes(model) * 4 / 1024} KB, {get_parameter_sizes(model) * 4 / 1024 / 1024} MB."
            )

            link_predictor = model.link_predictor
            model.link_predictor = None
            old_ckpt_path = (
                f"./saved_models/std_link_{args.dataset_name}_TPNet_seed{args.seed}.pkl"
            )
            state_dict = torch.load(old_ckpt_path, map_location=args.device)["model"]
            dynamic_backbone_state_dict = {
                key[2:]: state_dict[key] for key in state_dict if key.startswith("0.")
            }
            link_predictor_state_dict = {
                key[2:]: state_dict[key] for key in state_dict if key.startswith("1.")
            }

            model.load_state_dict(dynamic_backbone_state_dict)
            link_predictor.load_state_dict(link_predictor_state_dict)
            model.link_predictor = link_predictor
            torch.save(
                {"model": model.state_dict(), "args": vars(args)},
                f"./saved_models/std_merge_link_{args.dataset_name}_TPNet_seed{args.seed}.pkl",
            )
