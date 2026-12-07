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

    # get arguments
    args = get_link_prediction_args(is_evaluation=True)

    logger = get_logger(
        prefix='[eval]_'+args.prefix, dataset_name=args.dataset_name, model_name=args.model_name
    )

    # get data for training, validation and testing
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
            deterministic_alg=args.use_random_projection or args.model_name == "NAT",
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

        # load the saved model
        load_model_path = f"./saved_models/{args.prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
        early_stopping = EarlyStopping(
            patience=0,
            save_model_path=load_model_path,
            logger=logger,
            model_name=args.model_name,
        )

        early_stopping.load_checkpoint(model, map_location="cpu")
        model = model.to(args.device)

        loss_func = nn.BCEWithLogitsLoss()
        wandb_logger = WandbLinkLogger("eval_run", args, "", logger)

        # evaluate the best model
        logger.info(
            f"---------get final performance on dataset {args.dataset_name}-------"
        )

        val_losses, val_metrics = evaluate_model_link_prediction(
            dataset_name=args.dataset_name,
            model=model,
            dtype="val",
            eval_metric_name=eval_metric_name,
            neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=val_idx_data_loader,
            evaluate_neg_edge_sampler=eval_neg_edge_sampler,
            evaluator=evaluator,
            evaluate_data=val_data,
            loss_func=loss_func,
            logger=logger,
        )

        test_losses, test_metrics = evaluate_model_link_prediction(
            dataset_name=args.dataset_name,
            model=model,
            dtype="test",
            eval_metric_name=eval_metric_name,
            neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=test_idx_data_loader,
            evaluate_neg_edge_sampler=eval_neg_edge_sampler,
            evaluator=evaluator,
            evaluate_data=test_data,
            loss_func=loss_func,
            logger=logger,
        )

        # store the evaluation metrics at the current run
        val_metric_dict, test_metric_dict = {}, {}

        val_metric_dict, test_metric_dict = wandb_logger.log_run(
            raw_val_losses=val_losses,
            raw_val_metrics=val_metrics,
            raw_test_losses=test_losses,
            raw_test_metrics=test_metrics,
            time_cost=time.time() - run_start_time,
            memory_cost=torch.cuda.max_memory_allocated(device=args.device),
            run=run,
        )
        wandb_logger.finish()

        val_metric_all_runs.append(val_metric_dict)
        test_metric_all_runs.append(test_metric_dict)

    # store the average metrics at the log of the last run
    if args.num_runs > 1:
        logger.info(f"-----------metrics over {args.num_runs} runs-----------")
        wandb_logger = WandbLinkLogger("eval_summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=args.num_runs,
        )

    sys.exit()
