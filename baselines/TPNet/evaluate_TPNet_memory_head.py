import os
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn

from models.TPNet import RandomProjectionModule, TPNet
from models.modules import MemoryFeaturePredictor
from train_TPNet_memory_head import evaluate_model_link_prediction
from utils.DataLoader import get_idx_data_loader, get_link_prediction_data
from utils.graph_sampler import get_neighbor_sampler
from utils.load_configs import get_link_prediction_args

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from shared_utils.EarlyStopping import EarlyStopping
from shared_utils.metrics import WandbLinkLogger
from shared_utils.utils import get_logger, get_parameter_sizes, set_random_seed, set_thread
from tgb.linkproppred.evaluate import Evaluator


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    warnings.filterwarnings("ignore")

    args = get_link_prediction_args(is_evaluation=True)
    if not args.use_random_projection:
        raise ValueError("TPNet memory-head evaluation requires --use_random_projection")

    ckpt_prefix = args.prefix
    eval_prefix = f"[eval_memory]_{ckpt_prefix}"
    os.environ.setdefault("WANDB_MODE", "disabled")

    logger = get_logger(
        prefix=eval_prefix,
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
    val_idx_data_loader = get_idx_data_loader(
        indices_list=list(range(len(val_data.src_node_ids))),
        batch_size=eval_batch_size,
        shuffle=False,
    )
    test_idx_data_loader = get_idx_data_loader(
        indices_list=list(range(len(test_data.src_node_ids))),
        batch_size=eval_batch_size,
        shuffle=False,
    )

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
            f"{get_parameter_sizes(model) * 4 / 1024} KB, "
            f"{get_parameter_sizes(model) * 4 / 1024 / 1024} MB."
        )

        load_model_path = (
            f"./saved_models/{ckpt_prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
        )
        early_stopping = EarlyStopping(
            patience=0,
            save_model_path=load_model_path,
            logger=logger,
            model_name=args.model_name,
        )

        model = model.to(args.device)
        early_stopping.load_checkpoint(model, map_location="cpu")

        # Keep random-projection state loaded from checkpoint during evaluation.
        memory_head = MemoryFeaturePredictor(
            memory_feature_dim=random_projections.pair_wise_feature_dim,
            output_dim=args.output_dim,
        ).to(args.device)

        memory_ckpt_path = (
            f"./saved_models/[memory_head]_{ckpt_prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
        )
        if not os.path.exists(memory_ckpt_path):
            raise FileNotFoundError(f"Missing memory-head checkpoint: {memory_ckpt_path}")

        memory_ckpt = torch.load(memory_ckpt_path, map_location=args.device)
        state_dict = memory_ckpt.get("model", memory_ckpt)
        head_state_dict = {k[2:]: v for k, v in state_dict.items() if k.startswith("1.")}
        if not head_state_dict:
            raise ValueError(
                f"Cannot find memory_head parameters (expected key prefix 1.) in {memory_ckpt_path}"
            )
        memory_head.load_state_dict(head_state_dict, strict=True)

        loss_func = nn.BCEWithLogitsLoss()
        wandb_logger = WandbLinkLogger("eval_run", args, "", logger)

        logger.info(f"---------get final memory-head performance on dataset {args.dataset_name}-------")

        val_losses, val_metrics = evaluate_model_link_prediction(
            dataset_name=args.dataset_name,
            model=model,
            memory_head=memory_head,
            dtype="val",
            eval_metric_name=eval_metric_name,
            neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=val_idx_data_loader,
            evaluate_neg_edge_sampler=eval_neg_edge_sampler,
            evaluate_data=val_data,
            evaluator=evaluator,
            loss_func=loss_func,
            logger=logger,
        )

        test_losses, test_metrics = evaluate_model_link_prediction(
            dataset_name=args.dataset_name,
            model=model,
            memory_head=memory_head,
            dtype="test",
            eval_metric_name=eval_metric_name,
            neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=test_idx_data_loader,
            evaluate_neg_edge_sampler=eval_neg_edge_sampler,
            evaluate_data=test_data,
            evaluator=evaluator,
            loss_func=loss_func,
            logger=logger,
        )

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

    if args.num_runs > 1:
        logger.info(f"-----------memory-head metrics over {args.num_runs} runs-----------")
        wandb_logger = WandbLinkLogger("eval_summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=args.num_runs,
        )

    sys.exit()
