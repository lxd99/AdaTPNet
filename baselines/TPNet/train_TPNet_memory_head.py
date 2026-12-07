import logging
import time
import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
# os.environ["WANDB_MODE"] = "disabled"  # disable wandb logging
os.environ["WANDB__SERVICE_WAIT"] = "300"
os.environ["WANDB_INIT_TIMEOUT"] = "120"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
project_path = Path(__file__).resolve().parent.parent.parent
os.environ["WANDB_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CACHE_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CONFIG_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_DATA_DIR"] = f"{project_path}/wandb"
from tqdm import tqdm
import numpy as np
import warnings
import torch
import torch.nn as nn
from models.TPNet import TPNet, RandomProjectionModule
from models.modules import MemoryFeaturePredictor
from shared_utils.utils import (
    set_thread,
    set_random_seed,
    get_parameter_sizes,
    get_logger,
)
from utils.graph_sampler import (
    get_neighbor_sampler,
    NegativeEdgeSampler,
    NeighborSampler,
)
from shared_utils.metrics import WandbLinkLogger
from utils.DataLoader import (
    get_idx_data_loader,
    get_link_prediction_data,
    DataLoader,
    Data,
)
from shared_utils.EarlyStopping import EarlyStopping
from utils.load_configs import get_link_prediction_args
from shared_utils.metrics import LossFunction
from tgb.linkproppred.evaluate import Evaluator


def evaluate_model_link_prediction(
    dataset_name: str,
    model: TPNet,
    memory_head: nn.Module,
    dtype: str,
    eval_metric_name: str,
    neighbor_sampler: NeighborSampler,
    evaluate_idx_data_loader: DataLoader,
    evaluate_neg_edge_sampler: NegativeEdgeSampler,
    evaluate_data: Data,
    evaluator: Evaluator,
    loss_func: nn.Module,
    logger: logging.Logger = None,
):
    """
    evaluate models on the link prediction task
    :param model: TPNet, the backbone model
    :param memory_head: MemoryFeaturePredictor, the memory head predictor
    :param neighbor_sampler: NeighborSampler, neighbor sampler
    :param evaluate_idx_data_loader: DataLoader, evaluate index data loader
    :param evaluate_neg_edge_sampler: NegativeEdgeSampler, evaluate negative edge sampler
    :param evaluate_data: Data, data to be evaluated
    :param loss_func: nn.Module, loss function
    :param logger: logging.Logger
    :return:
    """
    model.set_neighbor_sampler(neighbor_sampler)
    model.eval()
    memory_head.eval()

    with torch.no_grad():
        # store evaluate losses and metrics
        evaluate_losses, evaluate_metrics = [], []
        evaluate_idx_data_loader_tqdm = tqdm(evaluate_idx_data_loader, ncols=120)
        for batch_idx, evaluate_data_indices in enumerate(
            evaluate_idx_data_loader_tqdm
        ):
            evaluate_data_indices = evaluate_data_indices.numpy()
            (
                batch_src_node_ids,
                batch_dst_node_ids,
                batch_node_interact_times,
                batch_edge_ids,
            ) = (
                evaluate_data.src_node_ids[evaluate_data_indices],
                evaluate_data.dst_node_ids[evaluate_data_indices],
                evaluate_data.node_interact_times[evaluate_data_indices],
                evaluate_data.edge_ids[evaluate_data_indices],
            )

            batch_neg_dst_node_ids = evaluate_neg_edge_sampler.query_batch(
                pos_src=batch_src_node_ids - 1,
                pos_dst=batch_dst_node_ids - 1,
                pos_timestamp=batch_node_interact_times,
                split_mode=dtype,
            )
            # one edge of tgbl-wiki only has 998 negative samples (others has 999 negative samples),
            # to avoid mismatched shape when perform batch computation, we pad it with an empty edge
            if dataset_name == "tgbl-wiki":
                batch_neg_dst_node_ids = [
                    x if len(x) == 999 else x + [-1] for x in batch_neg_dst_node_ids
                ]

            batch_neg_dst_node_ids = (
                np.array(batch_neg_dst_node_ids, dtype=batch_src_node_ids.dtype) + 1
            ).reshape(-1)
            num_negative_samples_per_node = len(batch_neg_dst_node_ids) // len(
                batch_src_node_ids
            )
            assert num_negative_samples_per_node * len(batch_src_node_ids) == len(
                batch_neg_dst_node_ids
            )
            batch_neg_src_node_ids = np.repeat(
                batch_src_node_ids, repeats=num_negative_samples_per_node
            )
            batch_neg_node_interact_times = np.repeat(
                batch_node_interact_times, repeats=num_negative_samples_per_node
            )

            # Get memory features for negative samples
            batch_neg_memory_features = model.random_projections.get_pair_wise_feature(
                src_node_ids=batch_neg_src_node_ids,
                dst_node_ids=batch_neg_dst_node_ids,
            )

            # Get memory features for positive samples
            batch_memory_features = model.random_projections.get_pair_wise_feature(
                src_node_ids=batch_src_node_ids,
                dst_node_ids=batch_dst_node_ids,
            )

            # Update random projections after getting features
            if model.random_projections is not None:
                model.random_projections.update(
                    src_node_ids=batch_src_node_ids,
                    dst_node_ids=batch_dst_node_ids,
                    node_interact_times=batch_node_interact_times,
                )

            # get positive and negative probabilities
            positive_logits = memory_head(batch_memory_features).squeeze(dim=-1)
            negative_logits = memory_head(batch_neg_memory_features).squeeze(dim=-1)

            predicts = torch.cat([positive_logits, negative_logits], dim=0)
            labels = torch.cat(
                [
                    torch.ones_like(positive_logits),
                    torch.zeros_like(negative_logits),
                ],
                dim=0,
            )
            loss = loss_func(input=predicts, target=labels)
            evaluate_losses.append(loss.item())

            input_dict = {
                "y_pred_pos": positive_logits,
                "y_pred_neg": negative_logits.reshape(
                    -1, num_negative_samples_per_node
                ),
                "eval_metric": [eval_metric_name],
            }
            evaluate_metrics.append(
                {eval_metric_name: evaluator.eval(input_dict)[eval_metric_name]}
            )

            evaluate_idx_data_loader_tqdm.set_description(
                f"evaluate for the {batch_idx + 1}-th batch, evaluate loss: {loss.item()}"
            )

    return evaluate_losses, evaluate_metrics


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    warnings.filterwarnings("ignore")

    # get arguments
    args = get_link_prediction_args(is_evaluation=False)
    args.load_prefix = args.load_prefix or args.prefix
    args.prefix = f"[memory_head]_{args.prefix}"
    run_ids = args.run_ids if args.run_ids is not None else list(range(args.num_runs))
    log_prefix = (
        args.prefix
        if args.run_ids is None
        else f"{args.prefix}_seed{'-'.join(str(run) for run in run_ids)}"
    )
    logger = get_logger(
        prefix=log_prefix, dataset_name=args.dataset_name, model_name=args.model_name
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

    # initialize training neighbor sampler to retrieve temporal graph
    train_neighbor_sampler = get_neighbor_sampler(
        data=train_data,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        time_scaling_factor=args.time_scaling_factor,
        seed=0,
    )

    # initialize validation and test neighbor sampler to retrieve temporal graph
    full_neighbor_sampler = get_neighbor_sampler(
        data=full_data,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        time_scaling_factor=args.time_scaling_factor,
        seed=1,
    )

    train_neg_edge_sampler = NegativeEdgeSampler(
        src_node_ids=train_data.src_node_ids,
        dst_node_ids=train_data.dst_node_ids,
        interact_times=train_data.node_interact_times,
        last_observed_time=train_data.node_interact_times[0],
        negative_sample_strategy=args.train_negative_sample_strategy,
        seed=(
            None
            if args.train_negative_sample_strategy == "random"
            or args.train_negative_sample_strategy == "new_random"
            else 0
        ),
    )

    # get data loaders
    train_idx_data_loader = get_idx_data_loader(
        indices_list=list(range(len(train_data.src_node_ids))),
        batch_size=args.batch_size,
        shuffle=False,
    )
    # reduce the inference batch size of tgbl-wiki and tgbl-review to avoid OOM error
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

    evaluator = Evaluator(name=args.dataset_name)

    val_metric_all_runs, test_metric_all_runs = [], []

    for run in run_ids:
        set_random_seed(
            seed=run,
            deterministic_alg=args.use_random_projection or args.model_name == "NAT",
        )
        set_thread(3)

        args.seed = run

        run_start_time = time.time()
        logger.info(f"********** Run {run + 1} starts. **********")

        logger.info(f"configuration is {args}")

        # create model (same structure as train_TPNet.py for loading checkpoint)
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
            neighbor_sampler=train_neighbor_sampler,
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

        # Load checkpoint from train_TPNet.py
        checkpoint_path = f"./saved_models/{args.load_prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
        if os.path.exists(checkpoint_path):
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint_obj = torch.load(checkpoint_path, map_location=args.device)
            checkpoint = checkpoint_obj["model"]
            model.load_state_dict(checkpoint, strict=True)
            logger.info("Loaded TPNet parameters from checkpoint")
        else:
            raise ValueError(f"Checkpoint not found at {checkpoint_path}")

        # Create memory feature predictor (two-layer MLP)
        # Get memory feature dimension from random_projections
        if model.random_projections is None:
            raise ValueError("TPNet model must have random_projections to use memory head")
        memory_feature_dim = model.random_projections.pair_wise_feature_dim
        memory_head = MemoryFeaturePredictor(
            memory_feature_dim=memory_feature_dim,
            output_dim=args.output_dim,
        )

        # Freeze TPNet parameters, only train memory_head
        for param in model.parameters():
            param.requires_grad = False
        # Ensure memory_head parameters are trainable
        for param in memory_head.parameters():
            param.requires_grad = True

        logger.info(f"model -> {model}")
        logger.info(f"memory_head -> {memory_head}")
        logger.info(
            f"model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4} B, "
            f"{get_parameter_sizes(model) * 4 / 1024} KB, {get_parameter_sizes(model) * 4 / 1024 / 1024} MB."
        )
        logger.info("TPNet parameters are frozen, only memory_head will be trained")
        logger.info(f"Memory feature dimension: {memory_feature_dim}")

        # Only optimize memory_head parameters
        optimizer = torch.optim.Adam(
            params=memory_head.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        model = model.to(args.device)
        memory_head = memory_head.to(args.device)

        # Create Sequential model for saving/loading checkpoint: Sequential([TPNet, MemoryFeaturePredictor])
        wrapper_model = nn.Sequential(model, memory_head)

        save_model_path = f"./saved_models/{args.prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
        early_stopping = EarlyStopping(
            patience=args.patience,
            save_model_path=save_model_path,
            logger=logger,
            model_name=args.model_name,
        )

        loss_func = nn.BCEWithLogitsLoss()
        train_loss_fn = LossFunction(args.train_loss_type)
        save_result_path = f"./saved_results/{args.prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.json"
        wandb_logger = WandbLinkLogger("run", args, save_result_path, logger)
        wandb_logger.watch(model)
        wandb_logger.watch(memory_head)

        for epoch in range(args.num_epochs):
            model.train()
            memory_head.train()
            model.set_neighbor_sampler(train_neighbor_sampler)
            if args.use_random_projection:
                # reinitialize the random projections of temporal walk matrices at the start of each epoch
                random_projections.reset_random_projections()

            # store train losses and metrics
            train_losses, train_metrics = [], []
            train_idx_data_loader_tqdm = tqdm(train_idx_data_loader, ncols=120)
            for batch_idx, train_data_indices in enumerate(train_idx_data_loader_tqdm):
                train_data_indices = train_data_indices.numpy()
                (
                    batch_src_node_ids,
                    batch_dst_node_ids,
                    batch_node_interact_times,
                    batch_edge_ids,
                ) = (
                    train_data.src_node_ids[train_data_indices],
                    train_data.dst_node_ids[train_data_indices],
                    train_data.node_interact_times[train_data_indices],
                    train_data.edge_ids[train_data_indices],
                )

                batch_neg_src_node_ids, batch_neg_dst_node_ids = (
                    train_neg_edge_sampler.sample(
                        size=len(batch_src_node_ids) * args.train_neg_num,
                        batch_src_node_ids=batch_src_node_ids,
                        batch_dst_node_ids=batch_dst_node_ids,
                        current_batch_start_time=batch_node_interact_times[0],
                        current_batch_end_time=batch_node_interact_times[-1],
                    )
                )
                batch_neg_node_interact_times = np.repeat(
                    batch_node_interact_times, args.train_neg_num
                )

                # Get memory features for negative samples
                batch_neg_memory_features = model.random_projections.get_pair_wise_feature(
                    src_node_ids=batch_neg_src_node_ids,
                    dst_node_ids=batch_neg_dst_node_ids,
                )

                # Get memory features for positive samples
                batch_memory_features = model.random_projections.get_pair_wise_feature(
                    src_node_ids=batch_src_node_ids,
                    dst_node_ids=batch_dst_node_ids,
                )

                # Update random projections after getting features
                if args.use_random_projection:
                    random_projections.update(
                        src_node_ids=batch_src_node_ids,
                        dst_node_ids=batch_dst_node_ids,
                        node_interact_times=batch_node_interact_times,
                    )

                positive_logits = memory_head(batch_memory_features).squeeze(dim=-1)
                negative_logits = memory_head(batch_neg_memory_features).squeeze(dim=-1)

                loss = train_loss_fn.forward(
                    positive_logits=positive_logits,
                    negative_logits=negative_logits,
                )
                train_losses.append(loss.item())
                input_dict = {
                    "y_pred_pos": positive_logits,
                    "y_pred_neg": negative_logits.reshape(-1, args.train_neg_num),
                    "eval_metric": [eval_metric_name],
                }
                train_metrics.append(
                    {eval_metric_name: evaluator.eval(input_dict)[eval_metric_name]}
                )
                train_idx_data_loader_tqdm.set_description(
                    f"Epoch: {epoch + 1}, train for the {batch_idx + 1}-th batch, train loss: {loss.item()}"
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if args.use_random_projection:
                train_backup_random_projections = (
                    random_projections.backup_random_projections()
                )

            val_losses, val_metrics = evaluate_model_link_prediction(
                dataset_name=args.dataset_name,
                model=model,
                memory_head=memory_head,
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
            if args.use_random_projection:
                random_projections.reload_random_projections(
                    train_backup_random_projections
                )
            # select the best model based on all the validate metrics
            _, val_metric_dict = wandb_logger.log_epoch(
                raw_train_losses=train_losses,
                raw_train_metrics=train_metrics,
                raw_val_losses=val_losses,
                raw_val_metrics=val_metrics,
                epoch=epoch,
            )
            early_stop = early_stopping.weighted_step(
                val_metric_dict[eval_metric_name], wrapper_model, args, epoch + 1
            )
            if early_stop:
                break

        # load the best model
        logger.info(
            f"---------Load the best parameters at epoch {early_stopping.best_epoch}-------"
        )
        early_stopping.load_checkpoint(wrapper_model)
        # Update references after loading
        model = wrapper_model[0]
        memory_head = wrapper_model[1]

        # evaluate the best model
        logger.info(f"get final performance on dataset {args.dataset_name}...")

        val_losses, val_metrics = evaluate_model_link_prediction(
            dataset_name=args.dataset_name,
            model=model,
            memory_head=memory_head,
            eval_metric_name=eval_metric_name,
            dtype="val",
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
            memory_head=memory_head,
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

    if len(run_ids) > 1:
        wandb_logger = WandbLinkLogger("summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=len(run_ids),
        )

    sys.exit()

