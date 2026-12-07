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
from tqdm import tqdm
import numpy as np
import warnings
import torch
import torch.nn as nn
from models.TPNet import TPNet, RandomProjectionModule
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
from shared_utils.metrics import LossFunction
from tgb.linkproppred.evaluate import Evaluator
import argparse

def get_link_prediction_args(is_evaluation: bool = False):
    """
    get the args for the link prediction task
    :param is_evaluation: boolean, whether in the evaluation process
    :return:
    """
    # arguments
    parser = argparse.ArgumentParser("Interface for the link prediction task")
    parser.add_argument(
        "--prefix", type=str, help="prefix of the experiment", default="test"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        help="dataset to be used",
        default="tgbl-wiki",
        choices=[
            "tgbl-wiki",
            "tgbl-review",
            "tgbl-coin",
            "tgbl-comment",
            "tgbl-flight",
        ],
    )
    parser.add_argument("--batch_size", type=int, default=200, help="batch size")
    parser.add_argument(
        "--model_name",
        type=str,
        default="TPNet",
        help="name of the model, note that EdgeBank is only applicable for evaluation",
        choices=["TPNet"],
    )
    parser.add_argument("--gpu", type=int, default=0, help="number of gpu to use")
    parser.add_argument(
        "--output_dim", type=int, default=172, help="dimension of the output embedding"
    )
    parser.add_argument(
        "--num_neighbors",
        type=int,
        default=20,
        help="number of neighbors to sample for each node",
    )
    parser.add_argument(
        "--sample_neighbor_strategy",
        type=str,
        default="recent",
        choices=["uniform", "recent", "time_interval_aware"],
        help="how to sample historical neighbors",
    )
    parser.add_argument(
        "--time_scaling_factor",
        default=1e-6,
        type=float,
        help="the hyperparameter that controls the sampling preference with time interval, "
        "a large time_scaling_factor tends to sample more on recent links, 0.0 corresponds to uniform sampling, "
        "it works when sample_neighbor_strategy == time_interval_aware",
    )
    parser.add_argument(
        "--num_layers", type=int, default=2, help="number of model layers"
    )
    parser.add_argument(
        "--time_feat_dim", type=int, default=100, help="dimension of the time embedding"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.0001, help="learning rate"
    )
    parser.add_argument("--dropout", type=float, default=0.1, help="dropout rate")
    parser.add_argument("--num_epochs", type=int, default=100, help="number of epochs")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight decay")
    parser.add_argument(
        "--patience", type=int, default=20, help="patience for early stopping"
    )
    parser.add_argument("--num_runs", type=int, default=1, help="number of runs")
    parser.add_argument(
        "--negative_sample_strategy",
        type=str,
        default="random",
        choices=["random", "historical", "inductive", "new_random"],
        help="strategy for the negative edge sampling",
    )
    parser.add_argument(
        "--load_best_configs",
        action="store_true",
        default=False,
        help="whether to load the best configurations",
    )
    parser.add_argument(
        "--train_neg_num",
        type=int,
        default=1,
        help="the number of negative edge per postive edge in training",
    )
    parser.add_argument(
        "--train_negative_sample_strategy",
        type=str,
        default="random",
        choices=["random", "historical", "inductive", "new_random"],
        help="strategy for the negative edge sampling",
    )
    parser.add_argument(
        "--train_loss_type",
        type=str,
        default="pointwise",
        choices=["pointwise", "listwise"],
        help="the loss function type of training",
    )
    parser.add_argument(
        "--use_random_projection",
        action="store_true",
        help="whether use the random projection",
    )
    parser.add_argument(
        "--rp_num_layer", type=int, default=2, help="the layer of random projection"
    )
    parser.add_argument(
        "--rp_time_decay_weight",
        type=float,
        default=0.000001,
        help="the first weight of the time decay",
    )
    parser.add_argument(
        "--rp_dim_factor",
        type=int,
        default=10,
        help="the dim factor of random feature w.r.t. the node num",
    )
    parser.add_argument(
        "--encode_not_rp", action="store_true", help="whether to user rpnet in encoder"
    )
    parser.add_argument(
        "--decode_not_rp",
        action="store_true",
        help="whether to user rpnet in link decoder",
    )
    parser.add_argument(
        "--rp_not_scale",
        action="store_true",
        help="whether to scale and relu for inner product of random projections",
    )
    parser.add_argument(
        "--not_encode",
        action="store_true",
        help="whether to user node embeddings in link predictor",
    )
    parser.add_argument(
        "--enforce_dim",
        type=int,
        default=-1,
        help="whether specific the dimension of random prjections",
    )
    parser.add_argument(
        "--rp_use_matrix",
        action="store_true",
        help="whether replace the random projection with temporal walk matrices",
    )
    parser.add_argument(
        "--not_embedding",
        action="store_true",
        help="whether to use the embedding model in TPNet",
    )
    parser.add_argument(
        "--mask_ratio",
        type=float,
        default=0.0,
        help="the mask ratio for masked forward",
    )

    try:
        args = parser.parse_args()
        args.device = (
            f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
        )
    except:
        parser.print_help()
        sys.exit()
    
    if args.load_best_configs:
        args.rp_num_layer = 2
        if args.use_random_projection:
            if args.dataset_name == "tgbl-review":
                args.rp_time_decay_weight = 0.0000001
            else:
                args.rp_time_decay_weight = 0.000001

    return args

def evaluate_model_link_prediction(
    dataset_name: str,
    model: TPNet,
    dtype: str,
    eval_metric_name: str,
    neighbor_sampler: NeighborSampler,
    evaluate_idx_data_loader: DataLoader,
    evaluate_neg_edge_sampler: NegativeEdgeSampler,
    evaluate_data: Data,
    evaluator: Evaluator,
    loss_func: nn.Module,
    mask_ratio:float,
    logger: logging.Logger = None,
):
    """
    evaluate models on the link prediction task
    :param model_name: str, name of the model
    :param model: nn.Module, the model to be evaluated
    :param neighbor_sampler: NeighborSampler, neighbor sampler
    :param evaluate_idx_data_loader: DataLoader, evaluate index data loader
    :param evaluate_neg_edge_sampler: NegativeEdgeSampler, evaluate negative edge sampler
    :param evaluate_data: Data, data to be evaluated
    :param loss_func: nn.Module, loss function
    :param num_neighbors: int, number of neighbors to sample for each node
    :param time_gap: int, time gap for neighbors to compute node features
    :param logger:
    :return:
    """

    model.set_neighbor_sampler(neighbor_sampler)
    model.eval()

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
            # to avoide mismatched shape when perform batch computation,we pad it with an empty edge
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
            concat_src_node_ids = np.concatenate(
                [batch_src_node_ids, batch_neg_src_node_ids]
            )
            concat_dst_node_ids = np.concatenate(
                [batch_dst_node_ids, batch_neg_dst_node_ids]
            )
            concat_node_interact_times = np.concatenate(
                [batch_node_interact_times, batch_neg_node_interact_times]
            )

            edge_logits = model.mask_forward(
                src_node_ids=concat_src_node_ids,
                dst_node_ids=concat_dst_node_ids,
                node_interact_times=concat_node_interact_times,
                mask_ratio=mask_ratio
            ).squeeze(dim=-1)
            positive_logits, negative_logits = (
                edge_logits[: len(batch_src_node_ids)],
                edge_logits[len(batch_src_node_ids) :],
            )
            if model.random_projections is not None:
                model.random_projections.update(
                    src_node_ids=batch_src_node_ids,
                    dst_node_ids=batch_dst_node_ids,
                    node_interact_times=batch_node_interact_times,
                )

            # get eval loss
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

            # get eval metric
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
    logger = get_logger(
        prefix=args.prefix, dataset_name=args.dataset_name, model_name=args.model_name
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
    # reduce the inference batch size of tgbl-wiki and tgbl-review to avoide OOM error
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
            # create the model to maintain the temporal walk matrices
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
        model.memory_link_predictor = nn.Sequential(nn.Linear(random_projections.pair_wise_feature_dim,args.output_dim),
                                                    nn.ReLU(),nn.Linear(args.output_dim,1))
        logger.info(f"model -> {model}")
        logger.info(
            f"model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4} B, "
            f"{get_parameter_sizes(model) * 4 / 1024} KB, {get_parameter_sizes(model) * 4 / 1024 / 1024} MB."
        )

        optimizer = torch.optim.Adam(
            params=model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        model = model.to(args.device)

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

        for epoch in range(args.num_epochs):

            model.train()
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

                concat_src_node_ids = np.concatenate(
                    [batch_src_node_ids, batch_neg_src_node_ids]
                )
                concat_dst_node_ids = np.concatenate(
                    [batch_dst_node_ids, batch_neg_dst_node_ids]
                )
                concat_node_interact_times = np.concatenate(
                    [batch_node_interact_times, batch_neg_node_interact_times]
                )

                edge_logits = model.mask_forward(
                    src_node_ids=concat_src_node_ids,
                    dst_node_ids=concat_dst_node_ids,
                    node_interact_times=concat_node_interact_times,
                    mask_ratio=args.mask_ratio
                ).squeeze(dim=-1)

                if args.use_random_projection:
                    # update the random projections of temporal walk matrices after observing positive links
                    random_projections.update(
                        src_node_ids=batch_src_node_ids,
                        dst_node_ids=batch_dst_node_ids,
                        node_interact_times=batch_node_interact_times,
                    )

                loss = train_loss_fn.forward(
                    positive_logits=edge_logits[: len(batch_src_node_ids)],
                    negative_logits=edge_logits[len(batch_src_node_ids) :],
                )
                train_losses.append(loss.item())
                input_dict = {
                    "y_pred_pos": edge_logits[: len(batch_src_node_ids)],
                    "y_pred_neg": edge_logits[len(batch_src_node_ids) :].reshape(
                        -1, args.train_neg_num
                    ),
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
                dtype="val",
                eval_metric_name=eval_metric_name,
                neighbor_sampler=full_neighbor_sampler,
                evaluate_idx_data_loader=val_idx_data_loader,
                evaluate_neg_edge_sampler=eval_neg_edge_sampler,
                evaluator=evaluator,
                evaluate_data=val_data,
                loss_func=loss_func,
                mask_ratio = args.mask_ratio,
                logger=logger,
            )

            # reload the train memory to ensure the saved model can be reload for validation and test
            if args.use_random_projection:
                random_projections.reload_random_projections(
                    train_backup_random_projections
                )
                del train_backup_random_projections

            _, val_metric_dict = wandb_logger.log_epoch(
                raw_train_losses=train_losses,
                raw_train_metrics=train_metrics,
                raw_val_losses=val_losses,
                raw_val_metrics=val_metrics,
                epoch=epoch,
            )

            early_stop = early_stopping.weighted_step(
                val_metric_dict[eval_metric_name], model, args, epoch + 1
            )

            if early_stop:
                break

        # load the best model
        logger.info(
            f"---------Load the best parameters at epoch {early_stopping.best_epoch}-------"
        )
        early_stopping.load_checkpoint(model)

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
            mask_ratio=args.mask_ratio,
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
            mask_ratio = args.mask_ratio,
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

    # store the average metrics at the log of the last run
    if args.num_runs > 1:
        wandb_logger = WandbLinkLogger("summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=args.num_runs,
        )

    sys.exit()
