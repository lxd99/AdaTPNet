import math
import timeit
from tqdm import tqdm
import os
import sys
from pathlib import Path

os.environ["WANDB_MODE"] = "disabled"  # disable wandb logging
os.environ["WANDB__SERVICE_WAIT"] = "300"
os.environ["WANDB_INIT_TIMEOUT"] = "120"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
project_path = Path(__file__).parent.resolve()
os.environ["WANDB_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CACHE_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CONFIG_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_DATA_DIR"] = f"{project_path}/wandb"

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
import os.path as osp
import numpy as np
import torch
from torch_geometric.loader import TemporalDataLoader

# internal imports
from tgb.linkproppred.evaluate import Evaluator
from shared_utils.EarlyStopping import EarlyStopping
from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
from modules.TNCN import TNCN
import argparse
from shared_utils.utils import get_logger, set_random_seed, set_thread
from shared_utils.metrics import WandbLinkLogger
import time
import torch.nn as nn


def get_args():
    parser = argparse.ArgumentParser("*** TNCN ***")
    parser.add_argument(
        "--prefix", type=str, help="prefix of the experiment", default="test"
    )
    parser.add_argument(
        "--dataset_name", type=str, help="Dataset name", default="tgbl-wiki"
    )
    parser.add_argument("--lr", type=float, help="Learning rate", default=1e-4)
    parser.add_argument("--bs", type=int, help="Batch size", default=200)
    parser.add_argument(
        "--k_value", type=int, help="k_value for computing ranking metrics", default=10
    )
    parser.add_argument("--num_epoch", type=int, help="Number of epochs", default=50)
    parser.add_argument("--mem_dim", type=int, help="Memory dimension", default=100)
    parser.add_argument("--time_dim", type=int, help="Time dimension", default=100)
    parser.add_argument("--emb_dim", type=int, help="Embedding dimension", default=100)
    parser.add_argument(
        "--patience", type=float, help="Early stopper patience", default=5
    )
    parser.add_argument(
        "--num_run", type=int, help="Number of iteration runs", default=1
    )
    parser.add_argument(
        "--num_neighbors",
        type=int,
        help="Number of stored recent neighbors",
        default=10,
    )
    parser.add_argument(
        "--nei_sampler",
        type=str,
        help="Neighbor sampler, r for random, fr for fast random with bias, l for last",
        default="l",
    )
    parser.add_argument(
        "--hop_num", type=int, help="hop number of neighbors", default=1
    )
    parser.add_argument(
        "--NCN_mode",
        type=int,
        help="NCN hop kind, 0 for 0&1 hop, 1 for 1 hop, 2 for 0~2 hop",
        default=1,
    )
    parser.add_argument("--patch_num", type=int, help="patch number", default=1)
    parser.add_argument(
        "--msg_func", type=str, help="message function", default="identity"
    )
    parser.add_argument(
        "--upd_func",
        type=str,
        help="update function",
        default="gru",
        choices=["gru", "rnn"],
    )
    parser.add_argument(
        "--emb_func", type=str, help="embedding function", default="GraphAttention"
    )
    parser.add_argument("--agg_func", type=str, help="aggregator", default="last")
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="device",
    )
    parser.add_argument("--model_name", type=str, help="Model Name", default="TNCN")
    parser.add_argument(
        "--batch_inference",
        action="store_true",
        help="whether to use batch inference",
    )
    parser.add_argument(
        "--begin_run",
        type=int,
        default=0,
        help="the begin id of run",
    )
    parser.add_argument(
        "--load_best_config",
        action="store_true",
        help="whether to load the best config",
    )
    parser.add_argument(
        "--mask_ratio",
        type=float,
        default=0.0,
        help="the mask ratio for mask forward",
    )

    try:
        args = parser.parse_args()
    except:
        parser.print_help()
        sys.exit(0)

    # TODO: add config for tgbl-flight
    if args.load_best_config:
        args.time_dim = 100
        if args.dataset_name == "tgbl-wiki":
            args.hop_num = 2
            args.NCN_mode = 2
            args.num_neighbors = 15
            args.mem_dim = 184
            args.emb_dim = 184
            args.batch_inference = False
        elif args.dataset_name == "tgbl-review":
            args.hop_num = 2
            args.NCN_mode = 2
            args.num_neighbors = 15
            args.mem_dim = 184
            args.emb_dim = 184
            args.batch_inference = False
        elif args.dataset_name == "tgbl-coin":
            args.hop_num = 2
            args.NCN_mode = 2
            args.num_neighbors = 10
            args.mem_dim = 100
            args.emb_dim = 100
            args.batch_inference = True
        elif args.dataset_name == "tgbl-comment":
            args.hop_num = 1
            args.NCN_mode = 0
            args.num_neighbors = 10
            args.mem_dim = 100
            args.emb_dim = 100
            args.batch_inference = True
        elif args.dataset_name == "tgbl-flight":
            args.hop_num = 1
            args.NCN_mode = 0
            args.num_neighbors = 10
            args.mem_dim = 100
            args.emb_dim = 100
            args.batch_inference = True
        else:
            raise ValueError("Not implemented dataset_type")

    return args, sys.argv


# ==========
# ========== Define helper function...
# ==========


def train(
    model: TNCN,
    train_loader: TemporalDataLoader,
    optimizer,
    device,
    criterion,
    evaluator: Evaluator,
    metric: str,
):
    r"""
    Training procedure for TNCN model
    This function uses some objects that are globally defined in the current scrips

    Parameters:
        None
    Returns:
        None

    """

    model.train()
    model.reset_state()

    train_losses = []
    train_metrics = []

    for batch in tqdm(train_loader):
        batch = batch.to(device)
        optimizer.zero_grad()

        # ([batch,],torch.int64) for src, pos_dst, t
        # ([batch, msg_dim],np.float32) for msg dimensions
        src, pos_dst, t, msg = batch.src, batch.dst, batch.t, batch.msg

        # Sample negative destination nodes.
        neg_dst = torch.randint(
            min_dst_idx,
            max_dst_idx + 1,
            (src.size(0),),
            dtype=torch.long,
            device=device,
        )

        concat_src_node_ids = torch.cat([src, src])
        concat_dst_node_ids = torch.cat([pos_dst, neg_dst])
        concat_timestamps = torch.cat([t, t])
        # [2*batch,1]
        concat_logits = model.mask_forward(
            src_node_ids=concat_src_node_ids,
            dst_node_ids=concat_dst_node_ids,
            node_interact_times=concat_timestamps,
            mask_ratio=args.mask_ratio,
        )
        loss = criterion(
            concat_logits,
            torch.cat(
                [
                    torch.ones_like(concat_logits[: len(src)]),
                    torch.zeros_like(concat_logits[len(src) :]),
                ]
            ),
        )
        model.update_state(
            src_node_ids=src,
            dst_node_ids=pos_dst,
            node_interact_times=t,
            edge_features=msg,
        )

        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

        input_dict = {
            "y_pred_pos": concat_logits[: len(src)],
            "y_pred_neg": concat_logits[len(src) :],
            "eval_metric": [metric],
        }
        train_metrics.append({metric: evaluator.eval(input_dict)[metric]})

    return train_losses, train_metrics


@torch.no_grad()
def test(
    dataset_name: str,
    model: TNCN,
    loader,
    neg_sampler,
    split_mode,
    evaluator: Evaluator,
    metric,
    device,
    batch_inference,
    mask_ratio,
):
    r"""
    Evaluated the dynamic link prediction
    Evaluation happens as 'one vs. many', meaning that each positive edge is evaluated against many negative edges

    Parameters:
        loader: an object containing positive attributes of the positive edges of the evaluation set
        neg_sampler: an object that gives the negative edges corresponding to each positive edge
        split_mode: specifies whether it is the 'validation' or 'test' set to correctly load the negatives
    Returns:
        perf_metric: the result of the performance evaluaiton
    """
    model.eval()

    eval_metrics = []
    eval_losses = [0.0]

    for pos_batch in tqdm(loader):
        pos_src, pos_dst, pos_t, pos_msg = (
            pos_batch.src,
            pos_batch.dst,
            pos_batch.t,
            pos_batch.msg,
        )

        #########################
        neg_batch_list = neg_sampler.query_batch(
            pos_src, pos_dst, pos_t, split_mode=split_mode
        )
        if dataset_name == "tgbl-wiki":
            neg_batch_list = [
                x if len(x) == 999 else x + x[-1:] for x in neg_batch_list
            ]

        if not batch_inference:
            # NOTE: We must inference by single edge here, or the online neighbor sampler will lead to possible message
            # exchange across samples in the batch
            for idx, neg_batch in enumerate(neg_batch_list):
                src = torch.full((1 + len(neg_batch),), pos_src[idx], device=device)
                dst = torch.tensor(
                    np.concatenate(
                        ([np.array([pos_dst.cpu().numpy()[idx]]), np.array(neg_batch)]),
                        axis=0,
                    ),
                    device=device,
                )
                timestamps = pos_t[idx].repeat(len(src))

                # [neg_sample_per_edge+1,1]
                y_pred = model.mask_forward(
                    src_node_ids=src,
                    dst_node_ids=dst,
                    node_interact_times=timestamps,
                    mask_ratio=args.mask_ratio,
                )
                # compute MRR
                input_dict = {
                    "y_pred_pos": np.array([y_pred[0, :].squeeze(dim=-1).cpu()]),
                    "y_pred_neg": np.array(y_pred[1:, :].squeeze(dim=-1).cpu()),
                    "eval_metric": [metric],
                }
                eval_metrics.append({metric: evaluator.eval(input_dict)[metric]})
        else:
            neg_dst = torch.tensor(
                np.array(neg_batch_list), dtype=pos_src.dtype, device=device
            )
            concat_src_node_ids = pos_src.repeat_interleave(neg_dst.size(1) + 1)
            concat_dst_node_ids = torch.cat(
                [pos_dst.unsqueeze(1), neg_dst], dim=1
            ).reshape(-1)
            concat_timestamps = pos_t.repeat_interleave(neg_dst.size(1) + 1)
            # [neg_sample_per_edge+1,1]
            y_pred = (
                model.mask_forward(
                    src_node_ids=concat_src_node_ids,
                    dst_node_ids=concat_dst_node_ids,
                    node_interact_times=concat_timestamps,
                    mask_ratio=mask_ratio,
                )
                .squeeze(-1)
                .reshape(len(pos_src), -1)
            )
            # compute MRR
            input_dict = {
                "y_pred_pos": y_pred[:, 0].cpu().numpy(),
                "y_pred_neg": y_pred[:, 1:].cpu().numpy(),
                "eval_metric": [metric],
            }
            eval_metrics.append({metric: evaluator.eval(input_dict)[metric]})

        model.update_state(
            src_node_ids=pos_src,
            dst_node_ids=pos_dst,
            node_interact_times=pos_t,
            edge_features=pos_msg,
        )

    return eval_losses, eval_metrics


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    # Start...
    start_overall = timeit.default_timer()
    # ========== set parameters...
    args, _ = get_args()
    logger = get_logger(
        prefix=args.prefix, dataset_name=args.dataset_name, model_name=args.model_name
    )
    # logger.info(args)

    DATA = args.dataset_name
    LR = args.lr
    BATCH_SIZE = args.bs
    K_VALUE = args.k_value
    NUM_EPOCH = args.num_epoch
    MEM_DIM = args.mem_dim
    TIME_DIM = args.time_dim
    EMB_DIM = args.emb_dim
    PATIENCE = args.patience
    NUM_RUNS = args.num_run
    NUM_NEIGHBORS = args.num_neighbors
    HOP_NUM = args.hop_num
    NCN_MODE = args.NCN_mode
    device = f"cuda:{args.gpu}"
    CN_TIME_DECAY = False
    # ==========

    # data loading
    dataset = PyGLinkPropPredDataset(name=DATA, root="datasets")
    train_mask = dataset.train_mask
    val_mask = dataset.val_mask
    test_mask = dataset.test_mask
    data = dataset.get_TemporalData()
    data = data.to(device)
    metric = dataset.eval_metric

    train_data = data[train_mask]
    val_data = data[val_mask]
    test_data = data[test_mask]

    train_loader = TemporalDataLoader(train_data, batch_size=BATCH_SIZE)
    val_loader = TemporalDataLoader(val_data, batch_size=BATCH_SIZE)
    test_loader = TemporalDataLoader(test_data, batch_size=BATCH_SIZE)

    # Ensure to only sample actual destination nodes as negatives.
    min_dst_idx, max_dst_idx = int(data.dst.min()), int(data.dst.max())
    dataset.load_val_ns()
    dataset.load_test_ns()

    #### print something ############
    evaluator = Evaluator(name=DATA)
    neg_sampler = dataset.negative_sampler

    val_metric_all_runs, test_metric_all_runs = [], []

    for run_idx in range(args.begin_run, NUM_RUNS):
        args.seed = run_idx
        logger.info(f"********** Run {run_idx + 1} starts. **********")

        logger.info(f"configuration is {args}")
        start_run = timeit.default_timer()

        set_random_seed(args.seed)
        set_thread(3)
        model = TNCN(
            data=data,
            memory_dim=MEM_DIM,
            time_dim=TIME_DIM,
            embedding_dim=EMB_DIM,
            hidden_channels=256,
            neighbor_sampler_type=args.nei_sampler,
            num_neighbors=NUM_NEIGHBORS,
            message_function_type=args.msg_func,
            aggregator_function_type=args.agg_func,
            embedding_function_type=args.emb_func,
            ncn_mode=NCN_MODE,
            hop_num=HOP_NUM,
            t_enc_grad=False if DATA == "tgbl-review" else True,
            cn_time_decay=CN_TIME_DECAY,
            device=device,
        )
        model.memory_link_predictor = nn.Sequential(
            nn.Linear(MEM_DIM * 2, EMB_DIM), nn.ReLU(), nn.Linear(EMB_DIM, 1)
        )
        model = model.to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LR,
        )
        criterion = torch.nn.BCEWithLogitsLoss()

        save_result_path = f"./saved_results/{args.prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.json"
        wandb_logger = WandbLinkLogger("run", args, save_result_path, logger)
        wandb_logger.watch(model)

        save_model_path = f"./saved_models/{args.prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
        early_stopping = EarlyStopping(
            patience=PATIENCE,
            save_model_path=save_model_path,
            logger=logger,
            model_name=args.model_name,
        )

        # ==================================================== Train & Validation

        val_perf_list = []
        begin_run_time = time.time()
        for epoch in range(NUM_EPOCH):
            # training
            train_losses, train_metrics = train(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                device=device,
                criterion=criterion,
                evaluator=evaluator,
                metric=metric,
            )
            backuped_states = model.backup_state()

            val_losses, val_metrics = test(
                dataset_name=args.dataset_name,
                model=model,
                loader=val_loader,
                neg_sampler=neg_sampler,
                split_mode="val",
                evaluator=evaluator,
                metric=metric,
                device=device,
                batch_inference=args.batch_inference,
                mask_ratio=args.mask_ratio,
            )

            _, val_metric_dict = wandb_logger.log_epoch(
                raw_train_losses=train_losses,
                raw_train_metrics=train_metrics,
                raw_val_losses=val_losses,
                raw_val_metrics=val_metrics,
                epoch=epoch,
            )

            # NOTE: after backup, we need to set to train
            model.train()
            model.restore_state(backuped_states)

            # check for early stopping
            if early_stopping.weighted_step(
                val_metric_dict[metric], model, args, epoch
            ):
                break

        model.train()
        early_stopping.load_checkpoint(model, map_location=device)

        # final testing
        val_losses, val_metrics = test(
            dataset_name=args.dataset_name,
            model=model,
            loader=val_loader,
            neg_sampler=neg_sampler,
            split_mode="val",
            evaluator=evaluator,
            metric=metric,
            device=device,
            batch_inference=args.batch_inference,
            mask_ratio=args.mask_ratio,
        )
        test_losses, test_metrics = test(
            dataset_name=args.dataset_name,
            model=model,
            loader=test_loader,
            neg_sampler=neg_sampler,
            split_mode="test",
            evaluator=evaluator,
            metric=metric,
            device=device,
            batch_inference=args.batch_inference,
            mask_ratio=args.mask_ratio,
        )
        val_metric_dict, test_metric_dict = wandb_logger.log_run(
            raw_val_losses=val_losses,
            raw_val_metrics=val_metrics,
            raw_test_losses=test_losses,
            raw_test_metrics=test_metrics,
            time_cost=time.time() - begin_run_time,
            memory_cost=torch.cuda.max_memory_allocated(device=device),
            run=run_idx,
        )
        val_metric_all_runs.append(val_metric_dict)
        test_metric_all_runs.append(test_metric_dict)

    if args.num_run > 1:
        wandb_logger = WandbLinkLogger("summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=args.num_run,
        )
