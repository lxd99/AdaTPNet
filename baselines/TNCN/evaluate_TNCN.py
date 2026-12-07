import math
import timeit
from tqdm import tqdm
import os
import sys
from pathlib import Path

# os.environ["WANDB_MODE"] = "disabled"  # disable wandb logging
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
from train_TNCN import get_args,test


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    # ========== set parameters...
    args, _ = get_args()
    logger = get_logger(
        prefix='[eval]_'+args.prefix, dataset_name=args.dataset_name, model_name=args.model_name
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

    MODEL_NAME = "TNCN"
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

    for run_idx in range(NUM_RUNS):
        args.seed = run_idx
        logger.info(f"********** Run {run_idx + 1} starts. **********")

        logger.info(f"configuration is {args}")
        begin_run_time = time.time()

        set_random_seed(args.seed)
        set_thread(3)

        wandb_logger = WandbLinkLogger("eval_run",args,'',logger)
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
        ).to(device)

        save_model_path = f"./saved_models/{args.prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
        early_stopping = EarlyStopping(
            patience=PATIENCE,
            save_model_path=save_model_path,
            logger=logger,
            model_name=args.model_name,
        )

        early_stopping.load_checkpoint(model,map_location=device)


        # ==================================================== Train & Validation
        # loading the validation negative samples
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
            batch_inference=args.batch_inference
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
        wandb_logger = WandbLinkLogger("eval_summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=args.num_run,
        )
