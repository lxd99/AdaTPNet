import os
import sys
import time
import warnings
from pathlib import Path

import torch

from data_utils.get_dataset import get_dataloader, get_eval_batch_size, get_performance_threshold
from shared_models.adatpnet_selector import AdaTPNetSelector
from shared_utils.EarlyStopping import EarlyStopping
from shared_utils.metrics import WandbLinkLogger
from shared_utils.utils import convert_to_gpu, get_logger, get_parameter_sizes, set_random_seed, set_thread
from tgb.linkproppred.evaluate import Evaluator
from train_AdaTPNet import (
    evaluate_on_large_dataset,
    evaluate_on_small_dataset,
    get_AdaTPNet_link_prediction_args,
)

os.environ["WANDB__SERVICE_WAIT"] = "300"
os.environ["WANDB_INIT_TIMEOUT"] = "120"
project_path = Path(__file__).parent.resolve()
os.environ["WANDB_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CACHE_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CONFIG_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_DATA_DIR"] = f"{project_path}/wandb"


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    args = get_AdaTPNet_link_prediction_args(is_evaluation=True)
    logger = get_logger(
        prefix=f"[eval]_{args.source_name}_{args.prefix}",
        dataset_name=args.dataset_name,
        model_name=args.model_name,
    )
    eval_metric_name = "mrr"
    evaluator = Evaluator(name=args.dataset_name)

    if args.last_train:
        args.val_batch_size = args.batch_size
    else:
        args.val_batch_size = get_eval_batch_size(args.batch_size, args.dataset_name)

    val_metric_all_runs, test_metric_all_runs = [], []
    for run in range(args.num_runs):
        set_random_seed(seed=run, deterministic_alg=True)
        set_thread(3)
        run_start_time = time.time()
        args.seed = run

        if args.eval_strategy == "threshold":
            args.performance_threshold = get_performance_threshold(
                args.dataset_name,
                args.load_model_name,
                args.gpu,
                args.seed,
                threshold_mode=args.threshold_mode,
                memory_tag=args.memory_tag,
            )

        logger.info(f"********** Run {run + 1} starts. **********")
        logger.info(f"configuration is {args}")

        save_result_path = (
            f"./saved_results/{args.prefix}_link_{args.source_name}_"
            f"{args.dataset_name}_{args.model_name}_seed{args.seed}.json"
        )
        wandb_logger = WandbLinkLogger("run", args, save_result_path, logger)

        _, val_loader, large_val_loader, large_test_loader = get_dataloader(
            dataset_name=args.dataset_name,
            model_name=args.load_model_name,
            ckpt_seed=args.seed,
            train_batch_size=args.batch_size,
            val_test_batch_size=args.val_batch_size,
            gpu=args.gpu,
            memory_tag=args.memory_tag,
        )

        model = AdaTPNetSelector(
            hidden_dim=args.selector_hidden_dim,
            num_layer=args.selector_num_layer,
            not_set_embedding=args.not_set_embedding,
        )
        logger.info(f"model -> {model}")
        logger.info(
            f"model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4} B, "
            f"{get_parameter_sizes(model) * 4 / 1024} KB, "
            f"{get_parameter_sizes(model) * 4 / 1024 / 1024} MB."
        )

        model = convert_to_gpu(model, device=args.device)

        save_model_path = (
            f"./saved_models/{args.prefix}_link_{args.source_name}_"
            f"{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
        )
        early_stopping = EarlyStopping(
            patience=args.patience,
            save_model_path=save_model_path,
            logger=logger,
            model_name=args.model_name,
        )

        if args.eval_strategy == "threshold":
            zero_lam_path = (
                f"./saved_models/zero_lam_link_{args.source_name}_"
                f"{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
            )
            early_stopping.load_threshold_checkpoint(
                model,
                zero_lam_path=zero_lam_path,
                map_location=args.device,
            )
        elif args.eval_strategy == "weighted":
            early_stopping.load_checkpoint(model, map_location=args.device)
        else:
            raise ValueError("Not Implemented Type")

        logger.info(f"------get final performance on dataset {args.dataset_name}------")

        small_val_losses, small_val_metrics = evaluate_on_small_dataset(
            dataloader=val_loader,
            model=model,
            device=args.device,
            evaluator=evaluator,
            eval_metric_name=eval_metric_name,
        )

        val_losses, val_metrics, test_losses, test_metrics = evaluate_on_large_dataset(
            model=model,
            args=args,
            logger=logger,
            evaluator=evaluator,
            eval_metric_name=eval_metric_name,
            val_loader=large_val_loader,
            test_loader=large_test_loader,
        )

        val_metric_dict, test_metric_dict = wandb_logger.configurate_log_run(
            raw_small_val_losses=small_val_losses,
            raw_small_val_metrics=small_val_metrics,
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
        wandb_logger = WandbLinkLogger("eval_summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=args.num_runs,
        )

    sys.exit()
