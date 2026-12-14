import sys
sys.path.append('..')
from shared_utils.utils import get_logger
from tgb.linkproppred.evaluate import Evaluator
from shared_utils.EarlyStopping import EarlyStopping
from shared_utils.metrics import WandbLinkLogger
from shared_utils.utils import (
    set_thread,
    set_random_seed,
    convert_to_gpu,
    get_parameter_sizes,
)
from shared_models.rule_selector import RuleSelector
import torch.nn as nn
import torch
import json
import warnings
import numpy as np
from tqdm import tqdm
import logging
import time
import sys
import os
from pathlib import Path
import argparse
from torch.nn.functional import logsigmoid
from data_utils.get_dataset import (
    NumpyMemmapDataLoader,
    get_eval_batch_size,
    get_performance_threshold,
    get_dataloader,
)
import distutils.util
import math

# os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB__SERVICE_WAIT"] = "300"
os.environ["WANDB_INIT_TIMEOUT"] = "120"
project_path = Path(__file__).parent.resolve()
os.environ["WANDB_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CACHE_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CONFIG_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_DATA_DIR"] = f"{project_path}/wandb"


def get_metric(logits, metric_name, evaluator):
    input_dict = {
        "y_pred_pos": logits[:, 0],
        "y_pred_neg": logits[:, 1:],
        "eval_metric": [metric_name],
    }
    return evaluator.eval(input_dict)[metric_name]


@torch.no_grad()
def evaluate_on_large_dataset(
    model: RuleSelector,
    args: argparse.Namespace,
    logger: logging.Logger,
    evaluator,
    eval_metric_name,
    test_loader: NumpyMemmapDataLoader,
):
    model.eval()
    evaluate_metrics = {"test": []}
    for dtype, data_loader in zip(["test"], [test_loader]):
        for edge_features, edge_logits in tqdm(data_loader, total=len(data_loader)):
            batch_size, sample_per_edge = edge_features.shape[:2]
            edge_features = edge_features.to(args.device)
            edge_logits = edge_logits.to(args.device)
            labels = torch.tensor(
                [1] + [0] * (sample_per_edge - 1), device=args.device, dtype=torch.float
            )[None, :].expand(batch_size, -1)

            selected_results,merged_logits = model.compute_logits_offline(
                edge_features=edge_features, edge_logits=edge_logits
            )

            # evaluate_metric_name = []
            input_dict = {
                "y_pred_pos": merged_logits[:, 0],
                "y_pred_neg": merged_logits[:, 1:],
                "eval_metric": [eval_metric_name],
            }
            evaluate_metrics[dtype].append(
                {
                    eval_metric_name: evaluator.eval(input_dict)[eval_metric_name],
                    "ratio": torch.sum(~selected_results).item()
                    / selected_results.numel(),
                }
            )

    return evaluate_metrics["test"]


# NOTE: this should support loading the saved model
def get_AdaTPNet_link_prediction_args(is_evaluation: bool = False):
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
        default="AdaTPNetSelector",
        help="name of the model, note that EdgeBank is only applicable for evaluation",
        choices=["RuleSelector", "AdaTPNetSelector"],
    )
    parser.add_argument("--gpu", type=int, default=0, help="number of gpu to use")
    parser.add_argument("--num_runs", type=int, default=3, help="number of runs")
    parser.add_argument(
        "--load_best_configs",
        action="store_true",
        default=False,
        help="whether to load the best configurations",
    )
    parser.add_argument(
        "--load_model_name",
        type=str,
        default="TPNet",
        help="the stored ckpd to load",
        choices=["TPNet", "TNCN","TNCN_multi"],
    )
    parser.add_argument(
        "--ckpt_seed",
        type=int,
        default=0,
        help="the seed of the model ckpt for constructing datasets",
    )
    parser.add_argument(
        "--last_train",
        type=lambda x: bool(distutils.util.strtobool(x)),
        default="true",
        help="whether use the last part of the training data",
    )
    parser.add_argument(
        "--load_memory",
        type=lambda x: bool(distutils.util.strtobool(x)),
        default="true",
    )
    parser.add_argument(
        "--predefined_ratio", type=float, default=0.8, help="the threshold"
    )
    parser.add_argument(
        "--load_memory_prefix",
        type=str,
        default="std",
        help="the prefix to load the saved memory_predictor & performance threshold",
    )

    try:
        args = parser.parse_args()
        args.device = (
            f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
        )
    except:
        parser.print_help()
        sys.exit()

    return args


if __name__ == "__main__":
    os.chdir('..')
    warnings.filterwarnings("ignore")
    # get arguments
    args = get_AdaTPNet_link_prediction_args(is_evaluation=False)
    logger = get_logger(
        prefix=f"{args.load_model_name}_" + args.prefix,
        dataset_name=args.dataset_name,
        model_name=args.model_name,
    )
    eval_metric_name = "mrr"
    evaluator = Evaluator(name=args.dataset_name)
    if args.last_train:
        args.val_batch_size = args.batch_size
    else:
        args.val_batch_size = get_eval_batch_size(args.batch_size, args.dataset_name)

    test_metric_all_runs = []
    for run in range(args.num_runs):
        set_random_seed(seed=run, deterministic_alg=True)
        set_thread(3)
        run_start_time = time.time()
        args.seed = run
        logger.info(f"********** Run {run + 1} starts. **********")
        logger.info(f"configuration is {args}")

        save_result_path = f"./saved_results/{args.prefix}_link_{args.load_model_name}_{args.dataset_name}_{args.model_name}_seed{args.seed}.json"
        wandb_logger = WandbLinkLogger("run", args, save_result_path, logger)

        train_loader, val_loader, large_val_loader, large_test_loader = get_dataloader(
            dataset_name=args.dataset_name,
            model_name=args.load_model_name,
            ckpt_seed=args.seed,
            train_batch_size=args.batch_size,
            val_test_batch_size=args.val_batch_size,
            gpu=args.gpu,
        )
        # Initialize the pure AdaTPNet model
        model = RuleSelector(
            edge_feature_dim=train_loader.memory_feature_dim,
            threshold=-1,
            device=args.device,
            load_memory_path=f"./saved_models/{args.load_memory_prefix}_link_{args.load_model_name}_{args.dataset_name}_mlp_seed{args.seed}.pkl",
        )
        logger.info(f"model -> {model}")
        logger.info(
            f"model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4} B, "
            f"{get_parameter_sizes(model) * 4 / 1024} KB, {get_parameter_sizes(model) * 4 / 1024 / 1024} MB."
        )

        model = convert_to_gpu(model, device=args.device)
        run_results = []
        left,right = 0,20
        best_result = {'ratio':0.0,'mrr':0.0, 'threshold':-1} 
        while (right - left) > 0.05:
            cur_threshold = (right + left) /2
            model.threshold = cur_threshold
            test_metric = evaluate_on_large_dataset(
                model=model,
                args=args,
                logger=logger,
                evaluator=evaluator,
                eval_metric_name=eval_metric_name,
                test_loader=large_test_loader
            )
            mrr, ratio = np.mean([x['mrr'] for x in test_metric]).item(),np.mean([x['ratio'] for x in test_metric]).item()
            run_results.append({'threshold':cur_threshold,'mrr':mrr,'ratio':ratio})
            if np.abs(ratio - args.predefined_ratio) < np.abs(best_result['ratio'] - args.predefined_ratio):
                best_result = run_results[-1]

            logger.info(f"range is {(left,right,cur_threshold)}, mrr is {mrr:.4f}, ratio is {ratio:.4f}")
            # if ratio is larger than predefined_ratio, we should increase the threshold
            if ratio > args.predefined_ratio:
                left = cur_threshold
            else:
                right = cur_threshold
                
        logger.info(f"best ratio is {best_result['ratio']}, and best mrr is {best_result['mrr']}")
        save_result_path = f"./saved_results/{args.prefix}_link_{args.load_model_name}_{args.dataset_name}_{args.model_name}_seed{args.seed}.json"
        json.dump({'run_results':run_results,
                   'best_result':best_result}, open(save_result_path,'w'))
        test_metric_all_runs.append(best_result)
    if args.num_runs >0:
        logger.info('======== Avg Results Across Runs ==============')
        for key in test_metric_all_runs[0]:
            key_list = [x[key] for x in test_metric_all_runs]
            logger.info(f"{key}: {np.mean(key_list):.4f} ± {np.std(key_list,ddof=1):.4f}")
        

    sys.exit()
