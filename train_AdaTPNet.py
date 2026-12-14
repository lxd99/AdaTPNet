import argparse
import distutils.util
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.functional import logsigmoid
from tqdm import tqdm

from data_utils.get_dataset import (
    NumpyMemmapDataLoader,
    get_dataloader,
    get_eval_batch_size,
    get_performance_threshold,
    logit_source_name,
)
from shared_models.adatpnet_selector import AdaTPNetSelector
from data_utils.get_performance_threshold import load_merged_performance, load_performance_threshold
from shared_utils.EarlyStopping import EarlyStopping, SoftConstraintSelector
from shared_utils.metrics import WandbLinkLogger
from shared_utils.utils import (
    convert_to_gpu,
    get_logger,
    get_parameter_sizes,
    set_random_seed,
    set_thread,
)
from tgb.linkproppred.evaluate import Evaluator

os.environ["WANDB__SERVICE_WAIT"] = "300"
os.environ["WANDB_INIT_TIMEOUT"] = "120"
project_path = Path(__file__).parent.resolve()
os.environ["WANDB_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CACHE_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_CONFIG_DIR"] = f"{project_path}/wandb"
os.environ["WANDB_DATA_DIR"] = f"{project_path}/wandb"


def get_train_loss(
    memory_logits,
    embedding_logits,
    selector_scores,
    lam,
    add_log,
    temp,
    loss_type,
):
    if loss_type == "pointwise":
        labels = torch.cat(
            [torch.ones_like(embedding_logits[:, :1]), torch.zeros_like(embedding_logits[:, 1:])],
            dim=1,
        )
        memory_loss = nn.functional.binary_cross_entropy_with_logits(
            memory_logits,
            labels,
            reduction="none",
        )
        embedding_loss = nn.functional.binary_cross_entropy_with_logits(
            embedding_logits,
            labels,
            reduction="none",
        )
        selector_probabilities = selector_scores.sigmoid()
        loss = (
            selector_probabilities * memory_loss
            + (1 - selector_probabilities) * embedding_loss
        ).mean()
        return loss

    if loss_type == "pairwise":

        def shape_shift(logits):
            pos_logits = logits[:, 0]
            neg_logits = logits[:, 1:]
            pos_logits = torch.repeat_interleave(pos_logits, neg_logits.shape[1])
            return torch.stack([pos_logits, neg_logits.reshape(-1)], dim=1)

        def pairwise_reward(pos_logits, neg_logits):
            return (pos_logits > neg_logits).to(torch.float)

        batch_size, sample_per_edge = selector_scores.shape
        selector_scores = selector_scores * temp
        shift_selector_scores = shape_shift(selector_scores)
        shift_memory_logits = shape_shift(memory_logits)
        shift_embedding_logits = shape_shift(embedding_logits)

        r_mm = pairwise_reward(shift_memory_logits[:, 0], shift_memory_logits[:, 1])
        r_me = pairwise_reward(shift_memory_logits[:, 0], shift_embedding_logits[:, 1])
        r_em = pairwise_reward(shift_embedding_logits[:, 0], shift_memory_logits[:, 1])
        r_ee = pairwise_reward(
            shift_embedding_logits[:, 0],
            shift_embedding_logits[:, 1],
        )

        if not add_log:
            shift_selector_scores = shift_selector_scores.sigmoid()
            loss_correct = -(
                shift_selector_scores[:, 0] * shift_selector_scores[:, 1] * r_mm
                + shift_selector_scores[:, 0] * (1 - shift_selector_scores[:, 1]) * r_me
                + (1 - shift_selector_scores[:, 0]) * shift_selector_scores[:, 1] * r_em
                + (1 - shift_selector_scores[:, 0])
                * (1 - shift_selector_scores[:, 1])
                * r_ee
            ).mean()
            loss_ratio = -selector_scores.sigmoid().mean() * lam
            return loss_correct + loss_ratio

        shift_selector_probs = shift_selector_scores.sigmoid()
        pos_weight = (
            shift_selector_probs[:, 1] * (r_mm - r_em)
            + (1 - shift_selector_probs[:, 1]) * (r_me - r_ee)
        ).detach().reshape(batch_size, -1).sum(1, keepdim=True)
        neg_weight = (
            shift_selector_probs[:, 0] * (r_mm - r_me)
            + (1 - shift_selector_probs[:, 0]) * (r_em - r_ee)
        ).detach().reshape(batch_size, -1)
        merged_weight = torch.cat([pos_weight, neg_weight], 1)
        weight_sign = torch.sign(merged_weight)
        loss_correct = -(merged_weight * weight_sign * logsigmoid(selector_scores * weight_sign)).mean()
        loss_ratio = -logsigmoid(selector_scores).mean() * lam
        return loss_correct + loss_ratio

    if loss_type == "listwise":
        batch_size, sample_per_edge = selector_scores.shape
        labels = torch.tensor(
            [0] * batch_size,
            dtype=torch.long,
            device=memory_logits.device,
        )
        stack_selector_scores = torch.stack([selector_scores, -selector_scores], dim=2)
        stack_selector_scores = nn.functional.gumbel_softmax(stack_selector_scores, tau=temp)
        edge_scores = (
            stack_selector_scores[:, :, 0] * memory_logits
            + stack_selector_scores[:, :, 1] * embedding_logits
        )
        loss_correct = nn.functional.cross_entropy(edge_scores, labels)
        loss_ratio = -stack_selector_scores[:, :, 0].mean() * lam
        return loss_correct + loss_ratio

    raise ValueError("Not Implemented Loss Type")


def get_eval_loss(logits, labels):
    return nn.functional.binary_cross_entropy_with_logits(input=logits, target=labels)


@torch.no_grad()
def evaluate_on_small_dataset(dataloader, model, device, evaluator, eval_metric_name):
    model.eval()
    evaluate_losses, evaluate_metrics = [], []
    for memory_logits, embedding_logits in tqdm(dataloader, desc="evaluating"):
        batch_size, sample_per_edge = memory_logits.shape
        memory_logits = memory_logits.to(device)
        embedding_logits = embedding_logits.to(device)
        labels = torch.tensor(
            [1] + [0] * (sample_per_edge - 1),
            device=device,
            dtype=torch.float,
        )[None, :].expand(batch_size, -1)

        memory_arm_logits, _, _, merged_logits = model.compute_logits_offline(
            memory_logits=memory_logits,
            embedding_logits=embedding_logits,
        )

        loss = get_eval_loss(logits=merged_logits, labels=labels)
        evaluate_losses.append(loss.item())

        input_dict = {
            "y_pred_pos": merged_logits[:, 0],
            "y_pred_neg": merged_logits[:, 1:],
            "eval_metric": [eval_metric_name],
        }
        evaluate_metrics.append(
            {
                eval_metric_name: evaluator.eval(input_dict)[eval_metric_name],
                "ratio": torch.sum(memory_arm_logits >= 0).item() / memory_arm_logits.numel(),
            }
        )
    return evaluate_losses, evaluate_metrics


def get_metric(logits, metric_name, evaluator):
    input_dict = {
        "y_pred_pos": logits[:, 0],
        "y_pred_neg": logits[:, 1:],
        "eval_metric": [metric_name],
    }
    return evaluator.eval(input_dict)[metric_name]


@torch.no_grad()
def evaluate_on_large_dataset(
    model: AdaTPNetSelector,
    args: argparse.Namespace,
    logger: logging.Logger,
    evaluator,
    eval_metric_name,
    val_loader: NumpyMemmapDataLoader,
    test_loader: NumpyMemmapDataLoader,
):
    model.eval()
    evaluate_losses = {"val": [], "test": []}
    evaluate_metrics = {"val": [], "test": []}

    for dtype, data_loader in zip(["val", "test"], [val_loader, test_loader]):
        for memory_logits, embedding_logits in tqdm(data_loader, total=len(data_loader)):
            batch_size, sample_per_edge = memory_logits.shape
            memory_logits = memory_logits.to(args.device)
            embedding_logits = embedding_logits.to(args.device)
            labels = torch.tensor(
                [1] + [0] * (sample_per_edge - 1),
                device=args.device,
                dtype=torch.float,
            )[None, :].expand(batch_size, -1)

            memory_arm_logits, _, _, merged_logits = model.compute_logits_offline(
                memory_logits=memory_logits,
                embedding_logits=embedding_logits,
            )

            loss = get_eval_loss(logits=merged_logits, labels=labels)
            evaluate_losses[dtype].append(loss.item())

            input_dict = {
                "y_pred_pos": merged_logits[:, 0],
                "y_pred_neg": merged_logits[:, 1:],
                "eval_metric": [eval_metric_name],
            }
            evaluate_metrics[dtype].append(
                {
                    eval_metric_name: evaluator.eval(input_dict)[eval_metric_name],
                    "ratio": torch.sum(memory_arm_logits >= 0).item() / memory_arm_logits.numel(),
                }
            )

    return (
        evaluate_losses["val"],
        evaluate_metrics["val"],
        evaluate_losses["test"],
        evaluate_metrics["test"],
    )


def get_AdaTPNet_link_prediction_args(is_evaluation: bool = False):
    parser = argparse.ArgumentParser("Interface for AdaTPNet link prediction")
    parser.add_argument("--prefix", type=str, default="test")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="tgbl-wiki",
        choices=[
            "tgbl-wiki",
            "tgbl-review",
            "tgbl-coin",
            "tgbl-comment",
            "tgbl-flight",
        ],
    )
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument(
        "--model_name",
        type=str,
        default="AdaTPNetSelector",
        choices=["RuleSelector", "AdaTPNetSelector"],
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_runs", type=int, default=3)
    parser.add_argument(
        "--run_ids",
        type=int,
        nargs="+",
        default=None,
        help="train only these runs (seeds); defaults to range(num_runs)",
    )
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--selector_hidden_dim", type=int, default=128)
    parser.add_argument("--selector_num_layer", type=int, default=4)
    parser.add_argument(
        "--load_model_name",
        type=str,
        default="TPNet",
        choices=["TPNet", "CNEN"],
    )
    parser.add_argument(
        "--memory_tag",
        type=str,
        default=None,
        help="read <split>_memory_logit_<tag>.npy instead of <split>_memory_logit.npy",
    )
    parser.add_argument("--ckpt_seed", type=int, default=0)
    parser.add_argument(
        "--last_train",
        type=lambda x: bool(distutils.util.strtobool(x)),
        default="true",
    )
    parser.add_argument(
        "--add_log",
        type=lambda x: bool(distutils.util.strtobool(x)),
        default="true",
    )
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument(
        "--train_loss_type",
        type=str,
        default="pairwise",
        choices=["pointwise", "pairwise", "listwise"],
    )
    parser.add_argument("--factor", type=float, default=1.3)
    parser.add_argument(
        "--eval_strategy",
        type=str,
        default="threshold",
        choices=["threshold", "weighted"],
    )
    parser.add_argument(
        "--threshold_mode",
        type=str,
        default="two_branch",
        choices=["two_branch", "with_merged"],
        help="results entering the threshold: memory/embedding, or additionally the zero-lambda selector",
    )
    parser.add_argument("--ratio_weight", type=float, default=0.1)
    parser.add_argument(
        "--soft_mu",
        type=float,
        default=None,
        help="threshold strategy only: select the checkpoint maximizing "
        "ratio - soft_mu * max(0, (threshold - MRR) / (max R - min R)), with the zero-lambda selector as a candidate",
    )
    parser.add_argument(
        "--not_set_embedding",
        action="store_true",
        help="disable the set embedding for AdaTPNet",
    )
    parser.add_argument(
        "--save_epoch_dir",
        type=str,
        default=None,
        help="also save the selector and its small-val metrics after every epoch under this directory",
    )

    args = parser.parse_args()
    args.device = (
        f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    )
    args.source_name = logit_source_name(args.load_model_name, args.memory_tag)
    return args


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    args = get_AdaTPNet_link_prediction_args(is_evaluation=False)
    logger = get_logger(
        prefix=f"{args.source_name}_{args.prefix}",
        dataset_name=args.dataset_name,
        model_name=args.model_name,
    )
    eval_metric_name = "mrr"
    evaluator = Evaluator(name=args.dataset_name)

    if args.last_train:
        args.val_batch_size = args.batch_size
    else:
        args.val_batch_size = get_eval_batch_size(args.batch_size, args.dataset_name)

    run_ids = args.run_ids if args.run_ids is not None else list(range(args.num_runs))
    val_metric_all_runs, test_metric_all_runs = [], []
    for run in run_ids:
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
            if args.soft_mu is not None:
                branch_results = load_performance_threshold(
                    args.load_model_name, args.dataset_name, args.gpu, memory_tag=args.memory_tag
                )
                merged_results = load_merged_performance(
                    args.load_model_name, args.dataset_name, args.gpu, memory_tag=args.memory_tag
                )
                reference = [
                    branch_results["small_val_memory_mrr"][run],
                    branch_results["small_val_embedding_mrr"][run],
                ]
                if args.threshold_mode == "with_merged":
                    reference.append(merged_results["small_val_merged_mrr"][run])
                args.soft_scale = max(reference) - min(reference)
                args.soft_fallback = (
                    merged_results["small_val_merged_mrr"][run],
                    merged_results["small_val_merged_ratio"][run],
                )
            # Computing a missing threshold cache builds selectors and consumes the RNG.
            set_random_seed(seed=run, deterministic_alg=True)

        logger.info(f"********** Run {run + 1} starts. **********")
        logger.info(f"configuration is {args}")

        save_result_path = (
            f"./saved_results/{args.prefix}_link_{args.source_name}_"
            f"{args.dataset_name}_{args.model_name}_seed{args.seed}.json"
        )
        wandb_logger = WandbLinkLogger("run", args, save_result_path, logger)

        train_loader, val_loader, large_val_loader, large_test_loader = get_dataloader(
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

        optimizer = torch.optim.Adam(params=model.parameters(), lr=args.learning_rate)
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
        soft_selector = None
        if args.eval_strategy == "threshold" and args.soft_mu is not None:
            soft_selector = SoftConstraintSelector(
                mu=args.soft_mu,
                threshold=args.performance_threshold,
                scale=args.soft_scale,
                fallback_metric=args.soft_fallback[0],
                fallback_ratio=args.soft_fallback[1],
                save_model_path=save_model_path,
                logger=logger,
            )

        wandb_logger.watch(model)
        cur_lam = args.lam

        for epoch in range(args.num_epochs):
            model.train()
            train_losses, train_metrics = [], []
            for memory_logits, embedding_logits in tqdm(train_loader, desc="training"):
                memory_logits = memory_logits.to(args.device)
                embedding_logits = embedding_logits.to(args.device)

                memory_arm_logits, memory_logits, embedding_logits, merged_logits = model.compute_logits_offline(
                    memory_logits=memory_logits,
                    embedding_logits=embedding_logits,
                )
                loss = get_train_loss(
                    memory_logits=memory_logits,
                    embedding_logits=embedding_logits,
                    selector_scores=memory_arm_logits,
                    add_log=args.add_log,
                    lam=cur_lam,
                    temp=args.temp,
                    loss_type=args.train_loss_type,
                )
                train_losses.append(loss.item())
                if loss.requires_grad:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                train_metrics.append(
                    {
                        eval_metric_name: get_metric(merged_logits, eval_metric_name, evaluator),
                        "ratio": torch.sum(memory_arm_logits >= 0).item() / memory_arm_logits.numel(),
                        f"m_{eval_metric_name}": get_metric(memory_logits, eval_metric_name, evaluator),
                        f"e_{eval_metric_name}": get_metric(embedding_logits, eval_metric_name, evaluator),
                        "lam": cur_lam,
                    }
                )

            val_losses, val_metrics = evaluate_on_small_dataset(
                dataloader=val_loader,
                model=model,
                device=args.device,
                evaluator=evaluator,
                eval_metric_name=eval_metric_name,
            )
            _, val_metric_dict = wandb_logger.log_epoch(
                raw_train_losses=train_losses,
                raw_train_metrics=train_metrics,
                raw_val_losses=val_losses,
                raw_val_metrics=val_metrics,
                epoch=epoch,
            )

            if args.save_epoch_dir is not None:
                epoch_dir = Path(args.save_epoch_dir) / f"seed{args.seed}"
                epoch_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch + 1,
                        "small_val_mrr": val_metric_dict[eval_metric_name],
                        "small_val_ratio": val_metric_dict["ratio"],
                        "lam": cur_lam,
                        "args": vars(args),
                    },
                    epoch_dir / f"epoch{epoch + 1:03d}.pkl",
                )

            if args.eval_strategy == "threshold":
                early_stop = early_stopping.threshold_step(
                    select_metric_value=val_metric_dict[eval_metric_name],
                    select_metric_threshold=args.performance_threshold,
                    metric_value=val_metric_dict["ratio"],
                    model=model,
                    args=args,
                    epoch=epoch + 1,
                    save=soft_selector is None,
                )
                if soft_selector is not None:
                    soft_selector.step(
                        metric_value=val_metric_dict[eval_metric_name],
                        ratio=val_metric_dict["ratio"],
                        model=model,
                        args=args,
                        epoch=epoch + 1,
                    )
                if val_metric_dict[eval_metric_name] >= args.performance_threshold:
                    cur_lam = cur_lam * args.factor
                else:
                    cur_lam = cur_lam / args.factor
            elif args.eval_strategy == "weighted":
                early_stop = early_stopping.weighted_step(
                    metric_value=val_metric_dict["mrr"] + args.ratio_weight * val_metric_dict["ratio"],
                    model=model,
                    args=args,
                    epoch=epoch + 1,
                )
            else:
                raise ValueError(f"Not Implemented Strategy {args.eval_strategy}")

            if early_stop:
                break

        logger.info(
            f"--------Load the best parameters at epoch {early_stopping.best_epoch}------"
        )
        if args.eval_strategy == "threshold":
            zero_lam_path = (
                f"./saved_models/zero_lam_link_{args.source_name}_"
                f"{args.dataset_name}_{args.model_name}_seed{args.seed}.pkl"
            )
            if soft_selector is not None:
                soft_selector.load(model, zero_lam_path=zero_lam_path, map_location=args.device)
            else:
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

    if len(run_ids) > 1:
        wandb_logger = WandbLinkLogger("summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=len(run_ids),
        )

    sys.exit()
