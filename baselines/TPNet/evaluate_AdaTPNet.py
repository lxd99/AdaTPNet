import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from models.TPNet import RandomProjectionModule, TPNet
from models.modules import MemoryFeaturePredictor
from utils.DataLoader import Data, DataLoader, get_idx_data_loader, get_link_prediction_data
from utils.graph_sampler import NegativeEdgeSampler, NeighborSampler, get_neighbor_sampler
from utils.load_configs import get_link_prediction_args

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from shared_models.adatpnet_selector import AdaTPNetSelector
from shared_utils.EarlyStopping import EarlyStopping
from shared_utils.metrics import WandbLinkLogger
from shared_utils.utils import get_logger, get_parameter_sizes, set_random_seed, set_thread
from tgb.linkproppred.evaluate import Evaluator


def evaluate_model_link_prediction_adatpnet(
    dataset_name: str,
    model: TPNet,
    memory_head: nn.Module,
    selector: AdaTPNetSelector,
    dtype: str,
    eval_metric_name: str,
    neighbor_sampler: NeighborSampler,
    evaluate_idx_data_loader: DataLoader,
    evaluate_neg_edge_sampler: NegativeEdgeSampler,
    evaluate_data: Data,
    evaluator: Evaluator,
    loss_func: nn.Module,
):
    model.set_neighbor_sampler(neighbor_sampler)
    model.eval()
    memory_head.eval()
    selector.eval()

    with torch.no_grad():
        evaluate_losses, evaluate_metrics = [], []
        evaluate_idx_data_loader_tqdm = tqdm(evaluate_idx_data_loader, ncols=120)
        for batch_idx, evaluate_data_indices in enumerate(evaluate_idx_data_loader_tqdm):
            evaluate_data_indices = evaluate_data_indices.numpy()
            (
                batch_src_node_ids,
                batch_dst_node_ids,
                batch_node_interact_times,
                _batch_edge_ids,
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

            # 1) Memory logits for all pos/neg edges.
            batch_memory_features = model.random_projections.get_pair_wise_feature(
                src_node_ids=batch_src_node_ids,
                dst_node_ids=batch_dst_node_ids,
            )
            batch_neg_memory_features = model.random_projections.get_pair_wise_feature(
                src_node_ids=batch_neg_src_node_ids,
                dst_node_ids=batch_neg_dst_node_ids,
            )
            positive_memory_logits = memory_head(batch_memory_features).squeeze(dim=-1)
            negative_memory_logits = memory_head(batch_neg_memory_features).squeeze(dim=-1)
            memory_logits = torch.cat(
                [
                    positive_memory_logits[:, None],
                    negative_memory_logits.reshape(-1, num_negative_samples_per_node),
                ],
                dim=1,
            )

            # 2) AdaTPNet decides which edges should use embedding branch.
            need_embedding_mask, merged_logits = selector.compute_logits_online(
                memory_logits=memory_logits
            )

            # 3) Only selected edges run TPNet embedding logits.
            if torch.any(need_embedding_mask):
                batch_size = len(batch_src_node_ids)
                neg_src_matrix = batch_neg_src_node_ids.reshape(
                    batch_size, num_negative_samples_per_node
                )
                neg_dst_matrix = batch_neg_dst_node_ids.reshape(
                    batch_size, num_negative_samples_per_node
                )
                neg_ts_matrix = batch_neg_node_interact_times.reshape(
                    batch_size, num_negative_samples_per_node
                )

                # Candidate flatten order must match need_embedding_mask.reshape(-1):
                # [pos_0, neg_0,1..N, pos_1, neg_1,1..N, ...]
                candidate_src = np.concatenate(
                    [batch_src_node_ids[:, None], neg_src_matrix], axis=1
                ).reshape(-1)
                candidate_dst = np.concatenate(
                    [batch_dst_node_ids[:, None], neg_dst_matrix], axis=1
                ).reshape(-1)
                candidate_ts = np.concatenate(
                    [batch_node_interact_times[:, None], neg_ts_matrix], axis=1
                ).reshape(-1)

                flat_mask = need_embedding_mask.reshape(-1).cpu().numpy()
                selected_embedding_logits = model(
                    src_node_ids=candidate_src[flat_mask],
                    dst_node_ids=candidate_dst[flat_mask],
                    node_interact_times=candidate_ts[flat_mask],
                ).squeeze(dim=-1)
                merged_logits = merged_logits.clone().reshape(-1)
                merged_logits[flat_mask] = selected_embedding_logits
                merged_logits = merged_logits.reshape(
                    len(batch_src_node_ids), num_negative_samples_per_node + 1
                )

            # 4) Update TPNet random projections only with positive edges.
            if model.random_projections is not None:
                model.random_projections.update(
                    src_node_ids=batch_src_node_ids,
                    dst_node_ids=batch_dst_node_ids,
                    node_interact_times=batch_node_interact_times,
                )

            positive_logits = merged_logits[:, 0]
            negative_logits = merged_logits[:, 1:].reshape(-1)

            predicts = torch.cat([positive_logits, negative_logits], dim=0)
            labels = torch.cat(
                [torch.ones_like(positive_logits), torch.zeros_like(negative_logits)],
                dim=0,
            )
            loss = loss_func(input=predicts, target=labels)
            evaluate_losses.append(loss.item())

            input_dict = {
                "y_pred_pos": positive_logits,
                "y_pred_neg": negative_logits.reshape(-1, num_negative_samples_per_node),
                "eval_metric": [eval_metric_name],
            }
            evaluate_metrics.append(
                {
                    eval_metric_name: evaluator.eval(input_dict)[eval_metric_name],
                    "ratio": (~need_embedding_mask).float().mean().item(),
                }
            )

            evaluate_idx_data_loader_tqdm.set_description(
                f"evaluate for the {batch_idx + 1}-th batch, evaluate loss: {loss.item()}"
            )

    return evaluate_losses, evaluate_metrics


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    warnings.filterwarnings("ignore")

    args = get_link_prediction_args(is_evaluation=True)
    if not args.use_random_projection:
        raise ValueError("TPNet AdaTPNet evaluation requires --use_random_projection")

    ckpt_prefix = args.prefix
    eval_prefix = f"[eval_AdaTPNet_online]_{ckpt_prefix}"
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

        # Load TPNet embedding checkpoint.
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

        # Load memory-head checkpoint (only head params).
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

        # Load AdaTPNet checkpoint.
        selector_ckpt_path = (
            f"./saved_models/{ckpt_prefix}_link_TPNet_{args.dataset_name}_AdaTPNetSelector_seed{args.seed}.pkl"
        )
        if not os.path.exists(selector_ckpt_path):
            raise FileNotFoundError(f"Missing AdaTPNet checkpoint: {selector_ckpt_path}")
        selector_ckpt = torch.load(selector_ckpt_path, map_location=args.device)
        selector_args = selector_ckpt.get("args", {})
        selector = AdaTPNetSelector(
            hidden_dim=int(selector_args.get("selector_hidden_dim", 128)),
            num_layer=int(selector_args.get("selector_num_layer", 4)),
            not_set_embedding=bool(selector_args.get("not_set_embedding", False)),
        ).to(args.device)
        selector.load_state_dict(selector_ckpt["model"], strict=True)

        loss_func = nn.BCEWithLogitsLoss()
        wandb_logger = WandbLinkLogger("eval_run", args, "", logger)

        logger.info(
            f"---------get final AdaTPNet-online performance on dataset {args.dataset_name}-------"
        )

        val_losses, val_metrics = evaluate_model_link_prediction_adatpnet(
            dataset_name=args.dataset_name,
            model=model,
            memory_head=memory_head,
            selector=selector,
            dtype="val",
            eval_metric_name=eval_metric_name,
            neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=val_idx_data_loader,
            evaluate_neg_edge_sampler=eval_neg_edge_sampler,
            evaluate_data=val_data,
            evaluator=evaluator,
            loss_func=loss_func,
        )

        test_losses, test_metrics = evaluate_model_link_prediction_adatpnet(
            dataset_name=args.dataset_name,
            model=model,
            memory_head=memory_head,
            selector=selector,
            dtype="test",
            eval_metric_name=eval_metric_name,
            neighbor_sampler=full_neighbor_sampler,
            evaluate_idx_data_loader=test_idx_data_loader,
            evaluate_neg_edge_sampler=eval_neg_edge_sampler,
            evaluate_data=test_data,
            evaluator=evaluator,
            loss_func=loss_func,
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
        logger.info(f"-----------AdaTPNet-online metrics over {args.num_runs} runs-----------")
        wandb_logger = WandbLinkLogger("eval_summary", args, "", logger)
        wandb_logger.log_final(
            raw_val_metrics=val_metric_all_runs,
            raw_test_metrics=test_metric_all_runs,
            tot_run=args.num_runs,
        )

    sys.exit()
