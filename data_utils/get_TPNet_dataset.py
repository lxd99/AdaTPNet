import argparse
import os
import warnings
import sys
from pathlib import Path

TPNET_PATH = (Path(__file__).resolve().parent.parent / "baselines" / "TPNet").resolve()
if str(TPNET_PATH) not in sys.path:
    sys.path.append(str(TPNET_PATH))


import numpy as np
import torch
from tqdm import tqdm

from baselines.DyGLib.utils.DataLoader import (
    get_idx_data_loader,
    get_link_prediction_data,
)
from baselines.TPNet.models.TPNet import RandomProjectionModule, TPNet
from baselines.TPNet.models.modules import MemoryFeaturePredictor
from baselines.TPNet.utils.graph_sampler import get_neighbor_sampler, NegativeEdgeSampler
from data_utils.get_dataset import OnlineDualLogitWriter, load_dataset_config
from shared_utils.EarlyStopping import EarlyStopping
from shared_utils.utils import get_logger, set_random_seed, set_thread


def load_args():
    parser = argparse.ArgumentParser("Build TPNet dual-logit dataset for AdaTPNet")
    parser.add_argument("--prefix", type=str, default="std")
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
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output_dim", type=int, default=172)
    parser.add_argument("--num_neighbors", type=int, default=20)
    parser.add_argument(
        "--sample_neighbor_strategy",
        type=str,
        default="recent",
        choices=["uniform", "recent", "time_interval_aware"],
    )
    parser.add_argument("--time_scaling_factor", type=float, default=1e-6)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--time_feat_dim", type=int, default=100)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--train_neg_num", type=int, default=1)
    parser.add_argument(
        "--train_negative_sample_strategy",
        type=str,
        default="new_random",
        choices=["random", "historical", "inductive", "new_random"],
    )
    parser.add_argument("--use_random_projection", action="store_true")
    parser.add_argument("--rp_num_layer", type=int, default=2)
    parser.add_argument("--rp_time_decay_weight", type=float, default=1e-6)
    parser.add_argument("--rp_dim_factor", type=int, default=10)
    parser.add_argument("--encode_not_rp", action="store_true")
    parser.add_argument("--decode_not_rp", action="store_true")
    parser.add_argument("--rp_not_scale", action="store_true")
    parser.add_argument("--not_encode", action="store_true")
    parser.add_argument("--enforce_dim", type=int, default=-1)
    parser.add_argument("--rp_use_matrix", action="store_true")
    parser.add_argument("--not_embedding", action="store_true")
    parser.add_argument("--ckpt_seed", type=int, default=0)
    parser.add_argument("--last_train", action="store_true")
    parser.add_argument(
        "--load_model_name",
        type=str,
        default="TPNet",
        choices=["TPNet"],
    )
    parser.add_argument("--load_best_configs", action="store_true", default=False)
    parser.add_argument(
        "--memory_head_prefix",
        type=str,
        default=None,
        help="prefix of the [memory_head] checkpoint (defaults to --prefix)",
    )
    parser.add_argument(
        "--memory_only",
        action="store_true",
        help="skip the embedding forward and write only <split>_memory_logit_<memory_tag>.npy, "
        "row-aligned with the existing embedding logits",
    )
    parser.add_argument("--memory_tag", type=str, default=None)

    args = parser.parse_args()
    if args.memory_head_prefix is None:
        args.memory_head_prefix = args.prefix
    if args.memory_only and not args.memory_tag:
        parser.error("--memory_only requires --memory_tag")
    args.device = (
        f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    )

    if args.load_best_configs:
        args.use_random_projection = True
        args.rp_num_layer = 2
        args.rp_time_decay_weight = (
            0.0000001 if args.dataset_name == "tgbl-review" else 0.000001
        )

    dataset_config = load_dataset_config(args.dataset_name)
    args.train_ratio = dataset_config["train_ratio"]
    args.eval_ratio = dataset_config["val_test_ratio"]
    args.neg_edge_num_per_sample = dataset_config["neg_edge_num"]

    return args


def load_memory_head(args, memory_feature_dim):
    ckpt_path = (
        f"./saved_models/[memory_head]_{args.memory_head_prefix}_link_"
        f"{args.dataset_name}_{args.load_model_name}_seed{args.seed}.pkl"
    )
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Missing memory-head checkpoint: {ckpt_path}. "
            "Memory-head training is removed from main flow; provide checkpoint first."
        )

    ckpt_obj = torch.load(ckpt_path, map_location=args.device)
    state_dict = ckpt_obj.get("model", ckpt_obj)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Invalid checkpoint format: {ckpt_path}")

    head_state_dict = {k[2:]: v for k, v in state_dict.items() if k.startswith("1.")}
    if not head_state_dict:
        raise ValueError(
            f"Cannot find memory_head parameters (expected '1.*') in {ckpt_path}"
        )

    memory_head = MemoryFeaturePredictor(
        memory_feature_dim=memory_feature_dim,
        output_dim=args.output_dim,
    ).to(args.device)
    memory_head.load_state_dict(head_state_dict, strict=True)
    memory_head.eval()
    for param in memory_head.parameters():
        param.requires_grad = False
    return memory_head


def build_candidate_arrays(batch_pos_src, batch_pos_dst, batch_pos_time, batch_neg_dst):
    target_shape = (len(batch_pos_src), batch_neg_dst.shape[1] + 1)
    batch_dst = np.concatenate((batch_pos_dst[:, None], batch_neg_dst), axis=1).reshape(-1)
    batch_src = np.broadcast_to(batch_pos_src[:, None], shape=target_shape).reshape(-1)
    batch_time = np.broadcast_to(batch_pos_time[:, None], shape=target_shape).reshape(-1)
    return batch_src, batch_dst, batch_time, target_shape[1]


def compute_dual_logits(
    model,
    random_projections,
    memory_head,
    src_ids,
    dst_ids,
    times,
    num_candidates,
    memory_only=False,
):
    embedding_logits = None
    if not memory_only:
        embedding_logits = model(
            src_node_ids=src_ids,
            dst_node_ids=dst_ids,
            node_interact_times=times,
        ).squeeze(dim=-1)
        embedding_logits = embedding_logits.reshape(-1, num_candidates)

    pair_features = random_projections.get_pair_wise_feature(
        src_node_ids=src_ids,
        dst_node_ids=dst_ids,
    )
    memory_logits = memory_head(pair_features).squeeze(dim=-1)
    memory_logits = memory_logits.reshape(-1, num_candidates)
    return memory_logits, embedding_logits


def to_numpy(logits, mask=None):
    if logits is None:
        return None
    if mask is not None:
        logits = logits[mask]
    return logits.detach().cpu().numpy()


def compute_memory_split_dual_logits(
    args,
    random_projections,
    model,
    memory_head,
    batch_pos_src,
    batch_pos_dst,
    batch_pos_time,
    batch_neg_dst,
):
    use_chunked_compute = (
        args.dataset_name in ["tgbl-wiki", "tgbl-review"] and args.train_neg_num > 1
    )
    if not use_chunked_compute:
        batch_src, batch_dst, batch_time, num_candidates = build_candidate_arrays(
            batch_pos_src,
            batch_pos_dst,
            batch_pos_time,
            batch_neg_dst,
        )
        return compute_dual_logits(
            model,
            random_projections,
            memory_head,
            batch_src,
            batch_dst,
            batch_time,
            num_candidates,
            memory_only=args.memory_only,
        )

    pos_chunk_size = 20
    all_memory_logits = []
    all_embedding_logits = []

    with torch.no_grad():
        for pos_left in range(0, len(batch_pos_src), pos_chunk_size):
            pos_right = min(len(batch_pos_src), pos_left + pos_chunk_size)
            pos_src_chunk = batch_pos_src[pos_left:pos_right]
            pos_dst_chunk = batch_pos_dst[pos_left:pos_right]
            pos_time_chunk = batch_pos_time[pos_left:pos_right]
            neg_dst_chunk = batch_neg_dst[pos_left:pos_right]

            batch_src, batch_dst, batch_time, num_candidates = build_candidate_arrays(
                pos_src_chunk,
                pos_dst_chunk,
                pos_time_chunk,
                neg_dst_chunk,
            )
            memory_logits, embedding_logits = compute_dual_logits(
                model,
                random_projections,
                memory_head,
                batch_src,
                batch_dst,
                batch_time,
                num_candidates,
                memory_only=args.memory_only,
            )
            all_memory_logits.append(memory_logits)
            all_embedding_logits.append(embedding_logits)

    if args.memory_only:
        return torch.cat(all_memory_logits, dim=0), None
    return torch.cat(all_memory_logits, dim=0), torch.cat(all_embedding_logits, dim=0)


def extract_memory_split(
    args,
    train_data,
    train_idx_data_loader,
    train_neg_edge_sampler,
    random_projections,
    model,
    memory_head,
    save_dir,
):
    random_edge_selector = torch.Generator()
    random_edge_selector.manual_seed(0)
    threshold_batch_id = int(len(train_idx_data_loader) * (1 - 0.15 / 0.70))

    writer = OnlineDualLogitWriter(
        max_sample_num=max(1, int(len(train_data.src_node_ids) * 0.3)),
        num_edge_per_sample=args.train_neg_num + 1,
        save_dir=save_dir,
        file_prefix=f"{args.load_model_name}_seed{args.seed}_memory_ratio{args.train_ratio}",
        memory_tag=args.memory_tag,
        write_embedding=not args.memory_only,
    )

    for batch_idx, train_data_indices in enumerate(tqdm(train_idx_data_loader, ncols=120)):
        train_data_indices = train_data_indices.numpy()
        batch_pos_src = train_data.src_node_ids[train_data_indices]
        batch_pos_dst = train_data.dst_node_ids[train_data_indices]
        batch_pos_time = train_data.node_interact_times[train_data_indices]

        if batch_idx >= threshold_batch_id:
            _, batch_neg_dst = train_neg_edge_sampler.sample(
                size=len(batch_pos_src) * args.train_neg_num,
                batch_src_node_ids=batch_pos_src,
                batch_dst_node_ids=batch_pos_dst,
                current_batch_start_time=batch_pos_time[0],
                current_batch_end_time=batch_pos_time[-1],
            )
            batch_neg_dst = batch_neg_dst.reshape(len(batch_pos_dst), args.train_neg_num)
            with torch.no_grad():
                memory_logits, embedding_logits = compute_memory_split_dual_logits(
                    args=args,
                    random_projections=random_projections,
                    model=model,
                    memory_head=memory_head,
                    batch_pos_src=batch_pos_src,
                    batch_pos_dst=batch_pos_dst,
                    batch_pos_time=batch_pos_time,
                    batch_neg_dst=batch_neg_dst,
                )

            mask = (
                torch.randint(
                    low=0,
                    high=100,
                    size=(len(batch_pos_src),),
                    generator=random_edge_selector,
                )
                < args.train_ratio
            )
            if torch.sum(mask) > 0:
                writer.batch_write(
                    batch_memory_logits=to_numpy(memory_logits, mask),
                    batch_embedding_logits=to_numpy(embedding_logits, mask),
                )

        random_projections.update(
            src_node_ids=batch_pos_src,
            dst_node_ids=batch_pos_dst,
            node_interact_times=batch_pos_time,
        )

    writer.save()


def extract_eval_split(
    args,
    split_mode,
    split_data,
    split_idx_data_loader,
    eval_neg_edge_sampler,
    neg_edge_num_per_sample,
    random_projections,
    model,
    memory_head,
    save_dir,
):
    random_edge_selector = torch.Generator()
    random_edge_selector.manual_seed(0)

    small_writer = OnlineDualLogitWriter(
        max_sample_num=len(split_data.src_node_ids),
        num_edge_per_sample=neg_edge_num_per_sample + 1,
        save_dir=save_dir,
        file_prefix=f"{args.load_model_name}_seed{args.seed}_{split_mode}_ratio{args.eval_ratio}",
        memory_tag=args.memory_tag,
        write_embedding=not args.memory_only,
    )
    full_writer = OnlineDualLogitWriter(
        max_sample_num=len(split_data.src_node_ids),
        num_edge_per_sample=neg_edge_num_per_sample + 1,
        save_dir=save_dir,
        file_prefix=f"{args.load_model_name}_seed{args.seed}_{split_mode}_ratio100",
        memory_tag=args.memory_tag,
        write_embedding=not args.memory_only,
    )

    for split_data_indices in tqdm(split_idx_data_loader, ncols=120):
        split_data_indices = split_data_indices.numpy()
        batch_pos_src = split_data.src_node_ids[split_data_indices]
        batch_pos_dst = split_data.dst_node_ids[split_data_indices]
        batch_pos_time = split_data.node_interact_times[split_data_indices]

        batch_neg_dst = eval_neg_edge_sampler.query_batch(
            pos_src=batch_pos_src - 1,
            pos_dst=batch_pos_dst - 1,
            pos_timestamp=batch_pos_time,
            split_mode=split_mode,
        )
        if args.dataset_name == "tgbl-wiki":
            batch_neg_dst = [x if len(x) == 999 else x + [-1] for x in batch_neg_dst]
        batch_neg_dst = np.array(batch_neg_dst, dtype=batch_pos_src.dtype) + 1

        batch_src, batch_dst, batch_time, num_candidates = build_candidate_arrays(
            batch_pos_src,
            batch_pos_dst,
            batch_pos_time,
            batch_neg_dst,
        )

        with torch.no_grad():
            memory_logits, embedding_logits = compute_dual_logits(
                model,
                random_projections,
                memory_head,
                batch_src,
                batch_dst,
                batch_time,
                num_candidates,
                memory_only=args.memory_only,
            )

        mask = (
            torch.randint(
                low=0,
                high=100,
                size=(len(batch_pos_src),),
                generator=random_edge_selector,
            )
            < args.eval_ratio
        )
        if torch.sum(mask) > 0:
            small_writer.batch_write(
                batch_memory_logits=to_numpy(memory_logits, mask),
                batch_embedding_logits=to_numpy(embedding_logits, mask),
            )

        full_writer.batch_write(
            batch_memory_logits=to_numpy(memory_logits),
            batch_embedding_logits=to_numpy(embedding_logits),
        )

        random_projections.update(
            src_node_ids=batch_pos_src,
            dst_node_ids=batch_pos_dst,
            node_interact_times=batch_pos_time,
        )

    small_writer.save()
    full_writer.save()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.chdir(str(Path(__file__).resolve().parent.parent))

    args = load_args()


    logger = get_logger(
        prefix=(
            f"[data]_{args.prefix}_{args.memory_tag}_seed{args.ckpt_seed}"
            if args.memory_tag
            else f"[data]_{args.prefix}"
        ),
        dataset_name=args.dataset_name,
        model_name=args.load_model_name,
    )

    import builtins

    _original_input = builtins.input
    builtins.input = lambda *args, **kwargs: "y"
    try:
        (
            node_raw_features,
            edge_raw_features,
            full_data,
            train_data,
            val_data,
            test_data,
            eval_neg_edge_sampler,
            _,
        ) = get_link_prediction_data(dataset_name=args.dataset_name, logger=logger)
    finally:
        builtins.input = _original_input

    full_neighbor_sampler = get_neighbor_sampler(
        data=full_data,
        sample_neighbor_strategy=args.sample_neighbor_strategy,
        time_scaling_factor=args.time_scaling_factor,
        seed=1,
    )

    train_idx_data_loader = get_idx_data_loader(
        indices_list=list(range(len(train_data.src_node_ids))),
        batch_size=args.batch_size,
        shuffle=False,
    )
    eval_batch_size = 20 if args.dataset_name == "tgbl-wiki" else args.batch_size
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

    neg_edge_num_per_sample = args.neg_edge_num_per_sample
    args.train_negative_sample_strategy = "new_random"
    args.train_neg_num = min(
        neg_edge_num_per_sample,
        len(set(train_data.dst_node_ids)) - 1,
    )

    save_dir = f"dataset/{args.dataset_name}"
    for run in range(args.ckpt_seed, args.ckpt_seed + 1):
        set_random_seed(seed=run, deterministic_alg=True)
        set_thread(3)
        args.seed = run

        logger.info(f"********** Run {run + 1} starts. **********")
        logger.info(f"configuration is {args}")

        train_neg_edge_sampler = NegativeEdgeSampler(
            src_node_ids=train_data.src_node_ids,
            dst_node_ids=train_data.dst_node_ids,
            interact_times=train_data.node_interact_times,
            last_observed_time=train_data.node_interact_times[0],
            negative_sample_strategy=args.train_negative_sample_strategy,
            seed=0,
        )

        if not args.use_random_projection:
            raise ValueError("TPNet extractor requires random projection features")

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

        load_model_path = (
            f"./saved_models/{args.prefix}_link_{args.dataset_name}_"
            f"{args.load_model_name}_seed{args.seed}.pkl"
        )
        if not os.path.exists(load_model_path):
            raise FileNotFoundError(f"Missing TPNet checkpoint: {load_model_path}")
        early_stopping = EarlyStopping(
            patience=0,
            save_model_path=load_model_path,
            logger=logger,
            model_name=args.load_model_name,
        )
        early_stopping.load_checkpoint(model, map_location="cpu")

        model = model.to(args.device)
        model.eval()
        random_projections.reset_random_projections(reset_zero=False)

        memory_head = load_memory_head(
            args=args,
            memory_feature_dim=random_projections.pair_wise_feature_dim,
        )

        extract_memory_split(
            args=args,
            train_data=train_data,
            train_idx_data_loader=train_idx_data_loader,
            train_neg_edge_sampler=train_neg_edge_sampler,
            random_projections=random_projections,
            model=model,
            memory_head=memory_head,
            save_dir=save_dir,
        )

        extract_eval_split(
            args=args,
            split_mode="val",
            split_data=val_data,
            split_idx_data_loader=val_idx_data_loader,
            eval_neg_edge_sampler=eval_neg_edge_sampler,
            neg_edge_num_per_sample=neg_edge_num_per_sample,
            random_projections=random_projections,
            model=model,
            memory_head=memory_head,
            save_dir=save_dir,
        )

        extract_eval_split(
            args=args,
            split_mode="test",
            split_data=test_data,
            split_idx_data_loader=test_idx_data_loader,
            eval_neg_edge_sampler=eval_neg_edge_sampler,
            neg_edge_num_per_sample=neg_edge_num_per_sample,
            random_projections=random_projections,
            model=model,
            memory_head=memory_head,
            save_dir=save_dir,
        )
