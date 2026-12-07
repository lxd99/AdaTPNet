"""Test-split inference time of CTAN with randomly initialized parameters.

The model code under models/ is the official implementation (github.com/gravins/non-dissipative-propagation-CTDGs,
commit 7e0daef, BSD-3-Clause). The evaluation loop is the "train" and "test" branches of train_link.tgb_test,
copied here because train_link.py depends on ray and wandb. As in the official TGB pipeline, the memory and the
last-neighbor loader are reset, the training and validation splits are replayed without timing, and then the
test split is evaluated against the TGB negatives. The timed region is the test split only. The inference cost
does not depend on the parameter values or on the delta-t normalization constants.

Configuration: embedding/memory/time dimension 256, sampler size 32, batch size 200, and num_iters = 1, the
smallest number of CTAN iterations in the official TGB grid for every dataset.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import TemporalData
from torch_geometric.loader import TemporalDataLoader
from torch_geometric.nn.models.tgn import LastNeighborLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from models import CTAN_tgb
from shared_utils.runtime_lock import runtime_load_lock
from shared_utils.utils import get_logger, set_random_seed, set_thread
from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
from tgb.linkproppred.evaluate import Evaluator


@torch.no_grad()
def replay_split(data, model, loader, neighbor_loader, helper, device):
    """The "train" branch of train_link.tgb_test: one random negative per positive edge, then a state update."""
    model.eval()
    min_dst_idx, max_dst_idx = int(data.dst.min()), int(data.dst.max())
    for batch in loader:
        batch = batch.to(device)
        pos_src, pos_dst, pos_t, pos_msg = batch.src, batch.dst, batch.t, batch.msg
        neg_dst = torch.randint(min_dst_idx, max_dst_idx + 1, (pos_src.size(0),), dtype=torch.long, device=device)
        original_n_id = torch.cat([pos_src, pos_dst, neg_dst]).unique()
        batch.n_neg = len(neg_dst)
        batch.src = torch.cat([pos_src, pos_src], -1).to(device)
        batch.dst = torch.cat([pos_dst, neg_dst], -1).to(device)
        n_id = original_n_id
        edge_index = torch.empty(size=(2, 0)).long()
        e_id = neighbor_loader.e_id[n_id]
        for _ in range(model.num_gnn_layers):
            n_id, edge_index, e_id = neighbor_loader(n_id)
        helper[n_id] = torch.arange(n_id.size(0), device=device)
        _, _, src_emb, pos_dst_emb = model(
            batch=batch, n_id=n_id, msg=data.msg[e_id].to(device),
            t=data.t[e_id].to(device), edge_index=edge_index, id_mapper=helper,
        )
        model.update(pos_src, pos_dst, pos_t, pos_msg, src_emb, pos_dst_emb)
        neighbor_loader.insert(pos_src, pos_dst)


@torch.no_grad()
def evaluate_test(data, model, loader, neg_sampler, neighbor_loader, helper, evaluator, metric, device, max_batches=0):
    """The "test" branch of train_link.tgb_test."""
    model.eval()
    perf_list = []
    for batch_idx, batch in enumerate(tqdm(loader, ncols=120)):
        if max_batches and batch_idx >= max_batches:
            break
        batch = batch.to(device)
        pos_src, pos_dst, pos_t, pos_msg = batch.src, batch.dst, batch.t, batch.msg
        neg_batch_list = neg_sampler.query_batch(pos_src, pos_dst, pos_t, split_mode="test")
        src_embs, pos_dst_embs = [], []
        for idx, neg_dst in enumerate(neg_batch_list):
            src = torch.full((1 + len(neg_dst),), pos_src[idx], device=device)
            neg_dst = torch.tensor(neg_dst, dtype=torch.long, device=device)
            original_n_id = torch.cat([src, pos_dst, neg_dst]).unique()
            n_id = original_n_id
            edge_index = torch.empty(size=(2, 0)).long()
            e_id = neighbor_loader.e_id[n_id]
            for _ in range(model.num_gnn_layers):
                n_id, edge_index, e_id = neighbor_loader(n_id)
            helper[n_id] = torch.arange(n_id.size(0), device=device)
            neg_src = torch.full((len(neg_dst),), pos_src[idx], device=device)
            _batch = TemporalData(
                src=torch.cat([pos_src[idx].view(1), neg_src], -1),
                dst=torch.cat([pos_dst[idx].view(1), neg_dst], -1),
                x=batch.x,
                n_neg=len(neg_dst),
            )
            pos_out, neg_out, src_emb, pos_dst_emb = model(
                batch=_batch, n_id=n_id, msg=data.msg[e_id].to(device),
                t=data.t[e_id].to(device), edge_index=edge_index, id_mapper=helper,
            )
            input_dict = {
                "y_pred_pos": np.array(pos_out.squeeze(dim=-1).cpu()),
                "y_pred_neg": np.array(neg_out.squeeze(dim=-1).cpu()),
                "eval_metric": [metric],
            }
            perf_list.append(evaluator.eval(input_dict)[metric])
            src_embs.append(src_emb)
            pos_dst_embs.append(pos_dst_emb)
        src_emb = torch.cat(src_embs, 0)
        pos_dst_emb = torch.cat(pos_dst_embs, 0)
        model.update(pos_src, pos_dst, pos_t, pos_msg, src_emb, pos_dst_emb)
        neighbor_loader.insert(pos_src, pos_dst)
    return perf_list


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--sampler_size", type=int, default=32)
    parser.add_argument("--num_iters", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="results/runtime_baselines")
    parser.add_argument("--tag", type=str, default="ctan")
    parser.add_argument("--run_ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--smoke", type=int, default=0, help="time only this many test batches and skip saving")
    args = parser.parse_args()

    logger = get_logger(prefix=f"[runtime]_{args.tag}", dataset_name=args.dataset_name, model_name="CTAN")
    device = torch.device(f"cuda:{args.gpu}")

    with runtime_load_lock():
        dataset = PyGLinkPropPredDataset(name=args.dataset_name, root="datasets")
        data = dataset.get_TemporalData()
        num_nodes, edge_dim, init_time = data.num_nodes, data.msg.shape[-1], data.t[0]
        data = data.to(device)
        data.x = torch.ones((data.num_nodes, 1), dtype=torch.float32)
        metric = dataset.eval_metric
        train_loader = TemporalDataLoader(data[dataset.train_mask], batch_size=args.batch)
        val_loader = TemporalDataLoader(data[dataset.val_mask], batch_size=args.batch)
        test_loader = TemporalDataLoader(data[dataset.test_mask], batch_size=args.batch)
        dataset.load_val_ns()
        dataset.load_test_ns()
    evaluator = Evaluator(name=args.dataset_name)
    os.makedirs(args.output_dir, exist_ok=True)

    for run in args.run_ids:
        set_random_seed(run)
        set_thread(3)
        neighbor_loader = LastNeighborLoader(data.num_nodes, size=args.sampler_size, device=device)
        helper = torch.empty(data.num_nodes, dtype=torch.long, device=device)
        model = CTAN_tgb(
            num_nodes=num_nodes,
            edge_dim=edge_dim,
            node_dim=1,
            time_dim=args.embedding_dim,
            memory_dim=args.embedding_dim,
            gnn_act="tanh",
            num_iters=args.num_iters,
            epsilon=1.0,
            gamma=0.1,
            readout_hidden=args.embedding_dim,
            readout_out=1,
            mean_delta_t=0.0,
            std_delta_t=1.0,
            init_time=init_time,
            final_act=None,
            layernorm=False,
        ).to(device)

        model.reset_memory()
        neighbor_loader.reset_state()
        replay_start = time.time()
        if not args.smoke:
            replay_split(data, model, train_loader, neighbor_loader, helper, device)
        replay_split(data, model, val_loader, neighbor_loader, helper, device)
        replay_minutes = (time.time() - replay_start) / 60

        torch.cuda.synchronize(device=device)
        start = time.time()
        perf_list = evaluate_test(
            data, model, test_loader, dataset.negative_sampler, neighbor_loader, helper,
            evaluator, metric, device, max_batches=args.smoke,
        )
        torch.cuda.synchronize(device=device)
        elapsed = time.time() - start

        result = {
            "tag": args.tag,
            "model": "CTAN",
            "dataset": args.dataset_name,
            "seed": run,
            "random_init": True,
            "batch_size": args.batch,
            "num_iters": args.num_iters,
            "test_minutes": elapsed / 60,
            "replay_minutes": replay_minutes,
            "test_queries": len(perf_list),
            "loadavg_1min_at_end": os.getloadavg()[0],
        }
        logger.info(f"runtime result: {result}")
        if not args.smoke:
            json.dump(
                result,
                open(f"{args.output_dir}/{args.tag}_{args.dataset_name}_seed{run}.json", "w"),
                indent=2,
            )
