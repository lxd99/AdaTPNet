"""Test-split inference time of TNCN with randomly initialized parameters.

The timed region is the official TNCN test loop (train_TNCN.test) against the TGB negatives, with the
dataset-specific batch size and batch-inference setting of --load_best_config. The inference cost does not
depend on the parameter values. Before timing, the positive training and validation edges are replayed
through update_state, so the memory and the last-neighbor table reach the test split in the same state as
in the standard evaluation.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import torch
from torch_geometric.loader import TemporalDataLoader

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from modules.TNCN import TNCN
from shared_utils.runtime_lock import runtime_load_lock
from shared_utils.utils import get_logger, set_random_seed, set_thread
from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
from tgb.linkproppred.evaluate import Evaluator
from train_TNCN import get_args, test


@torch.no_grad()
def replay_positive_edges(model, loader):
    for batch in loader:
        model.update_state(
            src_node_ids=batch.src,
            dst_node_ids=batch.dst,
            node_interact_times=batch.t,
            edge_features=batch.msg,
        )


class LimitedLoader:
    def __init__(self, loader, limit):
        self.loader, self.limit = loader, limit

    def __iter__(self):
        for batch_idx, batch in enumerate(self.loader):
            if batch_idx >= self.limit:
                break
            yield batch

    def __len__(self):
        return min(self.limit, len(self.loader))


if __name__ == "__main__":
    os.chdir(str(Path(__file__).resolve().parent.parent.parent))
    warnings.filterwarnings("ignore")

    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument("--output_dir", type=str, default="results/runtime_baselines")
    extra_parser.add_argument("--tag", type=str, default="tncn")
    extra_parser.add_argument("--run_ids", type=int, nargs="+", default=[0, 1, 2])
    extra_parser.add_argument("--smoke", type=int, default=0, help="time only this many test batches and skip saving")
    extra_args, remaining = extra_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    args, _ = get_args()

    logger = get_logger(prefix=f"[runtime]_{extra_args.tag}", dataset_name=args.dataset_name, model_name="TNCN")
    device = f"cuda:{args.gpu}"

    with runtime_load_lock():
        dataset = PyGLinkPropPredDataset(name=args.dataset_name, root="datasets")
        data = dataset.get_TemporalData().to(device)
        metric = dataset.eval_metric
        train_data = data[dataset.train_mask]
        val_data = data[dataset.val_mask]
        test_data = data[dataset.test_mask]
        dataset.load_val_ns()
        dataset.load_test_ns()
    # The replayed batch size changes only the memory values, not the last-neighbor table or the test cost.
    train_loader = TemporalDataLoader(train_data, batch_size=10 * args.bs)
    val_loader = TemporalDataLoader(val_data, batch_size=args.bs)
    test_loader = TemporalDataLoader(test_data, batch_size=args.bs)
    if extra_args.smoke:
        test_loader = LimitedLoader(test_loader, extra_args.smoke)
    evaluator = Evaluator(name=args.dataset_name)
    os.makedirs(extra_args.output_dir, exist_ok=True)

    for run in extra_args.run_ids:
        set_random_seed(run)
        set_thread(3)

        model = TNCN(
            data=data,
            memory_dim=args.mem_dim,
            time_dim=args.time_dim,
            embedding_dim=args.emb_dim,
            hidden_channels=256,
            neighbor_sampler_type=args.nei_sampler,
            num_neighbors=args.num_neighbors,
            message_function_type=args.msg_func,
            aggregator_function_type=args.agg_func,
            embedding_function_type=args.emb_func,
            ncn_mode=args.NCN_mode,
            hop_num=args.hop_num,
            t_enc_grad=args.dataset_name != "tgbl-review",
            cn_time_decay=False,
            device=device,
        ).to(device)
        model.reset_state()
        model.eval()

        replay_start = time.time()
        if not extra_args.smoke:
            replay_positive_edges(model, train_loader)
        replay_positive_edges(model, val_loader)
        replay_minutes = (time.time() - replay_start) / 60

        torch.cuda.synchronize(device=device)
        start = time.time()
        with torch.no_grad():
            _, test_metrics = test(
                dataset_name=args.dataset_name,
                model=model,
                loader=test_loader,
                neg_sampler=dataset.negative_sampler,
                split_mode="test",
                evaluator=evaluator,
                metric=metric,
                device=device,
                batch_inference=args.batch_inference,
            )
        torch.cuda.synchronize(device=device)
        elapsed = time.time() - start

        result = {
            "tag": extra_args.tag,
            "model": "TNCN",
            "dataset": args.dataset_name,
            "seed": run,
            "random_init": True,
            "batch_size": args.bs,
            "batch_inference": bool(args.batch_inference),
            "test_minutes": elapsed / 60,
            "replay_minutes": replay_minutes,
            "test_queries": len(test_metrics),
            "loadavg_1min_at_end": os.getloadavg()[0],
        }
        logger.info(f"runtime result: {result}")
        if not extra_args.smoke:
            json.dump(
                result,
                open(f"{extra_args.output_dir}/{extra_args.tag}_{args.dataset_name}_seed{run}.json", "w"),
                indent=2,
            )
