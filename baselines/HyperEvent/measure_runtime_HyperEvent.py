"""Test-split inference time of HyperEvent with randomly initialized parameters.

model.py, utils_data_tgb.py, and config_tgb.yaml are the official implementation
(github.com/jianjianGJ/HyperEvent, commit 148fca7, Apache-2.0). The adjacency-table snapshots at the start of
each test segment are precomputed by the official routine and cached, which corresponds to the state that
HyperEvent maintains before the test split. The timed region is the official test loop over the segments
against the TGB negatives, followed by the MRR computation. The inference cost does not depend on the
parameter values.
"""

import argparse
import json
import os
import sys
import time
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

HYPEREVENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HYPEREVENT_DIR))
sys.path.append(str(HYPEREVENT_DIR.parent.parent))
from model import SequenceClassifier
from shared_utils.runtime_lock import runtime_load_lock
from shared_utils.utils import get_logger, set_thread
from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
from tgb.linkproppred.evaluate import Evaluator
from utils_data_tgb import get_batch, get_segment, get_x_y, load_ns_eval


def load_hyperparameters(dataset_name):
    config = yaml.safe_load(open(HYPEREVENT_DIR / "config_tgb.yaml"))
    params = deepcopy(config["default"])
    params.update(config.get(dataset_name, {}) or {})
    return params


if __name__ == "__main__":
    os.chdir(str(HYPEREVENT_DIR.parent.parent))
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="results/runtime_baselines")
    parser.add_argument("--tag", type=str, default="hyperevent")
    parser.add_argument("--run_ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--smoke", type=int, default=0, help="time only this many test steps and skip saving")
    args = parser.parse_args()

    logger = get_logger(prefix=f"[runtime]_{args.tag}", dataset_name=args.dataset_name, model_name="HyperEvent")
    device = torch.device(f"cuda:{args.gpu}")
    params = load_hyperparameters(args.dataset_name)
    logger.info(f"HyperEvent parameters: {params}")

    with runtime_load_lock():
        dataset = PyGLinkPropPredDataset(root="datasets", name=args.dataset_name)
        src_seg_cpu, dst_seg_cpu, ts_seg_cpu, adjtable_seg_cpu = get_segment(
            dataset, "test",
            params["num_segment_train"], params["num_segment_val"], params["num_segment_test"], params["num_neighbor"],
            path=str(HYPEREVENT_DIR / "adjtables"),
        )
        dataset.load_test_ns()
    evaluator = Evaluator(name=args.dataset_name)
    os.makedirs(args.output_dir, exist_ok=True)

    for run in args.run_ids:
        torch.manual_seed(run)
        set_thread(3)
        model = SequenceClassifier(
            input_dim=12 if params["big_hood"] else 4,
            d_model=params["d_model"],
            nhead=params["nhead"],
            num_layers=params["num_layers"],
            dim_feedforward=params["dim_feedforward"],
            dropout=params["dropout"],
        ).to(device)
        model.eval()
        criterion = nn.BCELoss()
        src_seg, dst_seg, ts_seg, adjtable_seg = (
            src_seg_cpu.to(device), dst_seg_cpu.to(device), ts_seg_cpu.to(device), adjtable_seg_cpu.to(device)
        )
        num_steps = src_seg.size(1) if not args.smoke else min(args.smoke, src_seg.size(1))

        torch.cuda.synchronize(device=device)
        start = time.time()
        outputs_all = []
        with torch.no_grad():
            for i in range(num_steps):
                src_i, dst_i, ts_i = get_batch(src_seg, dst_seg, ts_seg, i)
                query_pos_first = torch.hstack([dst_i, load_ns_eval(dataset, "test", src_i, dst_i, ts_i)])
                x, y = get_x_y(adjtable_seg, src_i, dst_i, query_pos_first, params["num_latest"], params["big_hood"])
                outputs = model(x)
                criterion(outputs, y).item()
                outputs_all.append(outputs.view(-1, query_pos_first.size(1)).cpu())
        outputs_all = np.vstack(outputs_all)
        test_mrr = evaluator.eval(
            {"y_pred_pos": outputs_all[:, 0], "y_pred_neg": outputs_all[:, 1:], "eval_metric": ["mrr"]}
        )["mrr"]
        torch.cuda.synchronize(device=device)
        elapsed = time.time() - start

        result = {
            "tag": args.tag,
            "model": "HyperEvent",
            "dataset": args.dataset_name,
            "seed": run,
            "random_init": True,
            "num_segment_test": params["num_segment_test"],
            "num_neighbor": params["num_neighbor"],
            "test_minutes": elapsed / 60,
            "test_queries": int(outputs_all.shape[0]),
            "loadavg_1min_at_end": os.getloadavg()[0],
        }
        logger.info(f"runtime result: {result}")
        if not args.smoke:
            json.dump(
                result,
                open(f"{args.output_dir}/{args.tag}_{args.dataset_name}_seed{run}.json", "w"),
                indent=2,
            )
