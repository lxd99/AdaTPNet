import os
import subprocess
import sys

import numpy as np
import torch
import yaml
from numpy.lib.format import open_memmap


class OnlineFileWirter:
    """Legacy writer: keep for old scripts that still dump memory features."""

    def __init__(
        self,
        max_sample_num,
        num_edge_per_sample,
        memory_dim,
        save_dir,
        file_prefix,
    ):
        self.save_dir = save_dir
        self.file_prefix = file_prefix
        self.max_sample_num = max_sample_num
        self.num_edge_per_sample = num_edge_per_sample
        self.memory_dim = memory_dim
        os.makedirs(self.save_dir, exist_ok=True)
        self.raw_memory_fp_path = f"{self.save_dir}/raw_{self.file_prefix}_memory.npy"
        self.raw_logits_fp_path = f"{self.save_dir}/raw_{self.file_prefix}_logit.npy"
        self.raw_memory_fp = open_memmap(
            self.raw_memory_fp_path,
            mode="w+",
            dtype="float32",
            shape=(max_sample_num, num_edge_per_sample, memory_dim),
        )
        self.raw_logits_fp = open_memmap(
            self.raw_logits_fp_path,
            mode="w+",
            dtype="float32",
            shape=(max_sample_num, num_edge_per_sample),
        )
        self.raw_head = 0

    def batch_write(self, batch_memories, batch_logits):
        batch_size = batch_memories.shape[0]
        self.raw_memory_fp[self.raw_head : self.raw_head + batch_size] = batch_memories
        self.raw_logits_fp[self.raw_head : self.raw_head + batch_size] = batch_logits
        self.raw_head += batch_size
        self.raw_memory_fp.flush()
        self.raw_logits_fp.flush()

    def save(self):
        write_batch = 2048
        memory_fp = open_memmap(
            f"{self.save_dir}/{self.file_prefix}_memory.npy",
            mode="w+",
            dtype="float32",
            shape=(self.raw_head, self.num_edge_per_sample, self.memory_dim),
        )
        logit_fp = open_memmap(
            f"{self.save_dir}/{self.file_prefix}_logit.npy",
            mode="w+",
            dtype="float32",
            shape=(self.raw_head, self.num_edge_per_sample),
        )
        for left in range(0, self.raw_head, write_batch):
            right = min(self.raw_head, left + write_batch)
            memory_fp[left:right] = self.raw_memory_fp[left:right]
            logit_fp[left:right] = self.raw_logits_fp[left:right]
            memory_fp.flush()
            logit_fp.flush()

        if os.path.exists(self.raw_memory_fp_path):
            os.remove(self.raw_memory_fp_path)
        if os.path.exists(self.raw_logits_fp_path):
            os.remove(self.raw_logits_fp_path)


def memory_logit_suffix(memory_tag=None):
    return f"_{memory_tag}" if memory_tag else ""


def logit_source_name(model_name, memory_tag=None):
    """Name used for selector checkpoints, results and threshold caches of one logit source."""
    return f"{model_name}-{memory_tag}" if memory_tag else model_name


class OnlineDualLogitWriter:
    """Write memory-logit and embedding-logit arrays online with memmap.

    With write_embedding=False only `<prefix>_memory_logit_<memory_tag>.npy` is written,
    row-aligned with an existing `<prefix>_embedding_logit.npy`.
    """

    def __init__(
        self,
        max_sample_num,
        num_edge_per_sample,
        save_dir,
        file_prefix,
        memory_tag=None,
        write_embedding=True,
    ):
        self.save_dir = save_dir
        self.file_prefix = file_prefix
        self.max_sample_num = max_sample_num
        self.num_edge_per_sample = num_edge_per_sample
        self.memory_suffix = memory_logit_suffix(memory_tag)
        self.write_embedding = write_embedding
        os.makedirs(self.save_dir, exist_ok=True)

        self.raw_memory_logit_path = (
            f"{self.save_dir}/raw_{self.file_prefix}_memory_logit{self.memory_suffix}.npy"
        )
        self.raw_embedding_logit_path = (
            f"{self.save_dir}/raw_{self.file_prefix}_embedding_logit.npy"
        )

        self.raw_memory_logit = open_memmap(
            self.raw_memory_logit_path,
            mode="w+",
            dtype="float32",
            shape=(max_sample_num, num_edge_per_sample),
        )
        if self.write_embedding:
            self.raw_embedding_logit = open_memmap(
                self.raw_embedding_logit_path,
                mode="w+",
                dtype="float32",
                shape=(max_sample_num, num_edge_per_sample),
            )
        self.raw_head = 0

    def batch_write(self, batch_memory_logits, batch_embedding_logits=None):
        batch_size = batch_memory_logits.shape[0]
        self.raw_memory_logit[self.raw_head : self.raw_head + batch_size] = (
            batch_memory_logits
        )
        if self.write_embedding:
            self.raw_embedding_logit[self.raw_head : self.raw_head + batch_size] = (
                batch_embedding_logits
            )
            self.raw_embedding_logit.flush()
        self.raw_head += batch_size
        self.raw_memory_logit.flush()

    def save(self):
        write_batch = 4096
        memory_logit = open_memmap(
            f"{self.save_dir}/{self.file_prefix}_memory_logit{self.memory_suffix}.npy",
            mode="w+",
            dtype="float32",
            shape=(self.raw_head, self.num_edge_per_sample),
        )
        if self.write_embedding:
            embedding_logit = open_memmap(
                f"{self.save_dir}/{self.file_prefix}_embedding_logit.npy",
                mode="w+",
                dtype="float32",
                shape=(self.raw_head, self.num_edge_per_sample),
            )

        for left in range(0, self.raw_head, write_batch):
            right = min(self.raw_head, left + write_batch)
            memory_logit[left:right] = self.raw_memory_logit[left:right]
            memory_logit.flush()
            if self.write_embedding:
                embedding_logit[left:right] = self.raw_embedding_logit[left:right]
                embedding_logit.flush()

        if os.path.exists(self.raw_memory_logit_path):
            os.remove(self.raw_memory_logit_path)
        if self.write_embedding and os.path.exists(self.raw_embedding_logit_path):
            os.remove(self.raw_embedding_logit_path)


class NumpyMemmapDataLoader:
    def __init__(self, base_path, batch_size, shuffle=False, memory_tag=None):
        self.memory_logits = np.load(
            f"{base_path}_memory_logit{memory_logit_suffix(memory_tag)}.npy", mmap_mode="r"
        )
        self.embedding_logits = np.load(
            f"{base_path}_embedding_logit.npy", mmap_mode="r"
        )
        assert (
            self.memory_logits.shape == self.embedding_logits.shape
        ), "Mismatch between memory and embedding logits"
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        return (len(self.memory_logits) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        batch_indexes = list(range(0, len(self.memory_logits), self.batch_size))
        if self.shuffle:
            np.random.shuffle(batch_indexes)
        for idx in batch_indexes:
            batch_memory_logits = torch.from_numpy(
                self.memory_logits[idx : idx + self.batch_size].copy()
            )
            batch_embedding_logits = torch.from_numpy(
                self.embedding_logits[idx : idx + self.batch_size].copy()
            )
            yield batch_memory_logits, batch_embedding_logits


def load_dataset_config(dataset_name):
    with open("config/dataset.yaml", "r") as f:
        dataset_configs = yaml.safe_load(f)
    if dataset_name not in dataset_configs:
        raise ValueError(f"Unknown dataset in config/dataset.yaml: {dataset_name}")
    return dataset_configs[dataset_name]


def check_dataset_exist(
    base_path, ratio_dict, dataset_name, model_name, ckpt_seed, gpu, memory_tag=None
):
    assert ratio_dict["val"] == ratio_dict["test"]

    required_splits = [
        ("memory", ratio_dict["memory"]),
        ("val", ratio_dict["val"]),
        ("test", ratio_dict["test"]),
        ("val", 100),
        ("test", 100),
    ]
    need_construct = False
    for split, ratio in required_splits:
        memory_logit_path = (
            f"{base_path}_{split}_ratio{ratio}_memory_logit{memory_logit_suffix(memory_tag)}.npy"
        )
        embedding_logit_path = f"{base_path}_{split}_ratio{ratio}_embedding_logit.npy"
        if not os.path.exists(memory_logit_path) or not os.path.exists(
            embedding_logit_path
        ):
            need_construct = True
            break

    if not need_construct:
        return

    if memory_tag:
        raise FileNotFoundError(
            f"Missing tagged memory logits ({memory_tag}) for {base_path}; run "
            f"data_utils.get_{model_name}_dataset --memory_only --memory_head_prefix ... "
            f"--memory_tag {memory_tag} first."
        )

    cmd = [
        sys.executable,
        "-m",
        f"data_utils.get_{model_name}_dataset",
        "--prefix",
        "std",
        "--dataset_name",
        f"{dataset_name}",
        "--ckpt_seed",
        f"{ckpt_seed}",
        "--gpu",
        f"{gpu}",
        "--last_train",
        "--load_best_configs",
    ]
    res = subprocess.run(cmd)
    assert res.returncode == 0, res


def get_dataloader(
    dataset_name,
    model_name,
    ckpt_seed,
    train_batch_size,
    val_test_batch_size,
    gpu,
    memory_tag=None,
):
    if model_name not in ["TPNet", "CNEN"]:
        raise ValueError(f"Only TPNet/CNEN are supported now, got {model_name}")

    dataset_config = load_dataset_config(dataset_name)
    train_ratio = dataset_config["train_ratio"]
    val_test_ratio = dataset_config["val_test_ratio"]

    base_path = f"dataset/{dataset_name}/{model_name}_seed{ckpt_seed}"
    check_dataset_exist(
        base_path=base_path,
        ratio_dict={
            "memory": train_ratio,
            "val": val_test_ratio,
            "test": val_test_ratio,
        },
        dataset_name=dataset_name,
        model_name=model_name,
        ckpt_seed=ckpt_seed,
        gpu=gpu,
        memory_tag=memory_tag,
    )

    train_loader = NumpyMemmapDataLoader(
        base_path=f"{base_path}_memory_ratio{train_ratio}",
        batch_size=train_batch_size,
        shuffle=True,
        memory_tag=memory_tag,
    )
    val_loader = NumpyMemmapDataLoader(
        base_path=f"{base_path}_val_ratio{val_test_ratio}",
        batch_size=val_test_batch_size,
        memory_tag=memory_tag,
    )
    large_val_loader = NumpyMemmapDataLoader(
        base_path=f"{base_path}_val_ratio100",
        batch_size=val_test_batch_size,
        memory_tag=memory_tag,
    )
    large_test_loader = NumpyMemmapDataLoader(
        base_path=f"{base_path}_test_ratio100",
        batch_size=val_test_batch_size,
        memory_tag=memory_tag,
    )
    return train_loader, val_loader, large_val_loader, large_test_loader


def get_eval_batch_size(train_batch_size, dataset_name):
    factor = {
        "tgbl-wiki": 500,
        "tgbl-review": 50,
        "tgbl-coin": 10,
        "tgbl-comment": 10,
        "tgbl-flight": 10,
    }
    limit = train_batch_size // factor[dataset_name]
    val_batch_size = 16
    while val_batch_size < limit:
        val_batch_size *= 2
    return val_batch_size


def get_neg_edge_num_per_sample(dataset_name):
    return load_dataset_config(dataset_name)["neg_edge_num"]


def get_performance_threshold(
    dataset_name, model_name, gpu, seed, threshold_mode="two_branch", memory_tag=None
):
    from data_utils.get_performance_threshold import (
        load_merged_performance,
        load_performance_threshold,
    )

    performance_results = load_performance_threshold(
        model_name=model_name,
        dataset_name=dataset_name,
        gpu=gpu,
        memory_tag=memory_tag,
    )
    metric_values = [
        performance_results["small_val_memory_mrr"][seed],
        performance_results["small_val_embedding_mrr"][seed],
    ]
    if threshold_mode == "with_merged":
        merged_results = load_merged_performance(
            model_name=model_name,
            dataset_name=dataset_name,
            gpu=gpu,
            memory_tag=memory_tag,
        )
        metric_values.append(merged_results["small_val_merged_mrr"][seed])
    elif threshold_mode != "two_branch":
        raise ValueError(f"Unknown threshold mode {threshold_mode}")
    return 0.9 * max(metric_values) + 0.1 * min(metric_values)
