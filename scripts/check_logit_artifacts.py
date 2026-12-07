"""Validate TPNet dual-logit artifacts without materializing them in memory."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-path",
        required=True,
        help="Path without the _memory_logit.npy/_embedding_logit.npy suffixes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_path = Path(args.base_path)
    memory_path = Path(f"{base_path}_memory_logit.npy")
    embedding_path = Path(f"{base_path}_embedding_logit.npy")

    for path in (memory_path, embedding_path):
        if not path.exists():
            raise FileNotFoundError(path)

    memory = np.load(memory_path, mmap_mode="r")
    embedding = np.load(embedding_path, mmap_mode="r")
    if memory.shape != embedding.shape:
        raise ValueError(f"shape mismatch: {memory.shape} vs {embedding.shape}")
    if memory.ndim != 2 or memory.shape[1] < 2:
        raise ValueError(f"expected [samples, candidates], got {memory.shape}")
    if memory.dtype != np.float32 or embedding.dtype != np.float32:
        raise TypeError(f"expected float32, got {memory.dtype} and {embedding.dtype}")

    # These reductions operate on the memmaps and keep the validation independent
    # of the size of the extracted split.
    if not np.isfinite(memory).all() or not np.isfinite(embedding).all():
        raise ValueError("logits contain NaN or infinite values")

    print(
        f"OK base={base_path} shape={memory.shape} dtype={memory.dtype} "
        f"memory_bytes={memory.nbytes} embedding_bytes={embedding.nbytes}"
    )


if __name__ == "__main__":
    main()
