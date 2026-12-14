"""Run a dependency-light smoke check for the logits-only storage contract."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from data_utils.get_dataset import NumpyMemmapDataLoader, OnlineDualLogitWriter


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="adatpnet_logits_smoke_") as tmp:
        root = Path(tmp)
        writer = OnlineDualLogitWriter(
            max_sample_num=3,
            num_edge_per_sample=4,
            save_dir=str(root),
            file_prefix="smoke",
        )
        memory_logits = np.arange(8, dtype=np.float32).reshape(2, 4)
        embedding_logits = memory_logits + 0.5
        writer.batch_write(memory_logits, embedding_logits)
        writer.save()

        loader = NumpyMemmapDataLoader(
            base_path=str(root / "smoke"), batch_size=2
        )
        loaded_memory, loaded_embedding = next(iter(loader))
        np.testing.assert_allclose(loaded_memory.numpy(), memory_logits)
        np.testing.assert_allclose(loaded_embedding.numpy(), embedding_logits)

        files = sorted(path.name for path in root.iterdir())
        assert files == ["smoke_embedding_logit.npy", "smoke_memory_logit.npy"]
        assert not any("memory.npy" in name for name in files)
        print("OK logits-only writer/loader smoke test")


if __name__ == "__main__":
    main()
