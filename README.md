# AdaTPNet: Temporal Walk Matrix Projection with Adaptive Inference for Efficient Temporal Link Prediction

Official implementation of **AdaTPNet**, extending **TPNet** (NeurIPS 2024) with adaptive inference on large candidate sets for temporal link prediction.

> **Terminology note:** In the codebase, `sNet` denotes the set-aware neural selector of AdaTPNet, and `memory` / `embedding` denote the edge-memory and edge-embedding prediction branches of TPNet.

## Overview

TPNet maintains time-decayed temporal walk matrices implicitly via random feature propagation, eliminating expensive per-query relative encoding extraction. On large-scale benchmarks such as TGB (20–999 negative candidates per query), however, refining edge memories into edge embeddings still accounts for over 90% of inference time.

**AdaTPNet** introduces:
1. A lightweight **memory head** (`g_1`) scoring candidates directly from edge memories.
2. A **set-aware selector** (`\pi`) that compares memory scores within each query set to decide which candidates actually require embedding refinement.
3. A **relaxed ranking loss** with logarithmic surrogate and **target-driven dynamic weight adjustment**, paired with a **soft-constraint checkpoint selection** rule (`\mu = 3`) for stable deployment.

On four TGB datasets (`tgbl-wiki`, `tgbl-coin`, `tgbl-comment`, `tgbl-flight`), AdaTPNet retains **99.37%** of TPNet's MRR on average while achieving an average **4.51×** test-split inference speedup (up to **8.45×** on `tgbl-wiki`).

## Environment Setup

Experiments were conducted with Python 3.9, PyTorch 2.0.1 (CUDA), PyTorch Geometric 2.3.1, and `py-tgb` 2.0.0 on NVIDIA GeForce RTX 3090 (24 GB) GPUs.

```bash
conda create -n adatpnet python=3.9 -y
conda activate adatpnet
pip install -r requirements.txt
```

Run all commands from the repository root. TGB datasets are downloaded automatically by `py-tgb` into `datasets/`. Set `WANDB_MODE=disabled` to disable Weights & Biases logging.

## Precomputed Memory and Embedding Logits

To reproduce Stage 2 selector training, ablation, checkpoint-selection, memory-head, oracle, and sensitivity experiments without re-running Stage 1 backbone training and logit extraction, download the precomputed float32 logits from Hugging Face (link will be updated upon dataset release) and place the `dataset/` folder at the repository root:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="<HF_REPO_ID>",
    repo_type="dataset",
    local_dir=".",
)
```

## Repository Structure

| Path | Description |
| --- | --- |
| `baselines/TPNet/` | TPNet backbone training, evaluation, memory head, and paired runtime measurement |
| `data_utils/get_TPNet_dataset.py` | Extraction of float32 memory-mapped memory and embedding logits |
| `data_utils/get_dataset.py` | Memory-mapped logit loaders and memory-logit tag support |
| `data_utils/get_performance_threshold.py` | Reference metrics (`R_m`, `R_e`, `R_mix`) and `\lambda=0` selectors |
| `shared_models/supvd_sNet.py` | Set-aware neural selector (`\pi_1`, `\pi_2`) |
| `train_sNet.py`, `eval_sNet.py` | Stage 2 selector training (relaxed ranking loss, dynamic `\lambda`, soft-constraint selection) and evaluation |
| `shared_utils/EarlyStopping.py` | Threshold rule and `SoftConstraintSelector` |
| `scripts/soft_constraint_selection.py` | Offline evaluation of checkpoint-selection rules on per-epoch snapshots |
| `scripts/oracle_refinement.py` | Oracle refinement analysis (Section IV, Fig. 2(b)) |
| `rule_based_selector/` | Fixed-threshold rule-based selector comparison (Fig. 4) |
| `result_summary/` | Scripts for generating figures and summary tables |
| `baselines/{DyGLib,TNCN,CTAN,HyperEvent,Heuristics}/` | Baseline implementations and unified test-split runtime scripts |
| `recipes/` | Shell scripts reproducing all reported experiments and runtime measurements |
| `recipes/runtime/README.md` | Full test-split runtime measurement protocol and batch-size sweep details |

## Reproducing the Results

### Stage 1: Backbone, Memory Head, and Logit Extraction (optional if using precomputed logits)

```bash
# 1. Train TPNet backbones (3 seeds per dataset)
cd baselines/TPNet && bash recipes/train.sh && cd ../..

# 2. Train lightweight memory heads on frozen TPNet backbones
bash recipes/train_memory_head/TPNet.sh

# 3. Extract memory and embedding logits (float32 memmap)
bash recipes/extract_data/TPNet.sh
```

### Stage 2: Selector Training and Analyses

```bash
# 4. Main AdaTPNet results (soft constraint, mu = 3)
bash recipes/train_sNet/TPNet_soft_mu3.sh
# (Optional helper for tgbl-comment threshold/zero-lambda caching, one process per seed)
bash recipes/train_sNet/TPNet_merged_thr_comment.sh

# 5. Ablation study (w/o. condition, w/o. log, w/o. rank loss)
bash recipes/train_sNet/TPNet_ablation_soft_mu3.sh

# 6. Checkpoint-selection stability (Hard vs. soft constraint across mu)
bash recipes/train_sNet/TPNet_replay_epochs.sh
# Then run the scripts.soft_constraint_selection commands in recipes/eval_sNet/TPNet.sh

# 7. Memory head comparison on tgbl-wiki
bash recipes/train_sNet/TPNet_wiki_memory_iclr.sh
bash recipes/train_sNet/TPNet_wiki_memory_base_soft_mu3.sh

# 8. Hyperparameter sensitivity to lambda_0 and k on tgbl-wiki
bash recipes/train_sNet/TPNet_sensitivity_soft_mu3.sh tgbl-wiki 0

# 9. Oracle refinement analysis (Section IV)
bash recipes/analysis/TPNet_oracle.sh
```

### Test-Split Runtime Measurements

See [`recipes/runtime/README.md`](recipes/runtime/README.md) for the complete protocol (load gating, serialized dataset loading, and evaluation batch-size sweeps).

```bash
# Paired test-split runtime of TPNet and AdaTPNet on the same GPU
OUT=results/runtime_clean MAX_LOAD=60 bash recipes/runtime/TPNet_vs_AdaTPNet.sh

# Test-split runtime of neural baselines (3 seeds each)
bash recipes/runtime/baselines.sh

# Test-split runtime of temporal graph heuristics
bash recipes/runtime/baselines_heuristics.sh
```

## Third-Party Code and Licenses

- `baselines/DyGLib/` and `baselines/TPNet/` build upon [DyGLib](https://github.com/yule-BUAA/DyGLib) and [TPNet](https://github.com/lxd99/TPNet).
- `baselines/TNCN/` builds upon the official [TNCN](https://github.com/GraphPKU/TNCN) implementation.
- `baselines/CTAN/models/` is the official [CTAN](https://github.com/gravins/non-dissipative-propagation-CTDGs) implementation (BSD-3-Clause, see `baselines/CTAN/LICENSE`).
- `baselines/HyperEvent/` contains the official [HyperEvent](https://github.com/JianGao-Xidian/HyperEvent) implementation (Apache-2.0, see `baselines/HyperEvent/LICENSE`).
- `baselines/Heuristics/` vendors the official tracker implementations from [king/graph-heuristics](https://github.com/king/graph-heuristics) (Apache-2.0, see `baselines/Heuristics/LICENSE`).

## Citation

If you find this repository helpful, please cite our TPNet conference paper and this AdaTPNet extension:

```bibtex
@inproceedings{lu2024tpnet,
  title     = {Improving Temporal Link Prediction via Temporal Walk Matrix Projection},
  author    = {Lu, Xiaodong and Sun, Leilei and Zhu, Tongyu and Lv, Weifeng},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {37},
  pages     = {141153--141182},
  year      = {2024}
}
```
