#!/usr/bin/env bash
for SEED in 0 1 2; do python -m data_utils.get_TPNet_dataset --prefix std --dataset_name tgbl-wiki --ckpt_seed "$SEED" --gpu 5 --last_train --load_best_configs; done
for SEED in 0 1 2; do python -m data_utils.get_TPNet_dataset --prefix std --dataset_name tgbl-coin --ckpt_seed "$SEED" --gpu 6 --last_train --load_best_configs; done
for SEED in 0 1 2; do python -m data_utils.get_TPNet_dataset --prefix std --dataset_name tgbl-comment --ckpt_seed "$SEED" --gpu 5 --last_train --load_best_configs; done
for SEED in 0 1 2; do python -m data_utils.get_TPNet_dataset --prefix std --dataset_name tgbl-flight --ckpt_seed "$SEED" --gpu 6 --last_train --load_best_configs; done
# Memory logits only, from the ICLR-setting memory head; written as *_memory_logit_iclr.npy next to the existing embedding logits.
# Alignment check: --memory_head_prefix std --memory_tag check_std (seed 0) reproduced the existing memory logits bitwise.
for SEED in 0 1 2; do python -m data_utils.get_TPNet_dataset --prefix std --memory_head_prefix iclr --memory_only --memory_tag iclr --dataset_name tgbl-wiki --ckpt_seed "$SEED" --gpu 0 --last_train --load_best_configs > "runs/data_TPNet_tgbl-wiki_iclr_seed${SEED}.out" 2>&1 & done; wait
