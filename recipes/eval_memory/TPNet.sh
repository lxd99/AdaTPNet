#!/usr/bin/env bash
WANDB_MODE=disabled python baselines/TPNet/evaluate_TPNet_memory_head.py --prefix std --dataset_name tgbl-wiki --gpu 1 --load_best_configs --use_random_projection
