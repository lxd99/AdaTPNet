#!/usr/bin/env bash
WANDB_MODE=disabled python baselines/TPNet/evaluate_TPNet_sNet.py --prefix std --dataset_name tgbl-wiki --gpu 7 --batch_size 200 --num_runs 3 --load_best_configs --use_random_projection
