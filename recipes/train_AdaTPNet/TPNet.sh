#!/usr/bin/env bash
WANDB_MODE=disabled python train_AdaTPNet.py --prefix std --dataset_name tgbl-wiki --gpu 0 --batch_size 200 --num_runs 3 --num_epochs 100 --patience 20 --load_model_name TPNet
WANDB_MODE=disabled python train_AdaTPNet.py --prefix std --dataset_name tgbl-comment --gpu 0 --batch_size 200 --num_runs 3 --num_epochs 100 --patience 20 --load_model_name TPNet
WANDB_MODE=disabled python train_AdaTPNet.py --prefix std --dataset_name tgbl-flight --gpu 1 --batch_size 200 --num_runs 3 --num_epochs 100 --patience 20 --load_model_name TPNet
WANDB_MODE=disabled python train_AdaTPNet.py --prefix std --dataset_name tgbl-coin --gpu 3 --batch_size 200 --num_runs 3 --num_epochs 100 --patience 20 --load_model_name TPNet
# Threshold includes the zero-lambda selector (trained automatically as zero_lam_* when absent).
bash recipes/train_AdaTPNet/TPNet_merged_thr_comment.sh  # seeds in parallel
WANDB_MODE=disabled python train_AdaTPNet.py --prefix merged_thr --threshold_mode with_merged --dataset_name tgbl-coin --gpu 6 --batch_size 200 --num_runs 3 --num_epochs 100 --patience 20 --load_model_name TPNet
# tgbl-wiki / tgbl-flight: the zero-lambda selector routes every candidate to embedding, so with_merged equals two_branch and std is reused.
# WANDB_MODE=disabled python train_AdaTPNet.py --prefix merged_thr --threshold_mode with_merged --dataset_name tgbl-flight --gpu 3 --batch_size 200 --num_runs 3 --num_epochs 100 --patience 20 --load_model_name TPNet
bash recipes/train_AdaTPNet/TPNet_wiki_memory_iclr.sh  # tgbl-wiki, memory head iclr
bash recipes/train_AdaTPNet/TPNet_replay_epochs.sh  # per-epoch snapshots of the adopted configurations
bash recipes/train_AdaTPNet/TPNet_soft_mu3.sh  # adopted: soft-constraint selection, mu = 3
bash recipes/train_AdaTPNet/TPNet_ablation_soft_mu3.sh  # selector ablations, mu = 3
bash recipes/train_AdaTPNet/TPNet_sensitivity_soft_mu3.sh tgbl-wiki 2  # lambda_0 / k sensitivity
