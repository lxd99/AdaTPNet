#!/usr/bin/env bash
WANDB_MODE=disabled python eval_AdaTPNet.py --prefix std --dataset_name tgbl-wiki --gpu 7 --batch_size 200 --num_runs 3 --load_model_name TPNet
# Checkpoint selection on per-epoch snapshots: current threshold rule vs soft constraint (mu).
python -m scripts.soft_constraint_selection --dataset_name tgbl-wiki --memory_tag iclr --threshold_mode two_branch --epoch_dir runs/epochs/replay_std_TPNet-iclr_tgbl-wiki --mu 5 10 20 --gpu 0 --output results/selection/soft_TPNet-iclr_tgbl-wiki.json
python -m scripts.soft_constraint_selection --dataset_name tgbl-coin --threshold_mode with_merged --epoch_dir runs/epochs/replay_merged_thr_TPNet_tgbl-coin --mu 5 10 20 --gpu 0 --output results/selection/soft_TPNet_tgbl-coin.json
python -m scripts.soft_constraint_selection --dataset_name tgbl-comment --threshold_mode with_merged --epoch_dir runs/epochs/replay_merged_thr_TPNet_tgbl-comment --mu 5 10 20 --gpu 0 --output results/selection/soft_TPNet_tgbl-comment.json
python -m scripts.soft_constraint_selection --dataset_name tgbl-flight --threshold_mode two_branch --epoch_dir runs/epochs/replay_std_TPNet_tgbl-flight --mu 5 10 20 --gpu 6 --output results/selection/soft_TPNet_tgbl-flight.json
# mu sweep of the soft-constraint selection on the same per-epoch snapshots.
python -m scripts.soft_constraint_selection --dataset_name tgbl-wiki --memory_tag iclr --threshold_mode two_branch --epoch_dir runs/epochs/replay_std_TPNet-iclr_tgbl-wiki --mu 0.25 0.5 1 2 3 4 5 7 10 20 --gpu 0 --output results/selection/sweep_TPNet-iclr_tgbl-wiki.json
python -m scripts.soft_constraint_selection --dataset_name tgbl-coin --threshold_mode with_merged --epoch_dir runs/epochs/replay_merged_thr_TPNet_tgbl-coin --mu 0.25 0.5 1 2 3 4 5 7 10 20 --gpu 0 --output results/selection/sweep_TPNet_tgbl-coin.json
python -m scripts.soft_constraint_selection --dataset_name tgbl-comment --threshold_mode with_merged --epoch_dir runs/epochs/replay_merged_thr_TPNet_tgbl-comment --mu 0.25 0.5 1 2 3 4 5 7 10 20 --gpu 0 --output results/selection/sweep_TPNet_tgbl-comment.json
python -m scripts.soft_constraint_selection --dataset_name tgbl-flight --threshold_mode two_branch --epoch_dir runs/epochs/replay_std_TPNet_tgbl-flight --mu 0.25 0.5 1 2 3 4 5 7 10 20 --gpu 6 --output results/selection/sweep_TPNet_tgbl-flight.json
