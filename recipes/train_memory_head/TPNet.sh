#!/usr/bin/env bash
python baselines/TPNet/train_TPNet_memory_head.py --prefix std --dataset_name tgbl-wiki --gpu 0 --load_best_configs --patience 5 --num_epochs 30 --use_random_projection
python baselines/TPNet/train_TPNet_memory_head.py --prefix std --dataset_name tgbl-coin --gpu 6 --load_best_configs --patience 1 --num_epochs 10 --use_random_projection
python baselines/TPNet/train_TPNet_memory_head.py --prefix std --dataset_name tgbl-comment --gpu 5 --load_best_configs --patience 1 --num_epochs 10 --use_random_projection
python baselines/TPNet/train_TPNet_memory_head.py --prefix std --dataset_name tgbl-flight --gpu 6 --load_best_configs --patience 1 --num_epochs 10 --use_random_projection
# ICLR-era memory-head setting (lr 5e-3, 100 epochs, patience 20) on the std TPNet checkpoints; seeds in parallel.
for SEED in 0 1 2; do WANDB_MODE=disabled python baselines/TPNet/train_TPNet_memory_head.py --prefix iclr --load_prefix std --dataset_name tgbl-wiki --gpu 0 --load_best_configs --use_random_projection --learning_rate 5e-3 --num_epochs 100 --patience 20 --run_ids "$SEED" > "runs/memory_head_iclr_TPNet_tgbl-wiki_seed${SEED}.out" 2>&1 & done; wait
