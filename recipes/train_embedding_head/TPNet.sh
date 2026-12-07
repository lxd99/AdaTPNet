#!/usr/bin/env bash
python baselines/TPNet/train_TPNet.py --prefix simple --dataset_name tgbl-wiki --gpu 0 --load_best_configs --patience 5 --num_epochs 30 --use_random_projection --not_embedding
python baselines/TPNet/train_TPNet.py --prefix simple --dataset_name tgbl-coin --gpu 0 --load_best_configs --patience 1 --num_epochs 10 --use_random_projection --not_embedding
python baselines/TPNet/train_TPNet.py --prefix simple --dataset_name tgbl-comment --gpu 0 --load_best_configs --patience 1 --num_epochs 10 --use_random_projection --not_embedding
python baselines/TPNet/train_TPNet.py --prefix simple --dataset_name tgbl-flight --gpu 0 --load_best_configs --patience 1 --num_epochs 10 --use_random_projection --not_embedding
