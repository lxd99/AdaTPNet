#!/usr/bin/env bash
python baselines/TPNet/evaluate_TPNet.py --prefix std --dataset_name tgbl-wiki --gpu 0 --load_best_configs --use_random_projection
