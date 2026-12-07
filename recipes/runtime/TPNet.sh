#!/usr/bin/env bash
python baselines/TPNet/TPNet_runtime.py --prefix runtime_mask00 --dataset_name tgbl-wiki --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.0
python baselines/TPNet/TPNet_runtime.py --prefix runtime_mask20 --dataset_name tgbl-wiki --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.2
python baselines/TPNet/TPNet_runtime.py --prefix runtime_mask40 --dataset_name tgbl-wiki --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.4
python baselines/TPNet/TPNet_runtime.py --prefix runtime_mask60 --dataset_name tgbl-wiki --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.6
python baselines/TPNet/TPNet_runtime.py --prefix runtime_mask80 --dataset_name tgbl-wiki --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.8
python baselines/TPNet/TPNet_runtime.py --prefix runtime_mask100 --dataset_name tgbl-wiki --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 1.0
MAX_LOAD=130 bash recipes/runtime/TPNet_vs_AdaTPNet.sh  # TPNet vs AdaTPNet test inference time; MAX_LOAD reflects the steady load of the shared server
OUT=results/runtime_clean MAX_LOAD=60 bash recipes/runtime/TPNet_vs_AdaTPNet.sh  # re-measurement on an idle server (results/runtime holds the run under load ~130-150)
