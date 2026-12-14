#!/usr/bin/env bash
# Sensitivity to the initial weight lambda_0 and the scaling factor k under the adopted configuration (soft constraint, mu = 3).
# Usage: bash recipes/train_AdaTPNet/TPNet_sensitivity_soft_mu3.sh <dataset> <gpu>; one lambda_0 group (12 runs) at a time.
export WANDB_MODE=disabled
DS="${1:-tgbl-wiki}"
GPU="${2:-0}"
case "$DS" in
    tgbl-wiki) EXTRA="--memory_tag iclr"; MODE="std" ;;
    tgbl-coin|tgbl-comment) EXTRA="--threshold_mode with_merged"; MODE="merged_thr" ;;
    *) EXTRA=""; MODE="std" ;;
esac
for LAM in 0.01 0.1; do
    for K in 1.1 1.3 1.5 1.7; do
        for SEED in 0 1 2; do
            python train_AdaTPNet.py --prefix "sens_l${LAM}_k${K}_${MODE}" --dataset_name "$DS" --gpu "$GPU" $EXTRA --lam "$LAM" --factor "$K" --batch_size 200 --num_epochs 100 --patience 20 --load_model_name TPNet --soft_mu 3 --run_ids "$SEED" > "runs/sens_l${LAM}_k${K}_${DS}_seed${SEED}.out" 2>&1 &
        done
    done
    wait
done
