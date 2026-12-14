#!/usr/bin/env bash
# tgbl-comment with --threshold_mode with_merged, one process per seed.
set -e
GPUS=(2 1 6)
for SEED in 0 1 2; do WANDB_MODE=disabled python train_AdaTPNet.py --prefix zero_lam --dataset_name tgbl-comment --gpu "${GPUS[$SEED]}" --lam 0.0 --eval_strategy weighted --load_model_name TPNet --run_ids "$SEED" > "runs/zero_lam_TPNet_tgbl-comment_seed${SEED}.out" 2>&1 & done
wait
python -c "from data_utils.get_performance_threshold import load_merged_performance; load_merged_performance(\"TPNet\", \"tgbl-comment\", 2)"
for SEED in 0 1 2; do WANDB_MODE=disabled python train_AdaTPNet.py --prefix merged_thr --threshold_mode with_merged --dataset_name tgbl-comment --gpu "${GPUS[$SEED]}" --batch_size 200 --num_epochs 100 --patience 20 --load_model_name TPNet --run_ids "$SEED" > "runs/merged_thr_TPNet_tgbl-comment_seed${SEED}.out" 2>&1 & done
wait
