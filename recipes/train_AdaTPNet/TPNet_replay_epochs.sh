#!/usr/bin/env bash
# Replay the adopted configurations with per-epoch selector snapshots (runs/epochs/...) for offline checkpoint-selection studies.
export WANDB_MODE=disabled
COMMON="--batch_size 200 --num_epochs 100 --patience 20 --load_model_name TPNet"
for SEED in 0 1 2; do
    python train_AdaTPNet.py --prefix replay_std --memory_tag iclr --dataset_name tgbl-wiki --gpu 0 $COMMON --run_ids "$SEED" --save_epoch_dir runs/epochs/replay_std_TPNet-iclr_tgbl-wiki > "runs/replay_std_TPNet-iclr_tgbl-wiki_seed${SEED}.out" 2>&1 &
    python train_AdaTPNet.py --prefix replay_merged_thr --threshold_mode with_merged --dataset_name tgbl-coin --gpu 0 $COMMON --run_ids "$SEED" --save_epoch_dir runs/epochs/replay_merged_thr_TPNet_tgbl-coin > "runs/replay_merged_thr_TPNet_tgbl-coin_seed${SEED}.out" 2>&1 &
    python train_AdaTPNet.py --prefix replay_merged_thr --threshold_mode with_merged --dataset_name tgbl-comment --gpu 0 $COMMON --run_ids "$SEED" --save_epoch_dir runs/epochs/replay_merged_thr_TPNet_tgbl-comment > "runs/replay_merged_thr_TPNet_tgbl-comment_seed${SEED}.out" 2>&1 &
    python train_AdaTPNet.py --prefix replay_std --dataset_name tgbl-flight --gpu 6 $COMMON --run_ids "$SEED" --save_epoch_dir runs/epochs/replay_std_TPNet_tgbl-flight > "runs/replay_std_TPNet_tgbl-flight_seed${SEED}.out" 2>&1 &
done
wait
