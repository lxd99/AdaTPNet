#!/usr/bin/env bash
# Selector ablations under the adopted configuration (soft constraint, mu = 3): w/o condition, w/o log, w/o rank loss.
export WANDB_MODE=disabled
COMMON="--batch_size 200 --num_epochs 100 --patience 20 --load_model_name TPNet --soft_mu 3"
run_variant() {
    local tag="$1"; shift
    for SEED in 0 1 2; do
        python train_AdaTPNet.py --prefix "abl_${tag}_std" --memory_tag iclr --dataset_name tgbl-wiki --gpu 0 $COMMON "$@" --run_ids "$SEED" > "runs/abl_${tag}_TPNet-iclr_tgbl-wiki_seed${SEED}.out" 2>&1 &
        python train_AdaTPNet.py --prefix "abl_${tag}_merged_thr" --threshold_mode with_merged --dataset_name tgbl-coin --gpu 1 $COMMON "$@" --run_ids "$SEED" > "runs/abl_${tag}_TPNet_tgbl-coin_seed${SEED}.out" 2>&1 &
        python train_AdaTPNet.py --prefix "abl_${tag}_merged_thr" --threshold_mode with_merged --dataset_name tgbl-comment --gpu 5 $COMMON "$@" --run_ids "$SEED" > "runs/abl_${tag}_TPNet_tgbl-comment_seed${SEED}.out" 2>&1 &
        python train_AdaTPNet.py --prefix "abl_${tag}_std" --dataset_name tgbl-flight --gpu 0 $COMMON "$@" --run_ids "$SEED" > "runs/abl_${tag}_TPNet_tgbl-flight_seed${SEED}.out" 2>&1 &
    done
    wait
}
run_variant nocond --not_set_embedding
run_variant nolog --add_log false
run_variant norank --train_loss_type pointwise
