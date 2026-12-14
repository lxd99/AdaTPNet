#!/usr/bin/env bash
# tgbl-wiki selectors on the original memory head (lr 1e-4, <=30 epochs, patience 5), rerun with the current pipeline.
# The untagged memory logits are exposed under --memory_tag base, so the threshold cache, the zero-lambda selectors,
# and the selectors are written as new TPNet-base artifacts and the March 2026 TPNet artifacts stay untouched.
set -e
export WANDB_MODE=disabled
GPU="${GPU:-1}"
for SEED in 0 1 2; do
    for SPLIT in memory_ratio10 val_ratio10 val_ratio100 test_ratio10 test_ratio100; do
        SRC="TPNet_seed${SEED}_${SPLIT}_memory_logit.npy"
        DST="dataset/tgbl-wiki/TPNet_seed${SEED}_${SPLIT}_memory_logit_base.npy"
        [ -e "$DST" ] || ln -s "$SRC" "$DST"
    done
done
python -c "from data_utils.get_performance_threshold import load_performance_threshold; load_performance_threshold(\"TPNet\", \"tgbl-wiki\", $GPU, memory_tag=\"base\")"
for SEED in 0 1 2; do python train_AdaTPNet.py --prefix zero_lam --memory_tag base --dataset_name tgbl-wiki --gpu "$GPU" --lam 0.0 --eval_strategy weighted --load_model_name TPNet --run_ids "$SEED" > "runs/zero_lam_TPNet-base_tgbl-wiki_seed${SEED}.out" 2>&1 & done
wait
python -c "from data_utils.get_performance_threshold import load_merged_performance; load_merged_performance(\"TPNet\", \"tgbl-wiki\", $GPU, memory_tag=\"base\")"
COMMON="--batch_size 200 --num_epochs 100 --patience 20 --load_model_name TPNet --soft_mu 3"
for SEED in 0 1 2; do
    python train_AdaTPNet.py --prefix soft3_std --memory_tag base --dataset_name tgbl-wiki --gpu "$GPU" $COMMON --run_ids "$SEED" > "runs/soft3_std_TPNet-base_tgbl-wiki_seed${SEED}.out" 2>&1 &
    python train_AdaTPNet.py --prefix soft3_merged_thr --threshold_mode with_merged --memory_tag base --dataset_name tgbl-wiki --gpu "$GPU" $COMMON --run_ids "$SEED" > "runs/soft3_merged_thr_TPNet-base_tgbl-wiki_seed${SEED}.out" 2>&1 &
done
wait
