#!/usr/bin/env bash
# tgbl-wiki selectors on memory logits from [memory_head]_iclr (--memory_tag iclr); outputs are named TPNet-iclr.
set -e
export WANDB_MODE=disabled
python -c "from data_utils.get_performance_threshold import load_performance_threshold; load_performance_threshold(\"TPNet\", \"tgbl-wiki\", 0, memory_tag=\"iclr\")"
for SEED in 0 1 2; do python train_AdaTPNet.py --prefix zero_lam --memory_tag iclr --dataset_name tgbl-wiki --gpu 0 --lam 0.0 --eval_strategy weighted --load_model_name TPNet --run_ids "$SEED" > "runs/zero_lam_TPNet-iclr_tgbl-wiki_seed${SEED}.out" 2>&1 & done
wait
python -c "from data_utils.get_performance_threshold import load_merged_performance; load_merged_performance(\"TPNet\", \"tgbl-wiki\", 0, memory_tag=\"iclr\")"
for SEED in 0 1 2; do
    python train_AdaTPNet.py --prefix std --memory_tag iclr --dataset_name tgbl-wiki --gpu 0 --batch_size 200 --num_epochs 100 --patience 20 --load_model_name TPNet --run_ids "$SEED" > "runs/std_TPNet-iclr_tgbl-wiki_seed${SEED}.out" 2>&1 &
    python train_AdaTPNet.py --prefix merged_thr --threshold_mode with_merged --memory_tag iclr --dataset_name tgbl-wiki --gpu 0 --batch_size 200 --num_epochs 100 --patience 20 --load_model_name TPNet --run_ids "$SEED" > "runs/merged_thr_TPNet-iclr_tgbl-wiki_seed${SEED}.out" 2>&1 &
done
wait
