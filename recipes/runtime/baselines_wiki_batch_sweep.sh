#!/usr/bin/env bash
# Evaluation batch-size sweep of the DyGLib baselines on tgbl-wiki, run on an otherwise idle machine.
# Each setting times the same number of test queries; recipes/runtime/baselines.sh uses the fastest setting.
# Usage: bash recipes/runtime/baselines_wiki_batch_sweep.sh <gpu>
export WANDB_MODE=disabled
GPU="${1:-1}"
OUT=runs/runtime_baselines/wiki_batch_sweep
mkdir -p "$OUT"
for M in TGAT DyGFormer DyRep TGN GraphMixer; do
    Q=200
    [ "$M" = "GraphMixer" ] && Q=100
    for B in 1 5 10 20; do
        python baselines/DyGLib/measure_runtime_DyGLib.py --dataset_name tgbl-wiki --model_name "$M" --gpu "$GPU" --load_best_configs --run_ids 0 --eval_batch_size "$B" --smoke $((Q / B)) > "$OUT/${M}_bs${B}.out" 2>&1
    done
done
