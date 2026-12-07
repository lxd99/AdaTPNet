#!/usr/bin/env bash
# Test-split inference time and MRR of the TGB leaderboard temporal graph heuristics, three runs per dataset.
# Matches the protocol of baselines.sh: train+val replay untimed, test-split scoring against TGB negatives timed.
# Existing result JSONs are skipped.
set -euo pipefail
export WANDB_MODE=disabled
export RUNTIME_LOAD_LOCK="${RUNTIME_LOAD_LOCK:-runs/runtime_heuristics/load.lock}"
OUT="${OUT:-results/runtime_heuristics}"
mkdir -p "$OUT" runs/runtime_heuristics

run_seed() {
    local ds="$1" trk="$2" seed="$3"
    local out_json="$OUT/heuristic_${trk}_${ds}_seed${seed}.json"
    [ -f "$out_json" ] && return 0
    python baselines/Heuristics/measure_runtime_Heuristics.py \
        --dataset_name "$ds" --tracker "$trk" --run_ids "$seed" --output_dir "$OUT" \
        > "runs/runtime_heuristics/${trk}_${ds}_seed${seed}.out" 2>&1
}

# 4 parallel workers (peak RAM ~115 GB out of 196 GB available, 96 CPU cores):
# - wiki (3 seeds) already done; checked first
# - coin seeds 1,2 sequentially on worker 1 (~50 min)
# - comment seeds 1,2 sequentially on worker 2 (~36 min)
# - flight seed 1 on worker 3 (~62 min)
# - flight seed 2 on worker 4 (~62 min)
(
    for s in 0 1 2; do run_seed tgbl-wiki local_global "$s"; done
    for s in 0 1 2; do run_seed tgbl-coin local_rec_local_pop "$s"; done
) &
(
    for s in 0 1 2; do run_seed tgbl-comment global_recency "$s"; done
) &
(
    run_seed tgbl-flight local_rec_local_pop 0
    run_seed tgbl-flight local_rec_local_pop 1
) &
(
    run_seed tgbl-flight local_rec_local_pop 2
) &
wait
echo "ALL_3SEEDS_DONE" > runs/runtime_heuristics/status_3seeds.txt
