#!/usr/bin/env bash
# Test-split inference time of TPNet (all candidates through the embedding branch) and AdaTPNet (soft constraint, mu = 3).
# Per seed, both modes run back to back on the same GPU. Each measurement waits until the 1-minute load average of the
# shared server drops below MAX_LOAD, so that the two modes are timed under comparable conditions.
export WANDB_MODE=disabled
MAX_LOAD="${MAX_LOAD:-60}"
OUT="${OUT:-results/runtime}"
COMMON="--prefix std --load_best_configs --use_random_projection --output_dir $OUT"

wait_for_load() {
    while [ "$(awk '{print int($1)}' /proc/loadavg)" -ge "$MAX_LOAD" ]; do sleep 300; done
}

measure() {
    local ds="$1" gpu="$2" selector="$3"; shift 3
    for SEED in 0 1 2; do
        wait_for_load
        python baselines/TPNet/measure_runtime_AdaTPNet.py --tag tpnet_full --full_embedding --dataset_name "$ds" --gpu "$gpu" $COMMON --run_ids "$SEED" > "runs/runtime_tpnet_full_${ds}_seed${SEED}.out" 2>&1
        wait_for_load
        python baselines/TPNet/measure_runtime_AdaTPNet.py --tag adatpnet_soft3 --dataset_name "$ds" --gpu "$gpu" $COMMON --selector_ckpt "$selector" "$@" --run_ids "$SEED" > "runs/runtime_adatpnet_soft3_${ds}_seed${SEED}.out" 2>&1
    done
}

measure tgbl-wiki 0 "./saved_models/soft3_std_link_TPNet-iclr_tgbl-wiki_AdaTPNetSelector_seed{seed}.pkl" --memory_head_prefix iclr &
measure tgbl-coin 1 "./saved_models/soft3_merged_thr_link_TPNet_tgbl-coin_AdaTPNetSelector_seed{seed}.pkl" &
measure tgbl-comment 5 "./saved_models/soft3_merged_thr_link_TPNet_tgbl-comment_AdaTPNetSelector_seed{seed}.pkl" &
measure tgbl-flight 2 "./saved_models/soft3_std_link_TPNet_tgbl-flight_AdaTPNetSelector_seed{seed}.pkl" &
wait
