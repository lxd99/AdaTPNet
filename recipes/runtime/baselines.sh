#!/usr/bin/env bash
# Test-split inference time of the baselines in Table I, three seeds per method and dataset.
# The parameters are randomly initialized, because the inference cost does not depend on the parameter values.
# Protocol as in TPNet_vs_AdaTPNet.sh: one job per GPU, and each job waits until the 1-minute load average
# drops below MAX_LOAD. Dataset loading is serialized across jobs (RUNTIME_LOAD_LOCK), because it slows down
# the CPU-bound models that are being timed on the other GPUs. Existing result files are skipped.
# On tgbl-wiki, each DyGLib baseline uses the evaluation batch size with the shortest test time in
# {1, 5, 10, 20} (recipes/runtime/baselines_wiki_batch_sweep.sh); the other datasets use batch size 200.
export WANDB_MODE=disabled
export RUNTIME_LOAD_LOCK="${RUNTIME_LOAD_LOCK:-runs/runtime_baselines/load.lock}"
MAX_LOAD="${MAX_LOAD:-60}"
OUT="${OUT:-results/runtime_baselines}"
mkdir -p "$OUT" runs/runtime_baselines

declare -A WIKI_BS=([TGAT]=10 [GraphMixer]=5 [DyGFormer]=5 [DyRep]=20 [TGN]=20)

wait_for_load() {
    while [ "$(awk '{print int($1)}' /proc/loadavg)" -ge "$MAX_LOAD" ]; do sleep 300; done
}

run_job() {
    local m="$1" ds="$2" seed="$3" gpu="$4" tag bs_arg=""
    tag=$(echo "$m" | tr '[:upper:]' '[:lower:]')
    [ -f "$OUT/${tag}_${ds}_seed${seed}.json" ] && return
    [ "$ds" = "tgbl-wiki" ] && [ -n "${WIKI_BS[$m]}" ] && bs_arg="--eval_batch_size ${WIKI_BS[$m]}"
    wait_for_load
    case "$m" in
        TNCN) python baselines/TNCN/measure_runtime_TNCN.py --dataset_name "$ds" --gpu "$gpu" --load_best_config --run_ids "$seed" --output_dir "$OUT" ;;
        CTAN) python baselines/CTAN/measure_runtime_CTAN.py --dataset_name "$ds" --gpu "$gpu" --run_ids "$seed" --output_dir "$OUT" ;;
        HyperEvent) python baselines/HyperEvent/measure_runtime_HyperEvent.py --dataset_name "$ds" --gpu "$gpu" --run_ids "$seed" --output_dir "$OUT" ;;
        *) python baselines/DyGLib/measure_runtime_DyGLib.py --dataset_name "$ds" --model_name "$m" --gpu "$gpu" --load_best_configs --run_ids "$seed" --output_dir "$OUT" $bs_arg ;;
    esac > "runs/runtime_baselines/${tag}_${ds}_seed${seed}.out" 2>&1
}

queue() {
    local gpu="$1" job m ds seed
    shift
    for job in "$@"; do
        IFS=: read -r m ds seed <<< "$job"
        run_job "$m" "$ds" "$seed" "$gpu"
    done
}

# Seeds of the longest jobs are spread over different GPUs; the queues are balanced by the smoke-test estimates.
queue 1 DyGFormer:tgbl-comment:2 CTAN:tgbl-comment:0 DyRep:tgbl-comment:1 CTAN:tgbl-coin:2 DyGFormer:tgbl-wiki:0 TGN:tgbl-coin:1 TNCN:tgbl-flight:2 HyperEvent:tgbl-flight:1 HyperEvent:tgbl-comment:2 TNCN:tgbl-coin:2 GraphMixer:tgbl-wiki:0 DyRep:tgbl-wiki:0 CTAN:tgbl-wiki:0 &
queue 2 DyGFormer:tgbl-comment:1 TGN:tgbl-flight:2 TGN:tgbl-comment:2 DyRep:tgbl-comment:0 CTAN:tgbl-coin:0 TGAT:tgbl-wiki:0 DyRep:tgbl-coin:1 HyperEvent:tgbl-flight:2 TNCN:tgbl-comment:0 TNCN:tgbl-coin:0 HyperEvent:tgbl-coin:1 TNCN:tgbl-wiki:0 DyRep:tgbl-wiki:1 CTAN:tgbl-wiki:2 &
queue 3 DyGFormer:tgbl-comment:0 TGN:tgbl-flight:1 TGN:tgbl-comment:1 DyRep:tgbl-flight:2 CTAN:tgbl-coin:1 TGAT:tgbl-wiki:1 DyRep:tgbl-coin:2 TNCN:tgbl-flight:0 TNCN:tgbl-comment:1 TNCN:tgbl-coin:1 HyperEvent:tgbl-coin:2 TNCN:tgbl-wiki:2 TGN:tgbl-wiki:0 HyperEvent:tgbl-wiki:1 &
queue 4 DyGFormer:tgbl-coin:2 DyGFormer:tgbl-coin:0 TGN:tgbl-flight:0 TGN:tgbl-comment:0 DyRep:tgbl-flight:1 DyGFormer:tgbl-wiki:2 TGAT:tgbl-wiki:2 TGN:tgbl-coin:0 TNCN:tgbl-flight:1 TNCN:tgbl-comment:2 HyperEvent:tgbl-comment:0 GraphMixer:tgbl-wiki:1 TNCN:tgbl-wiki:1 DyRep:tgbl-wiki:2 HyperEvent:tgbl-wiki:0 &
queue 5 DyGFormer:tgbl-coin:1 CTAN:tgbl-comment:2 CTAN:tgbl-comment:1 DyRep:tgbl-comment:2 DyRep:tgbl-flight:0 DyGFormer:tgbl-wiki:1 TGN:tgbl-coin:2 DyRep:tgbl-coin:0 HyperEvent:tgbl-flight:0 HyperEvent:tgbl-comment:1 GraphMixer:tgbl-wiki:2 HyperEvent:tgbl-coin:0 TGN:tgbl-wiki:2 TGN:tgbl-wiki:1 HyperEvent:tgbl-wiki:2 CTAN:tgbl-wiki:1 &
wait
