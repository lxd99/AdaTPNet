#!/usr/bin/env bash
python -m data_utils.eval_dual_logits --dataset_name tgbl-flight --model_name TPNet --split test --ratio 100 --logit_type memory --batch_size 200 --seeds 0 1 2
