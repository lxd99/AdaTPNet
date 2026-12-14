# code for evaluating standard TPNet
# python evaluate_TPNet.py --prefix std --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --use_random_projection

# python evaluate_TPNet.py --prefix std --dataset_name tgbl-review  --gpu 0 --load_best_configs --use_random_projection

# python evaluate_TPNet.py --prefix std --dataset_name tgbl-coin  --gpu 0 --load_best_configs --use_random_projection

# python evaluate_TPNet.py --prefix std --dataset_name tgbl-comment  --gpu 0 --load_best_configs --use_random_projection

# python evaluate_TPNet.py --prefix std --dataset_name tgbl-flight  --gpu 0 --load_best_configs --use_random_projection


# code for evaluating memory-only TPNet
# python evaluate_TPNet.py --prefix simple --dataset_name tgbl-wiki  --gpu 1 --load_best_configs --use_random_projection --not_embedding

# python evaluate_TPNet.py --prefix simple --dataset_name tgbl-review  --gpu 0 --load_best_configs --use_random_projection --not_embedding

# python evaluate_TPNet.py --prefix simple --dataset_name tgbl-coin  --gpu 0 --load_best_configs --use_random_projection --not_embedding

# python evaluate_TPNet.py --prefix simple --dataset_name tgbl-comment  --gpu 0 --load_best_configs --use_random_projection --not_embedding

# python evaluate_TPNet.py --prefix simple --dataset_name tgbl-flight  --gpu 0 --load_best_configs --use_random_projection --not_embedding


# code for evaluating memory-only AdaTPNet
python evaluate_AdaTPNet.py --prefix std --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --use_random_projection --tpnet_prefix std --selector_prefix std
python evaluate_AdaTPNet.py --prefix std --dataset_name tgbl-coin  --gpu 0 --load_best_configs --use_random_projection --tpnet_prefix std --selector_prefix std
python evaluate_AdaTPNet.py --prefix std --dataset_name tgbl-comment  --gpu 0 --load_best_configs --use_random_projection --tpnet_prefix std --selector_prefix std
python evaluate_AdaTPNet.py --prefix std --dataset_name tgbl-flight  --gpu 0 --load_best_configs --use_random_projection --tpnet_prefix std --selector_prefix std