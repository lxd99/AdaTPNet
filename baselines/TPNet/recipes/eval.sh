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


# code for evaluating memory-only TPNet_sNet
python evaluate_TPNet_sNet.py --prefix std --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --use_random_projection --tpnet_prefix std --snet_prefix std
python evaluate_TPNet_sNet.py --prefix std --dataset_name tgbl-coin  --gpu 0 --load_best_configs --use_random_projection --tpnet_prefix std --snet_prefix std
python evaluate_TPNet_sNet.py --prefix std --dataset_name tgbl-comment  --gpu 0 --load_best_configs --use_random_projection --tpnet_prefix std --snet_prefix std
python evaluate_TPNet_sNet.py --prefix std --dataset_name tgbl-flight  --gpu 0 --load_best_configs --use_random_projection --tpnet_prefix std --snet_prefix std