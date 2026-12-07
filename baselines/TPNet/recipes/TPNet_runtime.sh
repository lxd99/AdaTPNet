#epochs 可以自己调整
python TPNet_runtime.py --prefix runtime_mask00 --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.0

python TPNet_runtime.py --prefix runtime_mask20 --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.2

python TPNet_runtime.py --prefix runtime_mask40 --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.4

python TPNet_runtime.py --prefix runtime_mask60 --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.6

python TPNet_runtime.py --prefix runtime_mask80 --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 0.8

python TPNet_runtime.py --prefix runtime_mask100 --dataset_name tgbl-wiki  --gpu 0 --load_best_configs --num_epochs 3 --use_random_projection --mask_ratio 1.0

