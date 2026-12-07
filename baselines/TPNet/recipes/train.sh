
# code for training standard TPNet
python train_TPNet.py --prefix std --dataset_name tgbl-wiki  --gpu 0 --load_best_configs \
--patience 5 --num_epochs 30 --use_random_projection

python train_TPNet.py --prefix std --dataset_name tgbl-review  --gpu 0 --load_best_configs \
--patience 5 --num_epochs 30 --use_random_projection

python train_TPNet.py --prefix std --dataset_name tgbl-coin  --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection

python train_TPNet.py --prefix std --dataset_name tgbl-comment  --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection

python train_TPNet.py --prefix std --dataset_name tgbl-flight  --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection


# code for training memory-only TPNet
python train_TPNet.py --prefix simple --dataset_name tgbl-wiki  --gpu 0 --load_best_configs \
--patience 5 --num_epochs 30 --use_random_projection --not_embedding

python train_TPNet.py --prefix simple --dataset_name tgbl-review  --gpu 0 --load_best_configs \
--patience 5 --num_epochs 30 --use_random_projection --not_embedding

python train_TPNet.py --prefix simple --dataset_name tgbl-coin  --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection --not_embedding

python train_TPNet.py --prefix simple --dataset_name tgbl-comment  --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection --not_embedding

python train_TPNet.py --prefix simple --dataset_name tgbl-flight  --gpu 0 --load_best_configs \
--patience 1 --num_epochs 10 --use_random_projection --not_embedding

