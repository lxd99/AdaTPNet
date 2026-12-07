
# python examples/linkproppred/tgbl-dataset/TNCN.py --data tgbl-wiki --hop_num 2 --NCN_mode 2 \
# --num_neighbor 15 --mem_dim 184 --emb_dim 184 --num_epoch 20 --patience 5

(
    # python train_TNCN.py --prefix std --data tgbl-comment --gpu 2 --load_best_config --begin_run 1
    python train_TNCN.py --prefix std --data tgbl-flight --gpu 2 --load_best_config
)&
# (
#     python train_TNCN.py --prefix std --data tgbl-comment --gpu 2 --load_best_config
# ) &


# comment ~ 26h
# python evaluate_TNCN.py --prefix std --data tgbl-wiki --gpu 0 --load_best_config

python new_train_TNCN.py --prefix stop_param --data tgbl-comment --gpu 0 --load_best_config