#epochs 可以自己调整
python TNCN_runtime.py --prefix runtime_mask00 --data tgbl-wiki --gpu 0 --load_best_config --mask_ratio 0.0 --num_epoch 3
python TNCN_runtime.py --prefix runtime_mask20 --data tgbl-wiki --gpu 0 --load_best_config --mask_ratio 0.2 --num_epoch 3
python TNCN_runtime.py --prefix runtime_mask40 --data tgbl-wiki --gpu 0 --load_best_config --mask_ratio 0.4 --num_epoch 3
python TNCN_runtime.py --prefix runtime_mask60 --data tgbl-wiki --gpu 0 --load_best_config --mask_ratio 0.6 --num_epoch 3
python TNCN_runtime.py --prefix runtime_mask80 --data tgbl-wiki --gpu 0 --load_best_config --mask_ratio 0.8 --num_epoch 3
python TNCN_runtime.py --prefix runtime_mask100 --data tgbl-wiki --gpu 0 --load_best_config --mask_ratio 1.0 --num_epoch 3