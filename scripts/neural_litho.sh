# Train a standard neural lithography model
CUDA_VISIBLE_DEVICES=1 python -u neural_litho3d.py exp_name=u1_x5_b5_it3k_aug model_cfg.scale_factor=5 opt_cfg.data_aug=true opt_cfg.batch_size=5 opt_cfg.num_iters=3000 model_cfg.resample_method=linear opt_cfg.merge_eval=false

# Train a tiny neural lithography model (to balance accuracy and compute complexity for large-scale designs)
CUDA_VISIBLE_DEVICES=1 python -u neural_litho3d.py exp_name=u1_x5_b5_it3k_aug_linear_zp_l1_f50 model_cfg.scale_factor=5 opt_cfg.data_aug=true opt_cfg.batch_size=5 opt_cfg.num_iters=3000 model_cfg.resample_method=linear model_cfg.kernel_sizes="[3]" model_cfg.features="[50]" opt_cfg.merge_eval=false

