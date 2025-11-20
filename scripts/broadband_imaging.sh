# Single-DOE broadband imaging

# please check the mesh defined in `broadband_imaging.py` to allocate the GPU assignment to different axes 
# by default, all GPUs are assigned to the wavelength (wvl) axis, amounting to data parallism along wavelength dimension.  
CUDA_VISIBLE_DEVICES=1,2 python -u broadband_imaging.py exp_name=bi_grid_1um_size_10mm_nearest_1x_eval_1x_r6_f8_poly16_20k_s2222_gv \
    seed=2222 prop_cfg.pad_factor=1 doe_cfg.upsample_method=nearest prop_cfg.upsample_ratio=1 prop_cfg.downsample_ratio=1 \
    prop_cfg.nx=10000 prop_cfg.dx=1e-6 prop_cfg.keep_padding=false opt_cfg.num_iters=20000 log_cfg.ckpt_interval=1000 \
    opt_cfg.wvl.num_samples=6 prop_cfg.f_number=8 doe_cfg.repr=grayvalue doe_cfg.repr_model=polynomial doe_cfg.num_params=16 \
    opt_cfg.loss_weight.consistency=10 opt_cfg.lr=1e-1 opt_cfg.end_lr=1e-4 opt_cfg.schedule=cosine log_cfg.no_wandb=true

# For fabrication-aware design, here we use the tiny neural lithography model to avoid excessive compute/memory requirement.
# You can adopt the more accurate model by using more GPU resources (as in our paper) 
CUDA_VISIBLE_DEVICES=1,2 python -u broadband_imaging.py exp_name=bi_grid_1um_size_10mm_neural_1x_eval_neural_1x_r6_f8_poly16_20k_s1111_gv \
    seed=1111 prop_cfg.pad_factor=1 doe_cfg.upsample_method=neural prop_cfg.upsample_ratio=1 prop_cfg.downsample_ratio=1 \
    prop_cfg.nx=10000 prop_cfg.dx=1e-6 prop_cfg.keep_padding=false opt_cfg.num_iters=20000 log_cfg.ckpt_interval=1000 \
    opt_cfg.wvl.num_samples=6 prop_cfg.f_number=8 doe_cfg.repr=grayvalue doe_cfg.repr_model=polynomial doe_cfg.num_params=16 \
    opt_cfg.loss_weight.consistency=10 opt_cfg.lr=1e-1 opt_cfg.end_lr=1e-4 opt_cfg.schedule=cosine \
    doe_cfg.neural_litho.ckpt_dir=experiments/neural_litho3d/2025-04-22/tiny/u1_x1_b5_it3k_aug_linear_zp_l1_f2_15-42-41/ckpt \
    doe_cfg.neural_litho.kernel_sizes=[3] doe_cfg.neural_litho.features=[2] log_cfg.no_wandb=true
