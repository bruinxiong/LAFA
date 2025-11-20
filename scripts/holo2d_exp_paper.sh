# Optimize computer-generated holograms under different settings:

# 1) the conventional design at 2 um-spacing grid
CUDA_VISIBLE_DEVICES=2 python -u holo2d.py exp_name=cat_grid_2um_size_3.6mm_nearest_1x_eval_1x_d1000_it3k_gv \
    doe_cfg.repr=grayvalue \
    prop_cfg.pad_factor=1 doe_cfg.upsample_method=nearest prop_cfg.upsample_ratio=1 prop_cfg.downsample_ratio=1 prop_cfg.nx=1800 prop_cfg.dx=2e-6 prop_cfg.keep_padding=false \
    opt_cfg.num_iters=3000 opt_cfg.lr=1e-2 log_cfg.no_wandb=True doe_cfg.depth_levels=1000 opt_cfg.randomize_start_iters=111110 opt_cfg.randomize_interval=100 opt_cfg.wvl.num_samples=3 \
    opt_cfg.wvl.laser_profile=null opt_cfg.loss_weight.energy=5e-3 \
    opt_cfg.target_path=datasets/pexels_selected/pexels-fran-arrotge-533902861-16491141.jpg

# 2) design with nearest upsampling in DOE plane at 200 nm-spacing grid (10x upsampling) that meets the Nyquist sampling theorem
CUDA_VISIBLE_DEVICES=2 python -u holo2d.py exp_name=cat_grid_2um_size_3.6mm_nearest_10x_eval_10x_d1000_it3k_gv \
    doe_cfg.repr=grayvalue \
    prop_cfg.pad_factor=1 doe_cfg.upsample_method=nearest prop_cfg.upsample_ratio=10 prop_cfg.downsample_ratio=1 prop_cfg.nx=1800 prop_cfg.dx=2e-6 prop_cfg.keep_padding=false \
    opt_cfg.num_iters=3000 opt_cfg.lr=1e-2 log_cfg.no_wandb=True doe_cfg.depth_levels=1000 opt_cfg.randomize_start_iters=111110 opt_cfg.randomize_interval=100 opt_cfg.wvl.num_samples=3 \
    opt_cfg.wvl.laser_profile=null opt_cfg.loss_weight.energy=5e-3 \
    opt_cfg.target_path=datasets/pexels_selected/pexels-fran-arrotge-533902861-16491141.jpg

# 3) design with neural (lithography) upsampling in DOE plane at 200 nm-spacing grid (10x upsampling)
CUDA_VISIBLE_DEVICES=2,3 python -u holo2d.py exp_name=cat_grid_2um_size_3.6mm_neural_10x_eval_10x_d1000_it3k_random_gv \
    doe_cfg.repr=grayvalue \
    prop_cfg.pad_factor=1 doe_cfg.upsample_method=neural prop_cfg.upsample_ratio=10 prop_cfg.nx=1800 prop_cfg.dx=2e-6 prop_cfg.keep_padding=false \
    opt_cfg.num_iters=3000 opt_cfg.lr=1e-2 log_cfg.no_wandb=True doe_cfg.depth_levels=1000 opt_cfg.randomize_start_iters=111110 opt_cfg.randomize_interval=100 opt_cfg.wvl.num_samples=3 \
    opt_cfg.wvl.laser_profile=null opt_cfg.loss_weight.energy=5e-3 opt_cfg.init=random \
    opt_cfg.target_path=datasets/pexels_selected/pexels-fran-arrotge-533902861-16491141.jpg


########################################################################### Test 


# evaluate the conventional design under the fabrication-aware setting 
CUDA_VISIBLE_DEVICES=2,3 python -u holo2d.py exp_name=cat_grid_2um_size_3.6mm_nearest_1x_eval_neural_10x_d1000_it3k_gv \
    doe_cfg.repr=grayvalue \
    prop_cfg.pad_factor=1 doe_cfg.upsample_method=neural prop_cfg.upsample_ratio=10 prop_cfg.downsample_ratio=1 prop_cfg.nx=1800 prop_cfg.dx=2e-6 prop_cfg.keep_padding=false \
    opt_cfg.num_iters=3000 opt_cfg.lr=1e-2 log_cfg.no_wandb=True doe_cfg.depth_levels=1000 opt_cfg.randomize_start_iters=111110 opt_cfg.randomize_interval=100 opt_cfg.wvl.num_samples=3 \
    opt_cfg.wvl.laser_profile=null opt_cfg.loss_weight.energy=5e-3 \
    opt_cfg.target_path=datasets/pexels_selected/pexels-fran-arrotge-533902861-16491141.jpg \
    ++evaluate_only=true resume_from=experiments/holo2d/2025-11-18/cat_grid_2um_size_3.6mm_nearest_1x_eval_1x_d1000_it3k_gv_16-40/ckpt


# evaluate the conventional design (with 10x nearest upsampling) under the fabrication-aware setting 
CUDA_VISIBLE_DEVICES=2 python -u holo2d.py exp_name=cat_grid_2um_size_3.6mm_nearest_10x_eval_neural_10x_d1000_it3k_gv \
    doe_cfg.repr=grayvalue \
    prop_cfg.pad_factor=1 doe_cfg.upsample_method=neural prop_cfg.upsample_ratio=10 prop_cfg.downsample_ratio=1 prop_cfg.nx=1800 prop_cfg.dx=2e-6 prop_cfg.keep_padding=false \
    opt_cfg.num_iters=3000 opt_cfg.lr=1e-2 log_cfg.no_wandb=True doe_cfg.depth_levels=1000 opt_cfg.randomize_start_iters=111110 opt_cfg.randomize_interval=100 opt_cfg.wvl.num_samples=3 \
    opt_cfg.wvl.laser_profile=null opt_cfg.loss_weight.energy=5e-3 \
    opt_cfg.target_path=datasets/pexels_selected/pexels-fran-arrotge-533902861-16491141.jpg \
    ++evaluate_only=true resume_from=experiments/holo2d/2025-05-15/cat_grid_2um_size_3.6um_nearest_8x_eval_8x_d1000_it3k_gv_22-43/ckpt

