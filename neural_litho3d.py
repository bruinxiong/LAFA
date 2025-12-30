import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '.99'
os.environ['JAX_TRACEBACK_FILTERING'] = 'off'

from utils.distributed import setup_distributed_jax, get_rank, get_world_size
cfg, logger = setup_distributed_jax()

import jax
import jax.numpy as jnp
import numpy as np
import hydra
import matplotlib.pyplot as plt
import orbax.checkpoint as ocp
from skimage.metrics import normalized_root_mse
from apps.lithography import fit_neural_litho_kernel_3d
from omegaconf import DictConfig, OmegaConf
from os.path import join
from scalax.utils import JaxRNG
from utils.setup import hydra_init
from utils.metrics import peak_signal_noise_ratio
from scipy.io import loadmat, savemat
from utils import resize_right
from networks.neural_litho import D2FNet3D

jax.config.update("jax_enable_x64", True)  # 64-bit precision must be enabled even if you use float32! (potential bug in JAX complex64 if x64 is not enabled)
# jax.config.update("jax_disable_jit", True)


@hydra.main(version_base=None, config_path="conf/neural_litho3d", config_name="config")
def main(cfg: DictConfig = OmegaConf.create()):
    JaxRNG.init_global_rng(cfg.seed)
    key = JaxRNG.next_rng()
    logger.bind(with_file=True).debug(key)
    hydra_init(cfg, logger)
    model_cfg = cfg.model_cfg
    evaluate_only = cfg.get('evaluate_only', False)
    
    data_path = 'datasets/neural_litho/graylitho_afm_measure/20250408/data.mat'
    key = 'afm_measures_fused'
    logger.bind(with_file=True).debug(f'loading train data from {data_path} ...')
    data = loadmat(data_path)
    num_train = 10
    designs_train = data['designs'][:num_train]
    measures_train = data[key][:num_train]
    
    designs_eval = data['designs'][num_train:]
    measures_eval = data[key][num_train:]
    
    shape = designs_eval.shape
    
    kernel_sizes = np.array(model_cfg.kernel_sizes)
    kernel_size = np.sum(kernel_sizes[1:] // 2 * 2) + kernel_sizes[0]
    logger.bind(with_file=True).debug(f'neural litho kernel equivalent size: {kernel_size}')
    
    interp_method = getattr(resize_right.interp_methods, cfg.model_cfg.resample_method)
    measures_eval = resize_right.resize(measures_eval, out_shape=(shape[0], shape[-2] * model_cfg.scale_factor, shape[-1] * model_cfg.scale_factor), interp_method=interp_method)
    # afm_measures_eval = crop_center(afm_measures_eval, ((shape[-2] - kernel_size // 2 * 2) * model_cfg.scale_factor, (shape[-1] - kernel_size // 2 * 2) * model_cfg.scale_factor))
    logger.bind(with_file=True).debug(f'measures_eval.min: {measures_eval.min()}, measures_eval.max: {measures_eval.max()}')
    
    shape = designs_train.shape
    measures_train = resize_right.resize(measures_train, out_shape=(shape[0], shape[-2] * model_cfg.scale_factor, shape[-1] * model_cfg.scale_factor), interp_method=interp_method)
    # measures_train = crop_center(measures_train, ((shape[-2] - kernel_size // 2 * 2) * model_cfg.scale_factor, (shape[-1] - kernel_size // 2 * 2) * model_cfg.scale_factor))    
    
    logger.bind(with_file=True).debug(f'measures_train.min: {measures_train.min()}, measures_train.max: {measures_train.max()}')
    
    # fuse train and eval data
    if cfg.opt_cfg.merge_eval:
        designs_train = np.concatenate([designs_train, designs_eval], axis=0)
        measures_train = np.concatenate([measures_train, measures_eval], axis=0)
        logger.bind(with_file=True).debug(f'fusing train and eval data at train stage')

    if not evaluate_only:
        model, params = fit_neural_litho_kernel_3d(designs_train, measures_train, cfg.model_cfg, cfg.opt_cfg, cfg.log_cfg, verbose=True)
    else:
        model = D2FNet3D(features=model_cfg.features, kernel_sizes=model_cfg.kernel_sizes, upsample_ratio=model_cfg.scale_factor)
        # ckpt_dir = os.path.abspath(f"experiments/neural_litho3d/2025-02-20/u4_x10_b5_it3k_aug2_linear_14-13-39/ckpt")
        ckpt_dir = os.path.abspath(cfg.log_cfg.ckpt_dir)
        mngr = ocp.CheckpointManager(ckpt_dir)
        params = model.init(jax.random.key(0), jnp.ones((1, 24, 24, 1)))
        params = mngr.restore(mngr.latest_step(), args=ocp.args.StandardRestore(params))
        logger.bind(with_file=True).debug(f'Loading neural lithography model from {ckpt_dir}')
    
    preds = model.apply(params, designs_eval[..., None])[..., 0]
    preds = preds - preds.mean() + measures_eval.mean()
    res_psnr = peak_signal_noise_ratio(measures_eval, preds)
    nrmse = normalized_root_mse(measures_eval, preds)
    logger.bind(with_file=True).debug(f'PSNR (Eval): {res_psnr.mean():.2f} dB')
    logger.bind(with_file=True).debug(f'NRMSE (Eval): {nrmse:.4f}')

    logger.debug(f'save preds: {preds.shape} ...')
    os.makedirs(join(cfg.log_cfg.ckpt_dir, 'results'), exist_ok=True)
    savemat(join(cfg.log_cfg.ckpt_dir, 'results', 'preds.mat'), {'preds': preds, 'measures': measures_eval, 'designs': designs_eval})
    

if __name__ == '__main__':
    main()
