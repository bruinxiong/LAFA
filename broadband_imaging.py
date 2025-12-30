import os
from os.path import join
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '.99'
os.environ['JAX_TRACEBACK_FILTERING'] = 'off'
os.environ['NCCL_TIMEOUT'] = '10000'
os.environ['XLA_FLAGS'] = '--xla_gpu_autotune_level=0'

from utils.distributed import setup_distributed_jax, get_rank, get_world_size
cfg, logger = setup_distributed_jax()

import numpy as np
import jax
import jax.numpy as jnp
import hydra
import matplotlib.pyplot as plt
from dataclasses import replace
from omegaconf import DictConfig, OmegaConf
from scalax.sharding import MeshShardingHelper
from scalax.utils import JaxRNG
from apps.imaging_psf_engineering import invariant_psf_engineering_randomized
from functional.propagation import PropagationConfig
from utils.setup import wandb_init, hydra_init, setup_distributed_fft

jax.config.update("jax_enable_x64", True)  # 64-bit precision must be enabled even if you use float32! (potential bug in JAX complex64 if x64 is not enabled)
# jax.config.update("jax_disable_jit", True)


@hydra.main(version_base=None, config_path="conf/psf_opt", config_name="config")
def main(cfg: DictConfig = OmegaConf.create()):
    JaxRNG.init_global_rng(cfg.seed)
    hydra_init(cfg, logger)
    
    no_wandb = cfg.log_cfg.no_wandb
    if get_rank() == 0 and not no_wandb:
        logger.bind(with_file=True).debug(f'init wandb ...' )
        wandb_init(cfg)
    
    # mesh = MeshShardingHelper([1, 1, 1, 1, 1, -1], ['zo', 'wvl', 'angle', 'zi', 'polar', 'tp'])
    # mesh = MeshShardingHelper([1, 2, 2, 1, 1, 1], ['zo', 'wvl', 'angle', 'zi', 'polar', 'tp'])
    mesh = MeshShardingHelper([1, -1, 1, 1, 1, 1], ['zo', 'wvl', 'angle', 'zi', 'polar', 'tp'])
    # mesh = MeshShardingHelper([1, 2, 1, 1, 1, 2], ['zo', 'wvl', 'angle', 'zi', 'polar', 'tp'])
    
    D_fft2d, D_ifft2d = setup_distributed_fft(mesh, logger=logger)
    
    dtype = jnp.float32
    ny = cfg.prop_cfg.ny
    dy = cfg.prop_cfg.dy
    wvl_nominal = cfg.doe_cfg.wvl_nominal
    R = jnp.floor(ny / 2) * dy
    r = jnp.arange(0, jnp.ceil(ny / 2), dtype=dtype) * dy
    ks = jnp.pi * 2 / wvl_nominal
    
    prop_cfg = PropagationConfig(**cfg.prop_cfg, fft_func=D_fft2d, ifft_func=D_ifft2d, dtype=dtype)
    
    key_eval = jax.random.PRNGKey(cfg.seed_eval)
    # wvl_eval = uniform_sampling(key_eval, (400e-9, 700e-9, 30), dtype=dtype)
    # wvl_eval = jnp.linspace(400e-9, 710e-9, 32, dtype=dtype)
    # wvl_eval = jnp.arange(400, 701, 1, dtype=dtype) * 1e-9
    # wvl_eval = jnp.arange(400, 701, 10, dtype=dtype) * 1e-9
    wvl_eval = jnp.arange(410, 701, 10, dtype=dtype) * 1e-9
    
    # wvl_eval = jnp.sort(jnp.concatenate([jnp.array([wvl_nominal], dtype=dtype), wvl_eval]))
    # theta_eval = jnp.array([0, 5], dtype=dtype) / 180 * (jnp.pi)
    theta_eval = jnp.array([0], dtype=dtype) / 180 * (jnp.pi)
    phi_eval = jnp.zeros_like(theta_eval)  # because of the radial symmetry
    # zo_eval = jnp.array([1], dtype=dtype)
    zo_eval = jnp.inf
    
    # prop_cfg = replace(prop_cfg, theta=theta_eval)
    
    prop_cfg_eval = replace(prop_cfg, **cfg.prop_cfg_eval, wvl=wvl_eval, theta=theta_eval, phi=phi_eval, zo=zo_eval)
    
    logger.bind(with_file=True).debug(f'prop_cfg: {prop_cfg.summary()}' )
    logger.bind(with_file=True).debug(f'prop_cfg_eval: {prop_cfg_eval.summary()}' )
    logger.bind(file_only=True).debug(f'Wavelengths for evaluation: {wvl_eval}')
    
    logger.bind(with_file=True).debug(f'DOE modulation range: {cfg.doe_cfg.modulation_range_pi} pi')
    phase_range = cfg.doe_cfg.modulation_range_pi * jnp.pi

    doe_cfg = cfg.doe_cfg
    maxval = phase_range if doe_cfg.repr == 'phase' else 1
    
    if doe_cfg.repr_model == 'polynomial':
        doe_init = jnp.zeros(doe_cfg.num_params, dtype=dtype)
        doe_init = doe_init.at[1].set(-ks / (2 * prop_cfg.zi.item()) * R**2 / (jnp.pi*2) * maxval)
    elif doe_cfg.repr_model == 'free_1d':
        doe_init = - ks * r**2 / (2 * prop_cfg.zi.item()) / (jnp.pi*2) * maxval
        # coefficients = jnp.array([-822.20953, -1344.1287, -30.804544, 100.62198, 133.40536, 107.50778, 58.283684, 8.061968, -31.651443, -56.155922, -64.4618, -57.375248, -36.449757, -3.4777813, 39.732914, 91.44416], dtype=dtype)  # 2500 r6 f8
        # coefficients = coefficients / (jnp.pi * 2) * maxval
        # x = jnp.linspace(0, 1, int(jnp.floor(ny / 2)), dtype=dtype)
        # phase_vec = jnp.zeros_like(r)
        # for i, coef in enumerate(coefficients, start=1):
            # phase_vec += coef * (x ** i)
        # doe_init = phase_vec
    elif doe_cfg.repr_model == 'edof':
        doe_init = {}
        doe_radial = jnp.zeros(doe_cfg.num_params, dtype=dtype)
        doe_radial = doe_radial.at[0].set(-ks / (2 * prop_cfg.zi.item()) * R**2 / (jnp.pi*2) * maxval)
        doe_init['radial'] = doe_radial
        # doe_init['radial'] = jnp.array([-35.667995, -252.7464, 26.50152, 29.603539, 22.559555, 12.961055, 4.281721, -2.2422714, -6.374841, -8.2719, -8.21522, -6.5032754, -3.4113934, 0.8198451, 5.9849935, 11.910352], dtype=dtype)
        doe_init['odd_poly_x'] = jnp.zeros(7, dtype=dtype)
        doe_init['odd_poly_y'] = jnp.zeros(7, dtype=dtype)
    else:
        raise NotImplementedError(f"DOE profile model '{doe_cfg.repr_model}' is not implemented.")
    
    # logger.bind(with_file=True).debug(f'init: {doe_init.shape} {doe_init[:100]}')
    logger.bind(with_file=True).debug(f'init: {doe_init}')

    psf_eval_np, doe_profile = invariant_psf_engineering_randomized(
        mesh=mesh,
        prop_cfg=prop_cfg,
        prop_cfg_eval=prop_cfg_eval,
        doe_cfg=cfg.doe_cfg,
        opt_cfg=cfg.opt_cfg,
        log_cfg=cfg.log_cfg,
        doe_init=doe_init,
        evaluate_only=cfg.get('evaluate_only', False),
        verbose=(get_rank() == 0),
    )
    
    doe_profile = doe_profile % maxval
    
    if get_rank() == 0:
        # logger.bind(file_only=True).debug(f'Save PSF to {join(cfg.log_cfg.ckpt_dir, "psf_eval.npy")}')
        # np.save(join(cfg.log_cfg.ckpt_dir, 'psf_eval.npy'), psf_eval_np)
        np.savez(join(cfg.log_cfg.ckpt_dir, 'doe_profile.npz'), doe_profile=doe_profile, scale=prop_cfg.dx / 1e-6)

        _, axes = plt.subplots(1, 1, figsize=(10, 10))
        profile_cmap = 'gray'
        im = axes.imshow(doe_profile, vmin=0, vmax=maxval, cmap=profile_cmap)
        axes.set_xticks([])
        axes.set_yticks([])
        plt.colorbar(im, ax=axes)
        axes.set_title(f'DOE profile')
        plt.savefig(join(cfg.log_cfg.ckpt_dir, 'doe_profile.pdf'), bbox_inches='tight')
        plt.clf()


if __name__ == '__main__':
    main()
