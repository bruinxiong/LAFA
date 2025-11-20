# import matplotlib
# matplotlib.use('TkAgg')

import sys
import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '.99'
os.environ['JAX_TRACEBACK_FILTERING'] = 'off'
os.environ['XLA_FLAGS'] = '--xla_gpu_autotune_level=0'

from utils.distributed import setup_distributed_jax, get_rank
cfg, logger = setup_distributed_jax()

import jax
import jax.numpy as jnp
import numpy as np
import hydra
import matplotlib.pyplot as plt
from dataclasses import replace
from PIL import Image
from omegaconf import DictConfig, OmegaConf
from os.path import join
from scalax.sharding import MeshShardingHelper
from scalax.utils import JaxRNG
from apps.holography import optimize_hologram
from functional.propagation import PropagationConfig
from utils.setup import wandb_init, hydra_init, setup_distributed_fft
from utils.plots import PIL_center_crop, PIL_scale_short_side
from utils.misc import read_laser_profile
from utils.metrics import npsnr


Image.MAX_IMAGE_PIXELS = None

jax.config.update("jax_enable_x64", True)  # 64-bit precision must be enabled even if you use float32! (potential bug in JAX complex64 if x64 is not enabled)


@hydra.main(version_base=None, config_path="conf/holo2d", config_name="config")
def main(cfg: DictConfig = OmegaConf.create()):
    JaxRNG.init_global_rng(cfg.seed)
    key = JaxRNG.next_rng()
    logger.bind(with_file=True).debug(key)
    
    hydra_init(cfg, logger)

    no_wandb = cfg.log_cfg.no_wandb
    if get_rank() == 0 and not no_wandb:
        logger.bind(with_file=True).debug(f'init wandb ...' )
        wandb_init(cfg)
        
    dtype = jnp.float32    
    phase_range = cfg.doe_cfg.modulation_range_pi * jnp.pi
    
    mesh = MeshShardingHelper([1, 1, 1, 1, 1, -1], ['zo', 'wvl', 'angle', 'zi', 'polar', 'tp'])
    D_fft2d, D_ifft2d = setup_distributed_fft(mesh, logger=logger)
    prop_cfg = PropagationConfig(**cfg.prop_cfg, fft_func=D_fft2d, ifft_func=D_ifft2d, dtype=dtype)
    
    if cfg.opt_cfg.target_type == 'image':
        imgpath = cfg.opt_cfg.target_path
        img = Image.open(imgpath).convert('L')
        img = PIL_scale_short_side(img, min(prop_cfg.nx_downscaled, prop_cfg.ny_downscaled))
        img = PIL_center_crop(img, prop_cfg.nx_downscaled, prop_cfg.ny_downscaled)
        target = jnp.array(img, dtype=dtype) / 255.
    elif cfg.opt_cfg.target_type == 'array':
        target = jnp.array(np.load(cfg.opt_cfg.target_path)['target'], dtype=dtype)
    else:
        raise NotImplementedError(f'Unknown target type: {cfg.opt_cfg.target_type}')
        
    if get_rank() == 0:
        if cfg.opt_cfg.target_type == 'array':
            plt.imshow(target, cmap='gray', extent=[0, prop_cfg.Ly*1e6, 0, prop_cfg.Lx*1e6])
            plt.colorbar(label='Intensity')
            plt.xlabel("x [µm]")
            plt.ylabel("y [µm]")
            plt.title("Beam Intensity Profile (Physical Units)")
            plt.savefig(join(cfg.log_cfg.ckpt_dir, 'target.png'), bbox_inches='tight')
            plt.close()
        if cfg.opt_cfg.target_type == 'image':
            img.save(join(cfg.log_cfg.ckpt_dir, 'target.png'))    
    
    shape = prop_cfg.shape_downscaled[-2:]
    pady = (shape[0] - target.shape[-2]) // 2
    pady = (pady, pady)
    padx = (shape[1] - target.shape[-1]) // 2
    padx = (padx, padx)
    target = np.pad(target, (pady, padx), mode='constant', constant_values=0)
    logger.bind(with_file=True).debug(f'target.shape: {target.shape}')
    
    key_eval = jax.random.PRNGKey(cfg.seed_eval)
    
    laser_profile = getattr(cfg.opt_cfg.wvl, 'laser_profile', None)
    if laser_profile is None:
        # wvl_eval = uniform_sampling(key_eval, (cfg.opt_cfg.wvl.min, cfg.opt_cfg.wvl.max, 10), dtype=dtype)
        wvl_eval = prop_cfg.wvl
        wvl_eval_intensity_profile = jnp.ones_like(wvl_eval)
    else:
        logger.bind(with_file=True).debug(f'Using laser profile: {laser_profile.path}')
        x, y = read_laser_profile(laser_profile.path, dtype=dtype)
        
        wvl_eval = x[y > laser_profile.intensity_threadhold / 1]
        wvl_eval_intensity_profile = y[y > laser_profile.intensity_threadhold / 1]
        
        if get_rank() == 0:
            _, axes = plt.subplots(1, 1)
            plt.plot(x, y)
            plt.plot(wvl_eval, wvl_eval_intensity_profile, 'o')
            plt.vlines(wvl_eval, ymin=0, ymax=wvl_eval_intensity_profile, color='blue', linestyle='-', linewidth=2)
            axes.set_title(f'Laser Profile')
            plt.savefig(join(cfg.log_cfg.ckpt_dir, 'laser_profile.png'), bbox_inches='tight')
            plt.clf()
        
    prop_cfg_eval = PropagationConfig(**cfg.prop_cfg, fft_func=D_fft2d, ifft_func=D_ifft2d, dtype=dtype)
    prop_cfg_eval = replace(prop_cfg_eval, **cfg.prop_cfg_eval, wvl=wvl_eval, wvl_intensity_profile=wvl_eval_intensity_profile)
    
    logger.bind(with_file=True).debug(f'prop_cfg: {prop_cfg.summary()}' )
    logger.bind(with_file=True).debug(f'prop_cfg_eval: {prop_cfg_eval.summary()}' )
    logger.bind(file_only=True).debug(f'Wavelengths for evaluation: {wvl_eval.shape} {wvl_eval}')
    logger.bind(file_only=True).debug(f'Wavelength intensities for evaluation: {wvl_eval_intensity_profile}')

    logger.bind(with_file=True).debug(f'init: {cfg.opt_cfg.init}')
    
    maxval = phase_range if cfg.doe_cfg.repr == 'phase' else 1
    if cfg.opt_cfg.init == 'random':
        hologram = jax.random.uniform(key, (prop_cfg.ny, prop_cfg.nx), minval=0, maxval=maxval, dtype=dtype)
    elif cfg.opt_cfg.init == 'constant':
        hologram = jnp.zeros((prop_cfg.ny, prop_cfg.nx), dtype=dtype) + 0.5
    else:
        # raise NotImplementedError(f'Unknown init type: {cfg.opt_cfg.init}')
        init_path = cfg.opt_cfg.init
        hologram = jnp.array(np.load(init_path)['doe_profile'], dtype=dtype)
        hologram = jax.image.resize(hologram, (prop_cfg.ny, prop_cfg.nx), method='nearest', antialias=False)

    holoimgs, doe_profile = optimize_hologram(
        mesh, target, prop_cfg=prop_cfg, prop_cfg_eval=prop_cfg_eval, 
        doe_cfg=cfg.doe_cfg, opt_cfg=cfg.opt_cfg, log_cfg=cfg.log_cfg, 
        params_init=hologram, verbose=(get_rank() == 0), evaluate_only=cfg.get('evaluate_only', False))

    doe_profile = doe_profile % maxval
    
    if get_rank() == 0:
        # intensity_cmap = 'gray' if cfg.opt_cfg.target_type == 'image' else 'hot'
        intensity_cmap = 'gray'
        profile_cmap = 'gray'
        holoimg_avg = (holoimgs * wvl_eval_intensity_profile.reshape(-1, 1, 1)).sum(axis=0) / wvl_eval_intensity_profile.sum()
        res_psnr = npsnr(target, holoimg_avg)
        
        logger.bind(with_file=True).debug(f'{holoimgs.shape} {holoimg_avg.dtype}')
        logger.bind(with_file=True).debug(f'Overall Intensity: {holoimg_avg.sum()}')
        
        if cfg.opt_cfg.target_type == 'array':
            logger.bind(with_file=True).debug(f'Overall Intensity at spots: {(holoimg_avg * target).sum()}')            
            spots = holoimg_avg[target > 0.9]
            cv = spots.std() / spots.mean()
            logger.bind(with_file=True).debug(f'Overall Coefficient of variation at spots: {cv}')
        
        logger.bind(with_file=True).debug(f'PSNR: {res_psnr:.3f} dB')
        
        np.savez(join(cfg.log_cfg.ckpt_dir, 'doe_profile.npz'), doe_profile=doe_profile, scale=prop_cfg.dx / 1e-6)
        # anchors = data_range / 2**jnp.arange(1, cfg.doe_cfg.bit_depth+1, dtype=prop_cfg.dtype)[..., None, None]
        # doe_profile = doe.quantize_phase(doe_profile, anchors, data_range)
        # np.savez(join(cfg.log_cfg.ckpt_dir, 'phase_nominal_quantized.npz'), phase=doe_profile, scale=prop_cfg.dx / 1e-6)
        
        _, axes = plt.subplots(1, 1)
        im = axes.imshow(doe_profile, vmin=0, vmax=maxval, cmap=profile_cmap)
        axes.set_xticks([])
        axes.set_yticks([])
        plt.colorbar(im, ax=axes)
        axes.set_title(f'DOE profile')
        plt.savefig(join(cfg.log_cfg.ckpt_dir, 'doe_profile.png'), bbox_inches='tight')
        plt.clf()

        _, axes = plt.subplots(1, 2, figsize=(15, 10))
        
        if cfg.opt_cfg.target_type == 'array':
            holoimg_avg = holoimg_avg / holoimg_avg.max()
        else:
            holoimg_avg = holoimg_avg / holoimg_avg.mean() * target.mean()
            
        axes[0].imshow(holoimg_avg, vmin=0, vmax=1, cmap=intensity_cmap)
        axes[1].imshow(target, vmin=0, vmax=1, cmap=intensity_cmap)
        axes[0].set_title(f'Hologram ({res_psnr:.2f} dB)')
        axes[1].set_title('GT')
        plt.savefig(join(cfg.log_cfg.ckpt_dir, 'result_avg.png'), bbox_inches='tight')
        
        Image.fromarray(np.array((holoimg_avg / holoimg_avg.max() * 255)).astype(np.uint8)).save(join(cfg.log_cfg.ckpt_dir, 'holo_avg.png'))
        
        psnrs = [npsnr(target, holoimg_i) for holoimg_i in holoimgs]
        
        # np.savez(join(cfg.log_cfg.ckpt_dir, 'holoimgs.npz'), holoimgs=holoimgs, psnrs=psnrs, wvl_intensity_profile=wvl_eval_intensity_profile)
        
        if cfg.opt_cfg.target_type == 'array':
            holoimgs = holoimgs / holoimgs.max(axis=(-1, -2), keepdims=True)
        else:
            holoimgs = holoimgs / holoimgs.mean(axis=(-1, -2), keepdims=True) * target.mean()            

        # plot_multi_channel_tensor(holoimgs, int(np.ceil(holoimgs.shape[0] / 5)), vmin=0, vmax=1, 
        #                                 use_plotly=False, cmap=intensity_cmap, save_file_name=join(cfg.log_cfg.ckpt_dir, 'result_all.png'),
        #                                 sub_titles=[f'{wvl*1e9:.2f}nm - {psnr_i:.2f} dB' for wvl, psnr_i in zip(wvl_eval.squeeze(), psnrs)])

if __name__ == '__main__':
    main()
