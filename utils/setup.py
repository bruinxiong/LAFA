"""Experiment setup utilities: XLA flags, distributed FFT, Hydra/W&B init, and sampling helpers."""
import sys
import os
import jax
import jax.numpy as jnp
import wandb
import socket
import hydra
import shutil
from os.path import join
from omegaconf import OmegaConf, DictConfig
from scalax.sharding import MeshShardingHelper
from utils.shardings import S, get_mesh_dim_by_name, get_mesh_dims
from utils.distributed import get_rank
from utils.dfft import dfft_factory
from scipy.interpolate import interp1d
from utils.misc import read_laser_profile


def set_XLA_flags_gpu():
    """Set recommended XLA GPU flags for performance."""
    flags = os.environ.get("XLA_FLAGS", "")
    flags += (
        "--xla_gpu_enable_triton_softmax_fusion=true "
        "--xla_gpu_triton_gemm_any=false "
        "--xla_gpu_enable_async_collectives=true "
        "--xla_gpu_enable_latency_hiding_scheduler=true "
        "--xla_gpu_enable_highest_priority_async_stream=true "
    )
    os.environ["XLA_FLAGS"] = flags


def setup_distributed_fft(mesh: MeshShardingHelper, logger=None):
    """Select and wrap FFT implementations based on mesh partitioning.

    Args:
        mesh (MeshShardingHelper): sharding helper.
        logger (Optional[Logger]): optional logger.

    Returns:
        Tuple[Callable, Callable]: `(D_fft2d, D_ifft2d)`.
    """
    dp_zo_dim, dp_wvl_dim, dp_angle_dim, dp_zi_dim, dp_polar_dim, tp_dim = get_mesh_dims(mesh)
    dp_dim = max(dp_zo_dim, dp_wvl_dim, dp_angle_dim, dp_zi_dim, dp_polar_dim)
    
    if logger is not None: logger.bind(with_file=True).debug(f'dp_zo_dim: {dp_zo_dim}, dp_wvl_dim: {dp_wvl_dim}, dp_angle_dim: {dp_angle_dim}, dp_zi_dim: {dp_zi_dim}, dp_polar_dim: {dp_polar_dim}, tp_dim: {tp_dim}')
    
    if dp_dim > 1 and tp_dim == 1:
        D_fft2d, D_ifft2d = dfft_factory(S.pspecs_dp_input_y, None, S.pspecs_dp, None, basis_2d=True)
        D_fft2d = mesh.sjit(D_fft2d, in_shardings=S.pspecs_dp_input_y, out_shardings=S.pspecs_dp_input_x)
        D_ifft2d = mesh.sjit(D_ifft2d, in_shardings=S.pspecs_dp, out_shardings=S.pspecs_dp)
        if logger is not None: logger.bind(with_file=True).debug(f'Setup distributed FFT with 2D-basis.')
    elif tp_dim > 1:
        D_fft2d, D_ifft2d = dfft_factory(S.pspecs_dp_input_y, S.pspecs_dp_input_x, S.pspecs_dp_x, S.pspecs_dp_y, basis_2d=False)
        D_fft2d = mesh.sjit(D_fft2d, in_shardings=S.pspecs_dp_input_y, out_shardings=S.pspecs_dp_input_x)
        D_ifft2d = mesh.sjit(D_ifft2d, in_shardings=S.pspecs_dp_x, out_shardings=S.pspecs_dp_y)
        if logger is not None: logger.bind(with_file=True).debug(f'Setup distributed FFT with 1D-basis.')
    elif dp_dim == 1 and tp_dim == 1:
        D_fft2d = jnp.fft.fft2
        D_ifft2d = jnp.fft.ifft2
        if logger is not None: logger.bind(with_file=True).debug(f'Use normal FFT.')
    return D_fft2d, D_ifft2d


def hydra_init(cfg: DictConfig, logger) -> None:
    """Initialize Hydra logging files and checkpoint directory.

    Args:
        cfg (DictConfig): config with `log_cfg` and `resume_from`.
        logger (Logger): logger to configure.
    """
    if cfg.resume_from is not None:
        shutil.copytree(cfg.resume_from, cfg.log_cfg.ckpt_dir, dirs_exist_ok=True)
    os.makedirs(cfg.log_cfg.ckpt_dir, exist_ok=True)

    hydra_path = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    format = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <4} {extra[id]}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    logger.add(join(hydra_path, "debug.log"), level="DEBUG", format=format, 
               filter=lambda record: record["level"].name == "DEBUG" and (record["extra"].get("file_only", False) or record["extra"].get("with_file", False)),
               colorize=False, backtrace=True, diagnose=True, enqueue=True)

    logger.add(join(hydra_path, "error.log"), level="ERROR", format=format, 
            filter=lambda record: record["level"].name == "ERROR" and (record["extra"].get("file_only", False) or record["extra"].get("with_file", False)),
            colorize=False, backtrace=True, diagnose=True, enqueue=True)
    
    if get_rank() == 0:
        logger.add(join(hydra_path, f"main.log"), level="INFO", format='{message}', 
                   filter=lambda record: record["level"].name == "INFO" and (record["extra"].get("file_only", False) or record["extra"].get("with_file", False)), 
                   colorize=False, backtrace=True, diagnose=True, enqueue=True)
    logger.info(f'EXP DIR: {hydra_path}')
    command = '\n' + ' '.join(sys.argv[1:])
    logger.bind(file_only=True).debug(f'command: {command}')        
    
    
def wandb_init(cfg: DictConfig):
    """Initialize Weights & Biases run with config.

    Args:
        cfg (DictConfig): configuration containing logging fields.
    """
    os.environ['WANDB_DIR'] = cfg.log_cfg.wandb_dir
    wandb.init(
        project='LDOM',
        group=cfg.exp_group,
        name=f'{cfg.output_dir}',
        notes=f'{socket.gethostname()}: {cfg.exp_desc}',
        id=cfg.log_cfg.wandb_id,
        save_code=True,
        config=OmegaConf.to_container(cfg, resolve=True),
        resume='allow',
    )
    os.makedirs(join(cfg.log_cfg.wandb_dir, 'wandb'), exist_ok=True)
    

def uniform_sampling(key, min_max_nums, dtype=jnp.float32):
    """Sample values uniformly within intervals partitioning the range.

    Args:
        key (jax.random.PRNGKey): RNG key.
        min_max_nums (Tuple[float, float, int]): `(start, end, num_samples)`.
        dtype (jnp.dtype): dtype.

    Returns:
        jnp.ndarray: sampled values, shape `(num_samples,)`.
    """
    # Define the range and number of samples
    start_nm, end_nm, num_samples = min_max_nums
    step = (end_nm - start_nm) / num_samples
    # Generate the intervals
    intervals = jnp.linspace(start_nm, end_nm, num_samples, endpoint=False, dtype=dtype)
    # Sample one value from each interval
    samples = (intervals + jax.random.uniform(key, shape=(num_samples,), dtype=dtype) * step)
    return samples


def sample_prop_cfg(key, prop_cfg, opt_cfg, fixed_wvls=None):
    """Sample propagation configuration values from optimization ranges.

    Args:
        key (jax.random.PRNGKey): RNG key.
        prop_cfg (PropagationConfig): propagation config to modify.
        opt_cfg (DictConfig): optimization ranges for parameters.
        fixed_wvls (Optional[jnp.ndarray]): pre-fixed wavelengths to include.

    Returns:
        PropagationConfig: updated config with sampled arrays.
    """
    dtype = prop_cfg.dtype
    
    wvls_min_max_nums = (opt_cfg.wvl.min, opt_cfg.wvl.max, opt_cfg.wvl.num_samples)
    theta_min_max_nums = (opt_cfg.theta.min, opt_cfg.theta.max, opt_cfg.theta.num_samples)
    phi_min_max_nums = (opt_cfg.phi.min, opt_cfg.phi.max, opt_cfg.phi.num_samples)
    fnumber_min_max_nums = (opt_cfg.f_number.min, opt_cfg.f_number.max, opt_cfg.f_number.num_samples)
    
    laser_profile = getattr(opt_cfg.wvl, 'laser_profile', None)
    if laser_profile is not None:
        x, y = read_laser_profile(laser_profile.path, dtype=dtype)
        x_thr = x[y > laser_profile.intensity_threadhold]
        y_thr = y[y > laser_profile.intensity_threadhold] # ignore unimportant wavelengths
        interpolator = interp1d(x_thr, y_thr, kind=laser_profile.interp_type, fill_value='extrapolate')
        shape = (opt_cfg.wvl.num_samples,)
        wvls = jnp.sort(jax.random.choice(key, x_thr, shape=shape, replace=False, p=y_thr / y_thr.sum()))
        wvls = wvls + jax.random.normal(key, shape=shape) * laser_profile.wvl_std
        wvl_intensity_profile = interpolator(wvls) * (1 + jax.random.normal(key+1, shape=shape) * laser_profile.intensity_ratio_std)
        
        # wvls = np.sort(np.random.choice(x_thr, size=shape, replace=False, p=y_thr / y_thr.sum()))
        # wvls = wvls + np.random.normal(size=shape) * laser_profile.wvl_std
        # wvl_intensity_profile = interpolator(wvls) * (1 + np.random.normal(size=shape) * laser_profile.intensity_ratio_std)
    else:
        if fixed_wvls is not None:
            wvls = uniform_sampling(key, (opt_cfg.wvl.min, opt_cfg.wvl.max, opt_cfg.wvl.num_samples-len(fixed_wvls)), dtype=dtype)
            wvls = jnp.sort(jnp.concatenate([fixed_wvls, wvls]))
        else:
            wvls = uniform_sampling(key, wvls_min_max_nums, dtype=dtype)

        wvl_intensity_profile = jnp.ones_like(wvls)
    
    theta = uniform_sampling(key+1, theta_min_max_nums, dtype=dtype)
    phi = uniform_sampling(key+2, phi_min_max_nums, dtype=dtype)
    f_number = uniform_sampling(key+3, fnumber_min_max_nums, dtype=dtype)

    # if get_rank() == 0: import ipdb; ipdb.set_trace()
    # sync_global_devices('stop')

    if opt_cfg.zo is None:
        zo = jnp.inf
    else:
        zo = uniform_sampling(key+3, (opt_cfg.zo.min, opt_cfg.zo.max, opt_cfg.zo.num_samples), dtype=dtype)
        zo = zo.reshape(-1, 1, 1, 1, 1, 1, 1)
    
    wvls = wvls.reshape(1, -1, 1, 1, 1, 1, 1)
    wvl_intensity_profile = wvl_intensity_profile.reshape(1, -1, 1, 1, 1, 1, 1)
    theta = theta.reshape(1, 1, -1, 1, 1, 1, 1)
    phi = phi.reshape(1, 1, -1, 1, 1, 1, 1)
    f_number = f_number.reshape(1, 1, 1, -1, 1, 1, 1)
    prop_cfg.wvl = wvls
    prop_cfg.theta = theta
    prop_cfg.phi = phi
    prop_cfg.zo = zo
    prop_cfg.wvl_intensity_profile = wvl_intensity_profile
    prop_cfg.f_number = f_number

    return prop_cfg
