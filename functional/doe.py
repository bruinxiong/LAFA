"""Diffractive Optical Element (DOE) utilities.
Provides quantization, spectrum mapping, and neural lithography-based upsampling
with JAX/Flax and Orbax checkpoints.
"""
import os
import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn
import orbax.checkpoint as ocp
from functools import partial
from scalax.sharding import MeshShardingHelper, PartitionSpec as P, FSDPShardingRule
from utils.shardings import S
from utils.distributed import logger
from omegaconf import DictConfig
from networks.neural_litho import D2FNet3D
from .quantization import quantize2mask, quantize
from .propagation import propagation_function_factory, PropagationConfig
from .repr import create_spatial_grid, get_profile_from_params


# material_data = {}
# material_data['wvl'] = [0.4,0.41,0.42,0.43,0.44,0.45,0.46,0.47,0.48,0.49,
#                         0.5,0.51,0.52,0.53,0.54,0.55,0.56,0.57,0.58,0.59,
#                         0.6,0.61,0.62,0.63,0.64,0.65,0.66,0.67,0.68,0.69,0.7]

# material_data['RI'] = [1.47012,1.46921,1.4683,1.46739,1.46648,1.46557,1.4649,
#                        1.46423,1.46356,1.4629,1.46233,1.46188,1.46143,1.46098,
#                        1.46053,1.46008,1.45969,1.4593,1.45891,1.45851,1.45804,
#                        1.45773,1.45742,1.45711,1.45682,1.45653,1.45628,1.45603,
#                        1.45579,1.45554,1.45529]


# Read refractive index data from CSV
# ri_path = 'datasets/Spectrum/RI/fused_silica.csv'
ri_path = 'datasets/Spectrum/RI/resin.csv'
logger.info(f'DOE material refractive index data: {ri_path}')
data = np.loadtxt(ri_path, delimiter=',')
material_data = {}
material_data['wvl'] = data[:, 0] / 1e3  # First column: wavelength 
material_data['RI'] = data[:, 1]   # Second column: refractive index


def compute_refractive_index(wvl, dtype=jnp.float32):
    """Compute refractive index for wavelength(s).

    Args:
        wvl (Array | float): wavelength(s) in meters; broadcastable.
        dtype (jnp.dtype): output dtype.

    Returns:
        Array: refractive index, same shape as `wvl`.
    """
    wvl = wvl * 1e6
    RI = jnp.interp(wvl, jnp.array(material_data['wvl'], dtype=dtype), 
                    jnp.array(material_data['RI'], dtype=dtype))
    return RI


def phase_to_height_map(phase, wvl, data_range):
    """Convert phase (rad) to height (m) using dispersion.

    Args:
        phase (Array): phase values in radians.
        wvl (Array | float): wavelength(s) in meters.
        data_range (float): phase wrap range in radians.

    Returns:
        Array: height map in meters, same shape as `phase`.
    """
    RI = compute_refractive_index(wvl, dtype=phase.dtype)
    delta_n = RI - 1.
    k = 2. * jnp.pi / wvl
    phase = phase % data_range
    height_map = phase / k / delta_n
    return height_map


def height_map_to_phase(height_map, wvl):
    """Convert height (m) to phase (rad) using dispersion.

    Args:
        height_map (Array): height values in meters.
        wvl (Array | float): wavelength(s) in meters.

    Returns:
        Array: phase in radians, same shape as `height_map`.
    """
    RI = compute_refractive_index(wvl, dtype=height_map.dtype)
    delta_n = RI - 1.
    k = 2. * jnp.pi / wvl
    phase = height_map * k * delta_n
    return phase


height_max_2pi = phase_to_height_map(jnp.array(2*jnp.pi - (2*jnp.pi / 256)), 550e-9, jnp.pi * 2)
logger.info(f'height_max_2pi: {height_max_2pi}')


def load_litho_model_3d(prop_cfg: PropagationConfig, doe_cfg: DictConfig, mesh: MeshShardingHelper, model_sharding_rule=FSDPShardingRule()):
    """Load 3D neural lithography model and parameters.

    Args:
        prop_cfg (PropagationConfig): propagation config for pixel scaling.
        doe_cfg (DictConfig): DOE config with `neural_litho` fields.
        mesh (MeshShardingHelper): sharding helper for parameter init.
        model_sharding_rule (FSDPShardingRule): sharding rule for params.

    Returns:
        Tuple[D2FNet3D, Any]: `(model, params)` ready for `model.apply`.
    """
    upsample_ratio = int(doe_cfg.neural_litho.pixel_size / prop_cfg.dx_upscaled)
    logger.bind(with_file=True).debug(f'neural litho upsample ratio: {upsample_ratio}')
    
    ckpt_dir = os.path.abspath(f"./checkpoints/neural_litho3d/u1_x{upsample_ratio}_aug/ckpt") if doe_cfg.neural_litho.ckpt_dir is None else os.path.abspath(doe_cfg.neural_litho.ckpt_dir)
    mngr = ocp.CheckpointManager(ckpt_dir)
    
    litho_model = D2FNet3D(upsample_ratio=upsample_ratio, kernel_sizes=doe_cfg.neural_litho.kernel_sizes, features=doe_cfg.neural_litho.features)
    #litho_model = MTFModel(upsample_ratio=upsample_ratio, kernel_size=7)
    
    @partial(mesh.sjit, out_shardings=model_sharding_rule)
    def init_params():
        litho_params = litho_model.init(jax.random.key(0), jnp.ones((1, 24, 24, 1)))
        return litho_params
    
    litho_params = init_params()
    litho_params = mngr.restore(mngr.latest_step(), args=ocp.args.StandardRestore(litho_params))
    
    # litho_params = checkpoints.restore_checkpoint(ckpt_dir, target=litho_model_shardings)
    if mngr.latest_step() is None:
        logger.bind(with_file=True).debug(f'No model parameters are found in {ckpt_dir}!')
    else:
        logger.bind(with_file=True).debug(f'Loading neural lithography model from {ckpt_dir}')
    return litho_model, litho_params


def quantize_phase(phase_nominal, anchors, data_range):
    """Quantize nominal phase using discrete anchors.

    Args:
        phase_nominal (Array): phase in radians, shape `(..., ny, nx)`.
        anchors (Array): anchor values in radians, shape `(L,)`.
        data_range (float): phase range for wrapping in radians.

    Returns:
        Array: quantized phase in radians, same shape as `phase_nominal`.
    """
    binary_masks = quantize2mask(phase_nominal, anchors, data_range)
    quantized_phase_nominal = jnp.sum(binary_masks * anchors, axis=0)
    return quantized_phase_nominal
    

def setup_doe_model(
    mesh: MeshShardingHelper,
    prop_cfg: PropagationConfig,
    doe_cfg: DictConfig,
    litho_model_and_params=None,
    out_shardings=S.pspecs_y_2d,
):
    """Create DOE quantization and spectrum mapping functions.

    Args:
        mesh (MeshShardingHelper): sharding helper.
        prop_cfg (PropagationConfig): propagation configuration.
        doe_cfg (DictConfig): DOE configuration.
        litho_model_and_params (Optional[Tuple[nn.Module, Any]]): optional preloaded model and params.
        out_shardings: output sharding spec for generated functions.

    Returns:
        Tuple[Callable, Callable]: `(quantize_doe, get_doe_spectrum)`.
            - `quantize_doe(x) -> Array`: upsampled and quantized phase/height map.
            - `get_doe_spectrum(map, wvls) -> Array`: phase spectrum for wavelengths.
    """
    data_range = doe_cfg.modulation_range_pi * jnp.pi
    upsample_method = doe_cfg.upsample_method
    ny_upscaled, nx_upscaled = prop_cfg.ny_upscaled, prop_cfg.nx_upscaled
    
    if upsample_method == 'neural':
        assert prop_cfg.dx >= doe_cfg.neural_litho.pixel_size, f"Pixel size of the lithography machine {doe_cfg.neural_litho.pixel_size} is larger than the pixel size of the optical system {prop_cfg.dx}"
        nx_litho = int(prop_cfg.nx * (prop_cfg.dx / doe_cfg.neural_litho.pixel_size))
        ny_litho = int(prop_cfg.ny * (prop_cfg.dy / doe_cfg.neural_litho.pixel_size))
            
        if litho_model_and_params is None:
            litho_model, litho_params = load_litho_model_3d(prop_cfg, doe_cfg, mesh, model_sharding_rule=FSDPShardingRule())
        else:
            litho_model, litho_params = litho_model_and_params

    if doe_cfg.repr == 'phase':
        if upsample_method != 'neural':
            @partial(mesh.sjit, out_shardings=out_shardings)
            def quantize_doe(phase_nominal):
                quantized_phase_nominal = quantize(phase_nominal, doe_cfg.depth_levels, data_range)
                quantized_phase_nominal = jax.image.resize(quantized_phase_nominal, (*quantized_phase_nominal.shape[:-2], ny_upscaled, nx_upscaled), method=upsample_method)
                return quantized_phase_nominal
        else:
            @partial(mesh.sjit, out_shardings=out_shardings)
            def quantize_doe(phase_nominal):
                quantized_phase_nominal = quantize(phase_nominal, doe_cfg.depth_levels, data_range) / data_range
                quantized_phase_nominal = litho_model.apply(litho_params, quantized_phase_nominal[None, ..., None])[0, ..., 0]
                # quantized_phase_nominal = jax.image.resize(quantized_phase_nominal, (*quantized_phase_nominal.shape[:-2], ny_upscaled, nx_upscaled), method='nearest')
                # quantized_phase_nominal = quantized_phase_nominal + jax.random.normal(rng_key, quantized_phase_nominal.shape, dtype=quantized_phase_nominal.dtype) * doe_cfg.neural_litho.noise_level
                quantized_phase_nominal = quantized_phase_nominal * data_range
                return quantized_phase_nominal
        
        @partial(mesh.sjit)
        def get_doe_spectrum(phase_nominal, wvls):
            height_map = phase_to_height_map(phase_nominal, doe_cfg.wvl_nominal, data_range=data_range)
            phase_spectrum = height_map_to_phase(height_map, wvls)
            return phase_spectrum
        
    elif doe_cfg.repr == 'grayvalue':  # gray value in [0, 1], normalized input of the grayscale lithography machine
        cc = np.loadtxt(doe_cfg.contrast_curve, delimiter=',', skiprows=1)
        xp = jnp.array(cc[:, 0], dtype=prop_cfg.dtype)
        yp = jnp.array(cc[:, 1], dtype=prop_cfg.dtype)
        
        if upsample_method != 'neural':
            @partial(mesh.sjit, out_shardings=out_shardings)
            def quantize_doe(grayvalue):
                grayvalue = quantize(grayvalue, doe_cfg.depth_levels, 1)
                height_map = jnp.interp(grayvalue, xp, yp) * doe_cfg.neural_litho.unit
                height_map = jax.image.resize(height_map, (*height_map.shape[:-2], ny_upscaled, nx_upscaled), method=upsample_method)
                return height_map
        else:
            @partial(mesh.sjit, out_shardings=out_shardings)
            def quantize_doe(grayvalue):
                grayvalue = quantize(grayvalue, doe_cfg.depth_levels, 1)
                grayvalue = jax.image.resize(grayvalue, (*grayvalue.shape[:-2], ny_litho, nx_litho), method='nearest')
                height_map = litho_model.apply(litho_params, grayvalue[None, ..., None])[0, ..., 0] * doe_cfg.neural_litho.unit
                #height_map = jax.image.resize(height_map, (*height_map.shape[:-2], ny_upscaled, nx_upscaled), method='nearest')
                return height_map
        
        @partial(mesh.sjit)
        def get_doe_spectrum(height_map, wvls):
            doe_spectrum = height_map_to_phase(height_map, wvls)
            return doe_spectrum
        
    else:
        raise NotImplementedError(f"Unknown DOE representation: {doe_cfg.repr}")
    
    return quantize_doe, get_doe_spectrum


def generate_single_doe_model(
    mesh: MeshShardingHelper,
    prop_cfg: PropagationConfig,
    doe_cfg: DictConfig,
    litho_model_and_params=None,
    high_res_output=False,
):
    """Generate single-layer DOE forward model.

    Args:
        mesh (MeshShardingHelper)
        prop_cfg (PropagationConfig)
        doe_cfg (DictConfig)
        litho_model_and_params (Optional[Tuple[nn.Module, Any]]): optional model+params.
        high_res_output (bool): if True, skip downsampling.

    Returns:
        Callable: `forward(params, input_wave_field, H, post_correct_field, wvls)` returning
            `(intensity, propagated_field, doe_profile)`.
    """
    data_range = doe_cfg.modulation_range_pi * jnp.pi
    forward_phase_profile, _ = propagation_function_factory(mesh, prop_cfg)
    quantize_doe, get_doe_spectrum = setup_doe_model(mesh, prop_cfg, doe_cfg, litho_model_and_params=litho_model_and_params)
    resample_ratio = prop_cfg.upsample_ratio * prop_cfg.downsample_ratio
    radial_grid, xx, yy = create_spatial_grid(prop_cfg.ny, clip=True, dtype=prop_cfg.dtype)
    
    # resize, sorted_filtered_dims_and_scales = resize_right_jax.generate_resize_func(prop_cfg.shape_upscaled, out_shape=prop_cfg.shape_downscaled, interp_method=resize_right_jax.box)
    
    @partial(
        mesh.sjit,
        out_shardings=(S.pspecs_dp_y, S.pspecs_dp_y, P()),
        args_sharding_constraint=(P(), None, S.pspecs_dp_H_x, S.pspecs_dp_post_y, None),
    )
    def forward(params, input_wave_field, H, post_correct_field, wvls):
        repr_params = params['repr_params']
        doe_profile = get_profile_from_params(repr_params, radial_grid=radial_grid, xx=xx, yy=yy, repr_model=doe_cfg.repr_model)
        doe_profile_sr = quantize_doe(doe_profile)
        doe_phase_spectrum = get_doe_spectrum(doe_profile_sr, wvls)
        propagated_field = forward_phase_profile(doe_phase_spectrum, input_wave_field, H, post_correct_field)
        intensity = jnp.abs(propagated_field)**2
        # energy = (intensity).sum(axis=(-2, -1), keepdims=True)
        
        if not high_res_output:
            # propagated_field = nn.avg_pool(
            #     propagated_field[..., None],
            #     (resample_ratio, resample_ratio),
            #     (resample_ratio, resample_ratio),
            # )[..., 0] * (resample_ratio)
        
            intensity = nn.avg_pool(
                intensity[..., None],
                (resample_ratio, resample_ratio),
                (resample_ratio, resample_ratio),
            )[..., 0] * (resample_ratio**2)
            
            # intensity = resize(intensity) * (resample_ratio**2)
            # intensity = intensity / intensity.sum(axis=(-2, -1), keepdims=True) * energy

        return intensity, propagated_field, doe_profile
    
    return forward
