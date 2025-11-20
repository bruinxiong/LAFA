"""Examples and demos for Fourier optics propagation and visualization."""

import os
import matplotlib
backend_env = os.environ.get('MPLBACKEND')
if backend_env:
    matplotlib.use(backend_env)
else:
    if os.environ.get('DISPLAY'):
        try:
            matplotlib.use('TkAgg')
        except ImportError:
            try:
                matplotlib.use('Qt5Agg')
            except Exception:
                matplotlib.use('Agg')
    else:
        matplotlib.use('Agg')

import sys
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '.99'
os.environ['JAX_TRACEBACK_FILTERING'] = 'off'
os.environ['NCCL_TIMEOUT'] = '10000'
os.environ['XLA_FLAGS'] = '--xla_gpu_autotune_level=0'
# Add the parent directory of ops to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import numpy as np
from functional.propagation import *
from matplotlib import pyplot as plt
from utils.plots import imshow_with_colorbar
from matplotlib.colors import LogNorm


def propagate(field, H, fft_func=jnp.fft.fft2, ifft_func=jnp.fft.ifft2):
    """Propagate field through transfer function H using specified FFT implementations."""
    U = fft_func(field)
    E_k_prop = U * H
    E_prop = ifft_func(E_k_prop)  # Perform 2D inverse FFT
    return E_prop


def _pad(source, pad_factor=1):
    if pad_factor == 0:
        return source
    *_, n_y, n_x = source.shape
    pad_x = int(n_x * pad_factor / 2)
    pad_y = int(n_y * pad_factor / 2)
    padding_config = [(0, 0)] * (source.ndim - 2) + [(pad_y, pad_y), (pad_x, pad_x)]
    return jnp.pad(source, pad_width=padding_config, mode="constant", constant_values=0)


def _unpad(field, pad_factor=1):
    if pad_factor == 0:
        return field
    *_, n_y, n_x = field.shape
    pad_x = int(n_x * pad_factor / (2 + 2 * pad_factor))
    pad_y = int(n_y * pad_factor / (2 + 2 * pad_factor))
    return field[..., pad_y:-pad_y, pad_x:-pad_x]


def propagate_padded(
    field,
    H,
    pad_factor=1,
    fft_func=jnp.fft.fft2,
    ifft_func=jnp.fft.ifft2,
):
    """Pad input, propagate with H, then remove padding."""
    field_padded = _pad(field, pad_factor=pad_factor)
    propagated_field = propagate(field_padded, H, fft_func=fft_func, ifft_func=ifft_func)
    propagated_field = _unpad(propagated_field, pad_factor=pad_factor)
    return propagated_field


def multislice_propagate(field, z_coords, surface_height, H_source, H_dest, pad_factor=1, fft_func=jnp.fft.fft2, ifft_func=jnp.fft.ifft2):
    """Propagate through layered media by alternating source/dest transfer functions."""
    for z in z_coords:
        source_slice = (z < surface_height).astype(field.dtype)
        field_source = propagate_padded(field, H_source, pad_factor=pad_factor, fft_func=fft_func, ifft_func=ifft_func)
        field_dest = propagate_padded(field, H_dest, pad_factor=pad_factor, fft_func=fft_func, ifft_func=ifft_func)
        field = field_source * source_slice + field_dest * (1 - source_slice)
        # print(field.sum())
    return field


def setup_H(prop_cfg: PropagationConfig, RI=1, zi=None):
    """Construct angular spectrum transfer function H and apply bandlimit."""
    zi = prop_cfg.zi if zi is None else zi
    ks = 2 * jnp.pi / prop_cfg.wvl
    kX, kY = get_frequencies(prop_cfg.nx_padded, prop_cfg.ny_padded, prop_cfg.dx_upscaled, prop_cfg.dy_upscaled, prop_cfg.qx, prop_cfg.qy, dtype=prop_cfg.dtype)
    k_z = jnp.sqrt(0j + (ks*RI)**2 - kX**2 - kY**2)
    phase = k_z * zi + kX * prop_cfg.sx + kY * prop_cfg.sy
    H = jnp.exp(1j * phase)
    H_filter = get_bandlimit_filter((kX, kY), prop_cfg, RI=RI, zi=zi)
    H = H * H_filter.astype(prop_cfg.dtype)
    
    # plt.imshow(H_filter.squeeze())
    # plt.title(f'Bandlimit Filter (RI={RI}, zi={zi})')    
    # plt.show()
    
    return H #, H_filter.astype(prop_cfg.dtype)


def _calculate_limits(s0, S, d, z, wvl):
    limit_p = ((s0 + 1 / (2 * d)) ** (-2) * z**2 + 1) ** (-1 / 2) / wvl
    limit_n = ((s0 - 1 / (2 * d)) ** (-2) * z**2 + 1) ** (-1 / 2) / wvl
    center = jnp.where(S < s0, (limit_p + limit_n) / 2, jnp.where(s0 <= -S, -(limit_p + limit_n) / 2, (limit_p - limit_n) / 2))
    width = jnp.where(S < s0, limit_p - limit_n, jnp.where(s0 <= -S, limit_n - limit_p, limit_p + limit_n))
    return center, width


def get_bandlimit_filter(kXY, prop_cfg: PropagationConfig, RI=1, zi=None):
    """Compute passband mask based on sampling, shift, and propagation distance."""
    zi = prop_cfg.zi if zi is None else zi
    kX, kY = kXY
    Sx = (prop_cfg.nx * prop_cfg.dx)
    du = 1 / Sx
    Sy = (prop_cfg.ny * prop_cfg.dy)
    dv = 1 / Sy
    u0, u_width = _calculate_limits(prop_cfg.sx, Sx, du, zi, prop_cfg.wvl / RI)
    v0, v_width = _calculate_limits(prop_cfg.sy, Sy, dv, zi, prop_cfg.wvl / RI)
    fx_max = u_width / 2
    fy_max = v_width / 2
    fX, fY = kX / (jnp.pi * 2), kY / (jnp.pi * 2)
    H_filter = (jnp.abs(fX - u0) <= fx_max) * (jnp.abs(fY - v0) < fy_max)
    return H_filter


def test_hyperboloidal_phase(
    nx=1024,
    ny=1024,
    dx=250e-9,
    dy=250e-9,
    f=1e-3,
    f0=None,
    wvl=500e-9,
    theta=0 / 180 * jnp.pi,
    phi=0,
    plane_wave=True,
    dtype=jnp.float64,
):
    """Demo: apply hyperboloidal phase and propagate to focus; plots input/output magnitude."""
    jax.config.update("jax_enable_x64", True)
    
    z = f
    Lx = nx * dx
    Ly = ny * dy
    f_number = z / Lx
    
    print(Lx*1e3, 'x', Ly*1e3, 'mm^2')
    print(f'f_number : {z / Lx: .1f}')
    print(f'FOV: {jnp.arctan(Lx / 2 / z) / jnp.pi * 180 * 2:.1f} x {jnp.arctan(Ly / 2 / z) / jnp.pi * 180 * 2:.1f}')

    ks = jnp.ones(1, dtype=dtype) * 2 * jnp.pi / wvl
    sx = f * jnp.tan(theta)
    sy = f * jnp.tan(phi)
    f0 = -f * 1e3 if f0 is None else f0
    # f0 = -200 if f0 is None else f0
    print('f0', f0)

    sx0 = f0 * jnp.tan(theta)
    sy0 = f0 * jnp.tan(phi)
    qx = qy = 0

    vec = jnp.array([jnp.tan(theta), jnp.tan(phi), 1], dtype=dtype)
    # vec = jnp.array([0, 0, 1], dtype=dtype)
    qx, qy, _ = vec / jnp.sqrt(jnp.dot(vec, vec)) * ks

    prop_cfg = PropagationConfig(nx=nx, ny=ny, wvl=wvl, zo=jnp.inf, f_number=f_number, dx=dx, dy=dy, theta=theta, phi=phi, dtype=dtype)
    H = setup_H(prop_cfg)
    xx, yy = get_grid(nx, ny, dx, dy, dtype=dtype)

    # hyperboloidal_phase = - ks * (jnp.sqrt((xx/f)**2 + (yy/f)**2 + 1)) * abs(f)
    
    hyperboloidal_phase = - ks * (jnp.sqrt(xx**2 + yy**2 + f**2) - f)
    # hyperboloidal_phase = - ks * ((xx**2 + yy**2) / (2 * f) )
    hyperboloidal_phase = hyperboloidal_phase % (jnp.pi * 2)  # / np.cos(theta)

    if plane_wave:
        # print(jnp.sin(theta), jnp.sin(phi))
        # print(kx, ky)
        # input_wave_field = jnp.exp(1j * (qx * xx + qy * yy)) / (nx * ny)**0.5
        # input_wave_field = jnp.exp(1j * ks * (jnp.sin(theta) * xx + jnp.sin(phi) * yy) ) / nx
        input_wave_field = jnp.ones_like(xx, dtype=H.dtype) / (nx * ny)**0.5
    else:
        # xx, yy = get_grid(nx, ny, dx, dy, dtype=jnp.float64)
        r = jnp.sqrt((xx - sx0) ** 2 + (yy - sy0) ** 2 + f0**2)
        spherical_phase = ((ks * r) % (jnp.pi * 2)).astype(dtype)
        # plt.imshow(spherical_phase.squeeze())
        # plt.show()
        input_wave_field = jnp.exp(1j * spherical_phase) / nx
        input_wave_field = input_wave_field * jnp.exp(1j * (- qx * xx - qy * yy))

        spherical_max_angle = (jnp.arctan((jnp.abs(sx0) + nx * dx / 2) / jnp.abs(f0)) / jnp.pi * 180)
        # spherical_max_angle = jnp.arctan((jnp.abs(sx0) / jnp.abs(f0))) / jnp.pi * 180
        print("spherical_max_angle", spherical_max_angle)

    # off_axis_max_angle = jnp.arctan((jnp.abs(sx) + nx * dx) / jnp.abs(f)) / jnp.pi * 180
    # off_axis_max_angle = jnp.arctan((jnp.abs(sx)) / jnp.abs(f)) / jnp.pi * 180
    # print('off_axis_max_angle', off_axis_max_angle)

    aperture = circular_aperture(xx, yy, nx / 2)
    aperture = aperture / (aperture.sum() / nx / ny) ** 0.5
    input_wave_field = input_wave_field * aperture
    modulated_field = input_wave_field * jnp.exp(1j * hyperboloidal_phase)

    raw_energy = (jnp.abs(input_wave_field) ** 2).sum()
    input_energy = (jnp.abs(modulated_field) ** 2).sum()
        
    output = propagate_padded(modulated_field, H, pad_factor=1) #* jnp.exp(1j * (qx * xx + qy * yy))
    
    print(H.dtype, modulated_field.dtype, output.dtype)

    output_energy = (jnp.abs(output) ** 2).sum()
    print(raw_energy, input_energy, output_energy)

    # plt.figure()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    imshow_with_colorbar(fig, axes[0], (np.abs(output) ** 2).squeeze(), norm=LogNorm())
    imshow_with_colorbar(fig, axes[1], (np.angle(output) % (np.pi * 2)).squeeze())
    axes[0].set_title('Output Intensity (Log)')
    axes[1].set_title('Output Phase')

    return output


if __name__ == "__main__":
    theta = 0 / 180 * jnp.pi
    
    test_hyperboloidal_phase()
    plt.show()
    